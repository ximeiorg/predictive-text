"""导出 MindSpore Lite 友好的 ONNX：把 masked_fill(Where) 掩码改为加性掩码（Add 实现）。
用法: python export_ms_friendly.py <checkpoint> <out_dir>
"""
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torch.serialization

sys.path.insert(0, "/home/kkch/vscode/predictive-text")
from src.config import ModelConfig
from src.model.transformer import create_model

torch.serialization.add_safe_globals([ModelConfig])

ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "/home/kkch/vscode/predictive-text/output/small/best_model.pt"
out_dir = sys.argv[2] if len(sys.argv) > 2 else "/tmp/mslite/onnx_ms"

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
config = ckpt.get("config", ModelConfig())
model = create_model(config)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()


class MSFriendlyWrapper(torch.nn.Module):
    """与 DecoderTransformer.forward 等价，掩码用加性(-1e9)实现，避免 Where 算子"""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids):
        m = self.m
        batch, seq = input_ids.shape
        positions = torch.arange(seq, device=input_ids.device).unsqueeze(0).expand(batch, -1)
        x = m.token_embedding(input_ids) + m.position_embedding(positions)

        causal = (torch.tril(torch.ones(seq, seq, device=input_ids.device)) - 1.0) * 1e4
        causal = causal.unsqueeze(0).unsqueeze(0)

        for block in m.blocks:
            a = block.attention
            h, d = a.num_heads, a.head_dim
            y = block.ln1(x)
            B, S, C = y.shape
            q = a.q_proj(y).view(B, S, h, d).transpose(1, 2)
            k = a.k_proj(y).view(B, S, h, d).transpose(1, 2)
            v = a.v_proj(y).view(B, S, h, d).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)
            scores = scores + causal
            attn = torch.matmul(F.softmax(scores, dim=-1), v)
            attn = attn.transpose(1, 2).contiguous().view(B, S, C)
            attn = a.o_proj(attn)
            x = x + block.dropout(attn)
            x = x + block.dropout(block.ffn(block.ln2(x)))

        x = m.ln_final(x)
        return m.lm_head(x)


wrapper = MSFriendlyWrapper(model)
wrapper.eval()

dummy = torch.randint(0, config.vocab_size, (1, 32), dtype=torch.long)
out_path = f"{out_dir}/model_add.onnx"
torch.onnx.export(
    wrapper,
    dummy,
    out_path,
    input_names=["input_ids"],
    output_names=["logits"],
    dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
    opset_version=17,
    dynamo=False,
)

# 与原 ONNX 输出比对，确认包装器语义等价
import onnxruntime as ort
np.random.seed(3)
ids = np.random.randint(0, config.vocab_size, size=(1, 11)).astype(np.int64)
o1 = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"]).run(None, {"input_ids": ids})[0]
o2 = ort.InferenceSession("/home/kkch/vscode/predictive-text/onnx/small/model.onnx", providers=["CPUExecutionProvider"]).run(None, {"input_ids": ids})[0]
print("max diff vs original onnx:", float(np.abs(o1 - o2).max()))
print("exported:", out_path)
