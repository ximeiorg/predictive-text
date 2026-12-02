import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import ModelConfig


class FocalCrossEntropy(nn.Module):
    def __init__(self, gamma=0.0, ignore_index=0, reduction="mean", label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets, weight=None):
        ce = F.cross_entropy(
            logits, targets,
            ignore_index=self.ignore_index,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        if weight is not None:
            ce = ce * weight
        if self.gamma > 0:
            pt = torch.exp(-ce)
            ce = (1 - pt) ** self.gamma * ce
        return ce.mean() if self.reduction == "mean" else ce.sum()


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 128, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.build_cache(max_seq_len, dim)

    def build_cache(self, max_seq_len: int, dim: int):
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", pos, self.inv_freq)
        # duplicate to full dim: [seq_len, dim//2] -> [seq_len, dim]
        freqs = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cache", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cache", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int, offset: int = 0):
        if seq_len > self.cos_cache.shape[2]:
            self.build_cache(seq_len, self.cos_cache.shape[-1])
        cos = self.cos_cache[:, :, offset:offset + seq_len, :]
        sin = self.sin_cache[:, :, offset:offset + seq_len, :]
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    return q, k


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, rotary: "RotaryEmbedding | None" = None):
        super().__init__()
        self.num_heads = config.num_heads
        self.hidden_dim = config.hidden_dim
        self.head_dim = config.hidden_dim // config.num_heads

        assert self.hidden_dim % self.num_heads == 0, (
            "hidden_dim must be divisible by num_heads"
        )

        self.q_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.o_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)

        # 所有层共享同一份 cos/sin cache（同一对象，buffer 为 persistent=False，
        # 不进 state_dict；命名去重由 named_buffers 处理）
        self.rotary = (
            rotary
            if rotary is not None
            else RotaryEmbedding(self.head_dim, config.max_seq_len)
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, mask=None, offset: int = 0):
        batch_size, seq_len, _ = x.shape

        q = (
            self.q_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        # offset 支持增量解码：只喂新 token 时可指定其起始位置
        cos, sin = self.rotary(q, seq_len, offset=offset)
        # cache 为 fp32，混合精度下 q/k 为 fp16；对齐 dtype 避免 elementwise 提升到 fp32
        cos = cos.to(q.dtype)
        sin = sin.to(q.dtype)
        q, k = apply_rotary(q, k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.hidden_dim)
        )

        return self.o_proj(attn_output)


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_dim, config.ffn_dim, bias=False)
        self.fc2 = nn.Linear(config.ffn_dim, config.hidden_dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, rotary: "RotaryEmbedding | None" = None):
        super().__init__()
        self.attention = MultiHeadSelfAttention(config, rotary=rotary)
        self.ffn = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.hidden_dim)
        self.ln2 = nn.LayerNorm(config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, mask=None, offset: int = 0):
        attn_output = self.attention(self.ln1(x), mask, offset=offset)
        x = x + self.dropout(attn_output)

        ffn_output = self.ffn(self.ln2(x))
        x = x + self.dropout(ffn_output)

        return x


class DecoderTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_dim)

        if not config.use_rope:
            self.position_embedding = nn.Embedding(config.max_seq_len, config.hidden_dim)

        # 单份 RoPE cache，供所有层共享（避免每层各建一份 cos/sin）
        head_dim = config.hidden_dim // config.num_heads
        self.rotary = (
            RotaryEmbedding(head_dim, config.max_seq_len) if config.use_rope else None
        )

        self.blocks = nn.ModuleList(
            [TransformerBlock(config, rotary=self.rotary) for _ in range(config.num_layers)]
        )

        self.ln_final = nn.LayerNorm(config.hidden_dim)
        self.lm_head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        self.dropout = nn.Dropout(config.dropout)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, input_ids, labels=None, loss_weight=None, offset: int = 0):
        batch_size, seq_len = input_ids.shape

        x = self.token_embedding(input_ids)
        if not self.config.use_rope:
            positions = (
                torch.arange(seq_len, device=input_ids.device)
                .add(offset)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )
            x = x + self.position_embedding(positions)
        x = self.dropout(x)

        causal_mask = (
            torch.tril(torch.ones(seq_len, seq_len, device=input_ids.device))
            .unsqueeze(0)
            .unsqueeze(0)
        )

        for block in self.blocks:
            x = block(x, causal_mask, offset=offset)

        x = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            loss_fn = FocalCrossEntropy(
                gamma=self.config.focal_loss_gamma,
                ignore_index=self.config.pad_token_id,
                label_smoothing=self.config.label_smoothing,
            )

            # 位置加权：输入法只在「光标处」取候选，所以越靠近序列末尾越重要。
            # tail_loss_weight 是旧版的平坦尾部加权；last_pos_weight 是平方斜坡，
            # 末位权重最高、前段最低，并且整体归一化到均值 1（保持 lr 尺度不变）。
            if self.config.last_pos_weight > 1.0:
                pos = torch.linspace(0.0, 1.0, seq_len, device=input_ids.device)
                ramp = 1.0 + (self.config.last_pos_weight - 1.0) * pos.square()
                ramp = ramp / ramp.mean()
                ramp = ramp.view(1, seq_len).expand(batch_size, -1)
                loss_weight = ramp if loss_weight is None else loss_weight * ramp
            elif self.config.tail_loss_weight > 1.0:
                tail_weight = torch.ones(batch_size, seq_len, device=input_ids.device, dtype=torch.float)
                tail_start = max(0, seq_len - self.config.tail_loss_len)
                tail_weight[:, tail_start:] = self.config.tail_loss_weight
                if loss_weight is not None:
                    loss_weight = loss_weight * tail_weight
                else:
                    loss_weight = tail_weight

            if loss_weight is not None:
                # expand / 广播后的权重可能不连续，用 reshape 而非 view
                loss_weight = loss_weight.reshape(-1)
                if self.config.last_pos_weight > 1.0:
                    # 归一化：斜坡加权后仍保持与未加权时相同的 loss 量级，
                    # 避免隐式放大 lr（旧配置的 tail/punct 权重行为保持原样）
                    loss_weight = loss_weight / loss_weight.mean().clamp(min=1e-6)
            flat_weight = loss_weight
            loss = loss_fn(
                logits.view(-1, self.config.vocab_size),
                labels.view(-1),
                weight=flat_weight,
            )

        return {"logits": logits, "loss": loss}

    def generate(
        self,
        input_ids,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        deterministic=False,
    ):
        for _ in range(max_new_tokens):
            if input_ids.size(1) > self.config.max_seq_len:
                context = input_ids[:, -self.config.max_seq_len :]
            else:
                context = input_ids

            logits = self(context)["logits"]
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            if deterministic or temperature == 0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(config: ModelConfig = None):
    if config is None:
        config = ModelConfig()
    return DecoderTransformer(config)
