#!/usr/bin/env python3
"""校验 MNN 模型与 ONNX 模型输出一致（同一输入，比较末位 logits）。

MNN 的动态 shape 需要先 resizeTensor，android/iOS 上动态 shape 也走同一路径，
所以这里用真实变长输入验证，而不是固定 64。

用法：
    uv run --with mnn --with onnxruntime python scripts/verify_mnn.py \
        --onnx build/word14/onnx/model.onnx \
        --mnn build/word14/mnn/word14_fp32.mnn \
        --vocab data_novel_word14/vocab.json
"""

import argparse
import json

import numpy as np


def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        vocab = json.load(f)
    id2token = {v: k for k, v in vocab.items()}
    return vocab, id2token


def top_k(logits, k, skip_ids):
    idx = np.argsort(logits)[::-1]
    out = [int(i) for i in idx if int(i) not in skip_ids][:k]
    return out


def run_onnx(path, ids):
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: np.array([ids], dtype=np.int64)})[0]
    return out[0, -1, :]


def run_mnn(path, ids):
    import MNN

    interp = MNN.Interpreter(path)
    sess = interp.createSession({"backend": "CPU", "numThread": 4})
    shape = (1, len(ids))
    inp = interp.getSessionInput(sess)
    # 动态 shape：先 resizeTensor 再 resizeSession，否则 runSession 会报 not resized
    interp.resizeTensor(inp, shape)
    interp.resizeSession(sess)
    tmp = MNN.Tensor(shape, MNN.Halide_Type_Int, np.array([ids], dtype=np.int32), MNN.Tensor_DimensionType_Caffe)
    inp.copyFrom(tmp)
    interp.runSession(sess)
    out = interp.getSessionOutput(sess)
    arr = np.array(out.getData(), dtype=np.float32).reshape(out.getShape())
    return arr[0, -1, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--mnn", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--texts", default="你好,今天天气,我觉得,我们一起去,明天早上开会")
    args = ap.parse_args()

    from src.data.dataset import SimpleTokenizer  # noqa: E402

    vocab, id2token = load_vocab(args.vocab)
    tok = SimpleTokenizer(vocab)
    skip = {vocab.get(t, -1) for t in ("[PAD]", "[BOS]", "[EOS]", "[UNK]")}

    print(f"ONNX: {args.onnx}")
    print(f"MNN : {args.mnn}")
    print(f"{'输入':<12}{'Top-5 (MNN)':<34}{'max|Δlogit|':>12}{'Top-5 重合':>10}")

    worst = 0.0
    for text in args.texts.split(","):
        ids = tok.encode(text, add_special_tokens=False).ids
        ref = run_onnx(args.onnx, ids)
        got = run_mnn(args.mnn, ids)
        if ref.shape != got.shape:
            raise SystemExit(f"输出形状不一致: onnx {ref.shape} vs mnn {got.shape}")
        diff = float(np.abs(ref - got).max())
        worst = max(worst, diff)
        a = top_k(ref, args.top_k, skip)
        b = top_k(got, args.top_k, skip)
        overlap = len(set(a) & set(b))
        words = [id2token.get(i, "?") for i in b]
        print(f"{text:<12}{' | '.join(words):<34}{diff:>12.5f}{overlap:>8}/{args.top_k}")

    print(f"\n最大 logit 偏差: {worst:.5f}")
    print("[OK] MNN 与 ONNX 输出一致" if worst < 0.05 else "[WARN] 偏差偏大，请检查量化版本")


if __name__ == "__main__":
    main()
