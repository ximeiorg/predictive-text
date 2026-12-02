#!/usr/bin/env python3
"""输入法「联想」评测（与词表无关）。

在原始文本的真实词边界处切一刀：前半段是用户已输入的内容，目标是下一个完整词。
把模型 top-k token 解码成字符串、过滤标点/特殊符号、按前缀去重后取 5 个候选，
检查目标词是否命中。因为比较的是「字符串」而不是 token id，不同词表的模型可以直接对比。

同时输出「目标词是否在该模型词表中」的覆盖率 —— 词表里没有的词，模型永远给不出来。

用法：
  uv run scripts/evaluate_suggest.py \
    --checkpoint output/.../last.ckpt --vocab-path data_novel_big/vocab.json \
    --holdout data_novel_word/holdout.txt --max-samples 6000
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import ModelConfig  # noqa: E402
from src.data.dataset import load_vocab  # noqa: E402
from src.model.transformer import DecoderTransformer  # noqa: E402

import jieba  # noqa: E402

jieba.setLogLevel(60)
CJK = lambda c: "\u4e00" <= c <= "\u9fff"  # noqa: E731
SPECIAL = {"[PAD]", "[BOS]", "[EOS]", "[UNK]"}


def load_model(ckpt_path, device):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in state:
        # save_checkpoint() 写出的 final.pt 带 model. 前缀
        sd = {k.replace("model.", "", 1): v for k, v in state["model_state_dict"].items()}
        cd = state.get("config", {})
    else:
        sd = {k.replace("model.", "", 1): v for k, v in state["state_dict"].items()}
        cd = state.get("hyper_parameters", {}).get("model_config", {})
    cfg = cd if isinstance(cd, ModelConfig) else ModelConfig.from_dict(cd)
    model = DecoderTransformer(cfg)
    model.load_state_dict(sd)
    return model.to(device).eval(), cfg


def build_samples(holdout, max_samples, seed, max_ctx=80, min_ctx=6):
    """返回 (上下文字符串, 目标词) 列表，切点均为 jieba 词边界。"""
    out = []
    with open(holdout, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if len(line) < min_ctx + 8:
                continue
            pos = 0
            for w in jieba.cut(line, cut_all=False, HMM=False):
                start = pos
                pos += len(w)
                if not (1 <= len(w) <= 5 and all(CJK(c) for c in w)):
                    continue
                if start < min_ctx:
                    continue
                ctx = line[max(0, start - max_ctx):start]
                if len(ctx) < min_ctx:
                    continue
                out.append((ctx, w))
                if len(out) >= max_samples * 8:
                    break
            if len(out) >= max_samples * 8:
                break
    rng = random.Random(seed)
    rng.shuffle(out)
    return out[:max_samples]


def real_word(tok):
    return tok and tok not in SPECIAL and 1 <= len(tok) <= 6 and all(CJK(c) for c in tok)


@torch.no_grad()
def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    tok = load_vocab(args.vocab_path)
    vocab = tok.vocab

    samples = build_samples(args.holdout, args.max_samples, args.seed)
    cover = sum(1 for _, t in samples if t in vocab)
    print(f"模型: {args.checkpoint}")
    print(f"参数 {sum(p.numel() for p in model.parameters())/1e6:.2f}M | "
          f"词表 {len(vocab)} | seq {cfg.max_seq_len} | 样本 {len(samples):,}")
    print(f"目标词在词表中的覆盖率: {cover/len(samples)*100:.2f}%  ← 词表没有的词模型不可能给出")

    # 按 token 长度分桶，避免 padding（模型没有 attention mask）
    buckets = {}
    for ctx, tgt in samples:
        ids = tok.encode(ctx, add_special_tokens=False).ids[-cfg.max_seq_len:]
        if not ids:
            continue
        buckets.setdefault(len(ids), []).append((ids, ctx, tgt))

    n = h1 = h3 = h5 = partial = char_hit = in_vocab_n = in_vocab_hit = 0
    rr = 0.0
    cand_len = 0
    examples = []
    for length, items in sorted(buckets.items()):
        for b in range(0, len(items), args.batch_size):
            chunk = items[b:b + args.batch_size]
            x = torch.tensor([it[0] for it in chunk], dtype=torch.long, device=device)
            top = model(x)["logits"][:, -1, :].topk(args.pool, dim=-1).indices.cpu().tolist()
            for (_, ctx, tgt), ids in zip(chunk, top):
                picked = []
                for tid in ids:
                    w = tok.id_to_token(tid)
                    if not real_word(w):
                        continue
                    if any(w.startswith(p) or p.startswith(w) for p in picked):
                        continue
                    picked.append(w)
                    if len(picked) >= 5:
                        break
                if not picked:
                    continue
                n += 1
                cand_len += sum(len(p) for p in picked) / len(picked)
                if picked[0] == tgt:
                    h1 += 1
                if tgt in picked[:3]:
                    h3 += 1
                if tgt in picked[:5]:
                    h5 += 1
                    rr += 1.0 / (picked.index(tgt) + 1)
                if any(tgt.startswith(p) or p.startswith(tgt) for p in picked):
                    partial += 1
                # 与词表粒度无关的指标：只看下一个字是否出现在候选首字里
                if tgt[0] in {p[0] for p in picked}:
                    char_hit += 1
                # 只在「目标词确实存在于该词表」的样本上统计，排除不可能命中项
                if tgt in vocab:
                    in_vocab_n += 1
                    in_vocab_hit += int(tgt in picked[:5])
                if len(examples) < 12 and n % 37 == 1:
                    examples.append((ctx[-22:], tgt, picked))

    print(f"\n联想命中（候选 = 5 个完整词，已滤标点/去重）:")
    print(f"  Top-1 {h1/n*100:6.2f}%   Top-3 {h3/n*100:6.2f}%   "
          f"Top-5 {h5/n*100:6.2f}%   部分命中 {partial/n*100:6.2f}%   MRR {rr/n:.4f}")
    print(f"  下一字命中 {char_hit/n*100:6.2f}%   ← 与词表粒度无关，可跨模型对比")
    print(f"  词表内样本 Top-5 {in_vocab_hit/max(in_vocab_n,1)*100:6.2f}% "
          f"(n={in_vocab_n:,})   ← 排除词表里根本没有的词")
    print(f"  候选平均字数 {cand_len/n:.2f}")
    print("\n示例:")
    for ctx, tgt, picked in examples:
        print(f"  …{ctx} → 目标[{tgt}]  候选: {' | '.join(picked)}")

    if args.output:
        Path(args.output).write_text(json.dumps({
            "checkpoint": args.checkpoint, "vocab": args.vocab_path,
            "samples": n, "coverage": cover/len(samples),
            "top1": h1/n, "top3": h3/n, "top5": h5/n,
            "partial": partial/n, "mrr": rr/n, "cand_len": cand_len/n,
            "char_hit": char_hit/n, "in_vocab_top5": in_vocab_hit/max(in_vocab_n,1),
        }, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--vocab-path", required=True, help="该模型训练时用的 vocab.json")
    ap.add_argument("--holdout", required=True, help="未参与训练/验证的原始文本")
    ap.add_argument("--max-samples", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--pool", type=int, default=50, help="取 top-N 再筛成 5 个完整词候选")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--output", default=None)
    evaluate(ap.parse_args())


if __name__ == "__main__":
    main()
