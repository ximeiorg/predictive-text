#!/usr/bin/env python3
"""联想误差归因：把「没进 Top-5」拆成 上下文不足 / 词频长尾 / 词表外 / 模型能力 四类。

分桶维度（互相独立）：
  1. 上下文长度  —— 判断是不是「信息不够，猜不出来」
  2. 目标词频排名 —— 词表按频次排序，id 即排名，判断是不是「长尾词学不会」
  3. 目标词长度  —— 1 字 / 2 字 / 3+ 字
  4. 词表内/外   —— 词表没有的词数学上就不可能命中

用法：
  uv run python scripts/attrib_error.py \
    --checkpoint output_word14_fin/word/logs/version_0/checkpoints/final.pt \
    --vocab-path data_novel_word14/vocab.json \
    --holdout data_novel_word14/holdout.txt --max-samples 6000
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.evaluate_suggest import (  # noqa: E402
    SPECIAL, build_samples, load_model, real_word,
)
from src.data.dataset import load_vocab  # noqa: E402


def bucket_ctx(n):
    if n <= 10:
        return "a. 6-10 字"
    if n <= 20:
        return "b. 11-20 字"
    if n <= 40:
        return "c. 21-40 字"
    return "d. 41-80 字"


def bucket_freq(tid, total):
    if tid is None:
        return "e. 词表外"
    if tid < 500:
        return "a. 排名 1-500"
    if tid < 2000:
        return "b. 501-2000"
    if tid < 6000:
        return "c. 2001-6000"
    return "d. 6001-%d" % (total - 1)


def bucket_len(w):
    return {1: "a. 1 字", 2: "b. 2 字", 3: "c. 3 字"}.get(len(w), "d. 4+ 字")


def report(title, stats):
    print(f"\n{title}")
    print(f"  {'桶':<16}{'样本':>7}{'Top-1':>9}{'Top-5':>9}")
    for k in sorted(stats):
        n, h1, h5 = stats[k]
        if n < 20:
            continue
        print(f"  {k:<16}{n:>7}{h1/n*100:>8.2f}%{h5/n*100:>8.2f}%")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--vocab-path", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--max-samples", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--pool", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--show-fails", type=int, default=0, help="打印 N 个未命中样例")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    tok = load_vocab(args.vocab_path)
    vocab = tok.vocab
    total = len(vocab)

    samples = build_samples(args.holdout, args.max_samples, args.seed)
    buckets = {}
    for ctx, tgt in samples:
        ids = tok.encode(ctx, add_special_tokens=False).ids[-cfg.max_seq_len:]
        if ids:
            buckets.setdefault(len(ids), []).append((ids, ctx, tgt))

    by_ctx, by_freq, by_len = {}, {}, {}
    fails = []
    n_all = h5_all = 0

    for length, items in sorted(buckets.items()):
        for b in range(0, len(items), args.batch_size):
            chunk = items[b:b + args.batch_size]
            x = torch.tensor([it[0] for it in chunk], dtype=torch.long, device=device)
            top = model(x)["logits"][:, -1, :].topk(args.pool, dim=-1).indices.cpu().tolist()
            for (_, ctx, tgt), tids in zip(chunk, top):
                picked = []
                for tid in tids:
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

                hit1 = int(picked[0] == tgt)
                hit5 = int(tgt in picked[:5])
                n_all += 1
                h5_all += hit5

                tid = vocab.get(tgt)
                for table, key in (
                    (by_ctx, bucket_ctx(len(ctx))),
                    (by_freq, bucket_freq(tid, total)),
                    (by_len, bucket_len(tgt)),
                ):
                    s = table.setdefault(key, [0, 0, 0])
                    s[0] += 1
                    s[1] += hit1
                    s[2] += hit5

                if not hit5 and len(fails) < args.show_fails and len(ctx) > 20:
                    fails.append((ctx[-24:], tgt, picked, tid))

    print(f"模型 {args.checkpoint}")
    print(f"样本 {n_all:,} | 整体 Top-5 {h5_all/n_all*100:.2f}%")
    report("按上下文长度（够不够信息）", by_ctx)
    report("按目标词频排名（长尾程度）", by_freq)
    report("按目标词长度", by_len)

    if fails:
        print("\n未命中样例（含词频排名）:")
        for ctx, tgt, picked, tid in fails:
            print(f"  …{ctx} → [{tgt}] rank={tid}  候选: {' | '.join(picked)}")


if __name__ == "__main__":
    main()
