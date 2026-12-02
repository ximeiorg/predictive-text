#!/usr/bin/env python3
"""把联想命中率按「目标词长度」拆开，并单独统计多字词的词表覆盖率。

用来回答：36.10% 的 Top-5 里，有多少是靠猜单字虚词（的/了/是）刷出来的。

用法：
  uv run scripts/eval_breakdown.py \
    --checkpoint output_word_full/word/logs/version_3/checkpoints/final.pt \
    --vocab-path data_novel_word_full/vocab.json \
    --holdout data_novel_word/neutral_holdout.txt --max-samples 6000
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_suggest import build_samples, load_model, real_word  # noqa: E402
from src.data.dataset import load_vocab  # noqa: E402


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
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    tok = load_vocab(args.vocab_path)
    vocab = tok.vocab
    samples = build_samples(args.holdout, args.max_samples, args.seed)

    buckets = defaultdict(list)
    for ctx, tgt in samples:
        ids = tok.encode(ctx, add_special_tokens=False).ids[-cfg.max_seq_len:]
        if ids:
            buckets[len(ids)].append((ids, tgt))

    # 统计容器：key = 目标长度分组
    group = lambda n: "1字" if n == 1 else ("2字" if n == 2 else "3字+")
    stats = defaultdict(lambda: {"n": 0, "h1": 0, "h3": 0, "h5": 0, "inv": 0})
    examples = defaultdict(list)
    char_tokens = 0
    total_tokens = 0

    for length, items in sorted(buckets.items()):
        for b in range(0, len(items), args.batch_size):
            chunk = items[b:b + args.batch_size]
            x = torch.tensor([it[0] for it in chunk], dtype=torch.long, device=device)
            logits = model(x)["logits"][:, -1, :]
            top = logits.topk(args.pool, dim=-1).indices.cpu().tolist()
            for (ids_ctx, tgt), ids in zip(chunk, top):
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
                g = group(len(tgt))
                s = stats[g]
                s["n"] += 1
                s["h1"] += int(picked[0] == tgt)
                s["h3"] += int(tgt in picked[:3])
                s["h5"] += int(tgt in picked[:5])
                s["inv"] += int(tgt in vocab)
                if len(tgt) >= 2 and len(examples[g]) < 8 and tgt in picked[:5]:
                    examples[g].append((ids_ctx, tgt, picked))
                # 上下文里单字 token 占比
                char_tokens += sum(1 for t in ids_ctx if len(tok.id_to_token(t)) == 1)
                total_tokens += len(ids_ctx)

    print("=" * 74)
    print(f"{'目标':<6}{'样本数':>9}{'占比':>8}{'Top-1':>9}{'Top-3':>9}{'Top-5':>9}{'词表覆盖':>10}")
    print("-" * 74)
    alln = sum(s["n"] for s in stats.values())
    tot = {"h1": 0, "h3": 0, "h5": 0}
    for g in ("1字", "2字", "3字+"):
        s = stats[g]
        if not s["n"]:
            continue
        for k in tot:
            tot[k] += s[k]
        print(f"{g:<6}{s['n']:>9,}{s['n']/alln*100:>7.1f}%"
              f"{s['h1']/s['n']*100:>8.2f}%{s['h3']/s['n']*100:>8.2f}%"
              f"{s['h5']/s['n']*100:>8.2f}%{s['inv']/s['n']*100:>9.2f}%")
    print("-" * 74)
    print(f"{'合计':<6}{alln:>9,}{100.0:>7.1f}%"
          f"{tot['h1']/alln*100:>8.2f}%{tot['h3']/alln*100:>8.2f}%{tot['h5']/alln*100:>8.2f}%")

    m = stats["2字"]["n"] + stats["3字+"]["n"]
    mh5 = stats["2字"]["h5"] + stats["3字+"]["h5"]
    print(f"\n只算多字词目标（n={m:,}，占 {m/alln*100:.1f}%）: Top-5 {mh5/m*100:.2f}%")
    print(f"上下文里的单字 token 占比: {char_tokens/total_tokens*100:.1f}%")

    print("\n多字词命中示例:")
    for g in ("2字", "3字+"):
        for ids_ctx, tgt, picked in examples[g][:4]:
            ctx = "".join(tok.id_to_token(t) for t in ids_ctx)[-20:]
            print(f"  …{ctx} → [{tgt}]  候选: {' | '.join(picked)}")


if __name__ == "__main__":
    main()
