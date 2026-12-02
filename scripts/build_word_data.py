#!/usr/bin/env python3
"""构建「整词」词表与联想训练数据。

与现有 BPE 管线的区别：每个候选 token 都是一个完整的中文词
（jieba 词典词 / 单字 / 标点），不再是「受→不了」这类子词碎片。

产物（--output-dir）：
  vocab.json       {token: id}，0..3 为 [PAD]/[BOS]/[EOS]/[UNK]
  train.bin        uint16 token ids（每行前后加 BOS/EOS）
  val.bin          按行哈希切出的验证集
  holdout.txt      完全不参与训练/验证的原始文本，供 evaluate_suggest.py 评测
  meta.json        统计信息

用法：
  uv run scripts/build_word_data.py \
      --corpus data_novel_big/cache/corpus.txt \
      --output-dir data_novel_word --vocab-size 8000
"""

import argparse
import json
import random
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import jieba
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SPECIALS = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
PUNCT_CHARS = set("，。！？、；：“”‘’（）《》〈〉【】…—~·,.!?;:\"'()[]<>{} \u3000\r\n\t-+=*/\\|@#$%^&_")
CJK = lambda c: "\u4e00" <= c <= "\u9fff"  # noqa: E731
jieba.setLogLevel(60)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="已清洗的纯文本语料（一行一段）")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--n-chars", type=int, default=2800, help="单字 fallback 槽位")
    ap.add_argument("--sample-mb", type=int, default=120, help="用于挖词/统计字频的采样量(MB)")
    ap.add_argument("--val-ratio", type=float, default=0.02)
    ap.add_argument("--holdout-ratio", type=float, default=0.002)
    ap.add_argument("--exclude-old-val", action="store_true",
                     help="把旧 BPE 管线 val 的行(crc32%%50==0)也排除出训练，"
                          "使同一批文本对两个模型都是真正未见的")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-word-freq", type=int, default=20)
    ap.add_argument("--no-line-specials", action="store_true",
                    help="不在每行前后加 BOS/EOS（避免把「行尾换行」当成训练目标，"
                         "旧数据里这部分占 4.92%% 的信号）")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def is_word(w: str) -> bool:
    return 2 <= len(w) <= 5 and all(CJK(c) for c in w)


def mine(corpus: Path, sample_bytes: int):
    """等距采样挖词并统计字频。

    旧实现从头顺序读满 sample_bytes 就停，全量语料下等于只采到开头几十本书，
    词频和字频都会被那几本书的题材主导。改为按字节比例算行步长、全语料跳读。
    """
    word_freq, char_freq = Counter(), Counter()
    stride = max(1, round(corpus.stat().st_size / max(sample_bytes, 1)))
    used = 0
    n_seen = 0
    t0 = time.time()
    print(f"  等距采样步长 = 每 {stride} 行取 1 行", flush=True)
    with corpus.open("r", encoding="utf-8") as f:
        for line in f:
            n_seen += 1
            if n_seen % stride:
                continue
            line = line.strip()
            if not line:
                continue
            used += len(line.encode("utf-8"))
            char_freq.update(c for c in line if CJK(c))
            punct_freq.update(c for c in line if c in PUNCT_CHARS)
            for w in jieba.cut(line, cut_all=False, HMM=False):
                if is_word(w):
                    word_freq[w] += 1
    print(f"  采样 {used/2**20:.0f} MB，耗时 {time.time()-t0:.0f}s，"
          f"候选词 {len(word_freq):,} 个，单字 {len(char_freq):,} 个", flush=True)
    return word_freq, char_freq


punct_freq = Counter()


def build_vocab(word_freq, char_freq, vocab_size, n_chars, min_freq):
    vocab = {t: i for i, t in enumerate(SPECIALS)}

    # 1) 单字 fallback：按频率取前 n_chars
    for ch, _ in char_freq.most_common(n_chars):
        vocab.setdefault(ch, len(vocab))

    # 2) 标点单字（保留句子边界信息，模型才能知道「句读之后」）
    for ch, cnt in punct_freq.most_common(40):
        if cnt >= 100:
            vocab.setdefault(ch, len(vocab))

    # 3) 完整词：按频率（轻微偏好长词，减少碎片）填充剩余槽位
    def score(item):
        w, f = item
        return f * (1.0 + 0.12 * (len(w) - 2))

    words = [(w, f) for w, f in word_freq.items() if f >= min_freq]
    words.sort(key=score, reverse=True)
    for w, _ in words:
        if len(vocab) >= vocab_size:
            break
        vocab.setdefault(w, len(vocab))

    return vocab, len(words)


def make_encoder(vocab):
    """最长匹配编码：与 src.data.dataset.PrunedVocabTokenizer 行为一致。"""
    multi = {}
    for tok in vocab:
        if len(tok) > 1 and tok not in SPECIALS:
            multi.setdefault(tok[0], []).append(tok)
    for v in multi.values():
        v.sort(key=len, reverse=True)
    maxlen = max((len(tok) for tok in vocab if tok not in SPECIALS), default=1)
    dropped = Counter()

    def encode(text: str):
        ids, i, n = [], 0, len(text)
        while i < n:
            c = text[i]
            hit = None
            if c in multi:
                for tok in multi[c]:
                    if len(tok) > n - i:
                        continue
                    if text.startswith(tok, i):
                        hit = tok
                        break
            if hit:
                ids.append(vocab[hit])
                i += len(hit)
            else:
                tid = vocab.get(c)
                if tid is not None:
                    ids.append(tid)
                elif CJK(c):
                    dropped[c] += 1
                # 未登录字符直接跳过，与推理端 tokenizer 一致
                i += 1
        return ids

    return encode, maxlen, dropped


def main():
    args = parse_args()
    args.line_specials = not args.no_line_specials
    rng = random.Random(args.seed)
    corpus, out = Path(args.corpus), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in ("vocab.json", "train.bin", "val.bin", "holdout.txt", "meta.json"):
        (out / p).unlink(missing_ok=True)

    print(f"[1/3] 从 {corpus} 挖掘整词 ...", flush=True)
    wf, cf = mine(corpus, args.sample_mb * 2**20)
    vocab, n_words = build_vocab(wf, cf, args.vocab_size, args.n_chars, args.min_word_freq)
    print(f"  最终词表 {len(vocab)}：单字 {sum(1 for t in vocab if len(t)==1)}，"
          f"多字词 {sum(1 for t in vocab if len(t)>1 and t not in SPECIALS)}，"
          f"候选词库 {n_words:,}", flush=True)
    with (out / "vocab.json").open("w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=1)

    encode, maxlen, dropped = make_encoder(vocab)
    BOS, EOS, UNK = 1, 2, 3

    def line_ids(line: str):
        ids = encode(line)
        return [BOS] + ids + [EOS] if args.line_specials else ids

    print(f"[2/3] 最长匹配 tokenize（最长词 {maxlen} 字）...", flush=True)
    ft = (out / "train.bin").open("wb")
    fv = (out / "val.bin").open("wb")
    fh = (out / "holdout.txt").open("w", encoding="utf-8")
    buf_t, buf_v = [], []
    n_lines = n_train = n_val = n_hold = 0
    t0 = time.time()

    def flush(buf, f):
        if buf:
            np.asarray(buf, dtype=np.uint16).tofile(f)
            buf.clear()

    with corpus.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            raw_h = zlib.crc32(line.encode("utf-8"))
            if args.exclude_old_val and raw_h % 50 == 0:
                # analyze_and_prune_vocab.py --shuffle-split 的 val 规则
                fh.write(line + "\n")
                n_hold += 1
                continue
            h = raw_h ^ args.seed
            r = (h % 1_000_000) / 1_000_000
            if r < args.holdout_ratio:
                fh.write(line + "\n")
                n_hold += 1
                continue
            if r < args.holdout_ratio + args.val_ratio:
                ids = line_ids(line)
                buf_v.extend(ids)
                n_val += len(ids)
                if len(buf_v) >= 4_000_000:
                    flush(buf_v, fv)
                continue
            ids = line_ids(line)
            buf_t.extend(ids)
            n_train += len(ids)
            if len(buf_t) >= 4_000_000:
                flush(buf_t, ft)
            if n_lines % 1_000_000 == 0:
                print(f"  {n_lines:,} 行 / {n_train/1e6:.0f}M tokens / {time.time()-t0:.0f}s", flush=True)

    flush(buf_t, ft); flush(buf_v, fv)
    ft.close(); fv.close(); fh.close()

    meta = {
        "vocab_size": len(vocab), "max_word_len": maxlen,
        "lines": n_lines, "train_tokens": n_train, "val_tokens": n_val,
        "holdout_lines": n_hold, "seed": args.seed,
        "source": str(corpus), "tokenizer": "jieba-word-longest-match",
        "line_specials": bool(args.line_specials),
        "dropped_char_types": len(dropped),
        "dropped_char_occurrences": int(sum(dropped.values())),
    }
    with (out / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[3/3] 完成：train {n_train:,} / val {n_val:,} / holdout {n_hold:,} 行", flush=True)
    ndrop = sum(dropped.values())
    if ndrop:
        top = " ".join(f"{c}×{n:,}" for c, n in dropped.most_common(10))
        print(f"  词表外汉字被跳过 {ndrop:,} 次 / {len(dropped):,} 种"
              f"（占汉字 {ndrop/max(n_train+n_val,1)*100:.3f}%）；最常见: {top}", flush=True)
    print(f"  BOS/EOS 行级特殊符: {'开' if args.line_specials else '关'}", flush=True)
    print(f"  每 epoch (stride 64, batch 768) ≈ {n_train//64//768:,} 步", flush=True)


if __name__ == "__main__":
    main()
