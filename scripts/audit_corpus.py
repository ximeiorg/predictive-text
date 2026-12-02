#!/usr/bin/env python3
"""语料质量体检：一次性流式扫描 corpus.txt，输出噪声/重复/长度/字符分布。"""

import argparse
import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_CORPUS = "data_novel_full/cache/corpus.txt"
SAMPLE = 40

# 章节标题
RE_CHAPTER = re.compile(r"^\s*(第[0-9零一二三四五六七八九十百千万两]+[章节回卷集部篇]|楔子|序章|序言|尾声|后记|番外|正文)")
# 广告/站点残留
RE_AD = re.compile(r"(www\.|http|\.com|\.net|\.cn|知轩|藏书|书友|下载|txt|TXT|免费|全文阅读|最新章节|笔趣阁|顶点|手机版|app|APP|请记住|本站)")
# 无意义符号行
RE_JUNK = re.compile(r"^[\W_]+$")
RE_CJK = re.compile(r"[\u4e00-\u9fff]")
RE_LATIN = re.compile(r"[A-Za-z]{2,}")
RE_DIGIT = re.compile(r"\d")


def main():
    ap = argparse.ArgumentParser(description="语料质量体检：噪声/重复/长度/字符分布")
    ap.add_argument("corpus", nargs="?", default=DEFAULT_CORPUS, help="待扫描的语料文件")
    args = ap.parse_args()
    corpus = Path(args.corpus)
    if not corpus.exists():
        raise SystemExit(f"语料文件不存在: {corpus}")
    print(f"扫描: {corpus}  ({corpus.stat().st_size/1024**2:.1f} MB)")

    n_lines = 0
    n_chars = 0
    n_cjk = 0
    n_quote = 0
    n_chapter = 0
    n_ad = 0
    n_junk = 0
    n_latin = 0
    lens = []
    hashes = []
    chars = Counter()
    examples = {k: [] for k in ("chapter", "ad", "junk", "long", "short", "latin")}
    rng = np.random.default_rng(0)

    with corpus.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            L = len(line)
            n_chars += L
            lens.append(L)
            hashes.append(zlib.crc32(line.encode("utf-8")))
            chars.update(line)
            n_cjk += len(RE_CJK.findall(line))
            if "“" in line or '"' in line:
                n_quote += 1
            if RE_CHAPTER.match(line):
                n_chapter += 1
                if len(examples["chapter"]) < 6:
                    examples["chapter"].append(line[:60])
            if RE_AD.search(line):
                n_ad += 1
                if len(examples["ad"]) < 6:
                    examples["ad"].append(line[:60])
            if RE_JUNK.match(line):
                n_junk += 1
                if len(examples["junk"]) < 6:
                    examples["junk"].append(line[:60])
            if RE_LATIN.search(line):
                n_latin += 1
                if len(examples["latin"]) < 6:
                    examples["latin"].append(line[:60])
            if L > 400 and len(examples["long"]) < 5:
                examples["long"].append(line[:80])
            if L < 12 and len(examples["short"]) < 8:
                examples["short"].append(line)
            if n_lines % 5_000_000 == 0:
                print(f"  {n_lines:,} 行", file=sys.stderr, flush=True)

    lens = np.asarray(lens)
    hashes = np.asarray(hashes, dtype=np.uint32)
    uniq, cnt = np.unique(hashes, return_counts=True)

    print("=" * 70)
    print(f"总行数 {n_lines:,}   总字符 {n_chars:,}   汉字 {n_cjk:,} ({n_cjk/n_chars*100:.1f}%)")
    print(f"不同汉字 {sum(1 for c in chars if '\u4e00' <= c <= '\u9fff'):,}")
    print()
    print("【重复】")
    print(f"  唯一行 {len(uniq):,} / {n_lines:,} → 重复率 {(1-len(uniq)/n_lines)*100:.2f}%")
    for t in (2, 3, 5, 10, 50):
        m = cnt >= t
        print(f"  出现≥{t:>2}次的行: {m.sum():,} 种，占全部行 {cnt[m].sum()/n_lines*100:5.2f}%")
    print()
    print("【长度分布】")
    for lo, hi in [(0, 10), (10, 20), (20, 40), (40, 80), (80, 150), (150, 300), (300, 10**9)]:
        m = (lens >= lo) & (lens < hi)
        print(f"  {lo:>3}–{hi if hi < 10**9 else '∞':>3} 字: {m.sum():>11,} 行 ({m.mean()*100:5.2f}%)")
    print(f"  中位数 {np.median(lens):.0f} 字   均值 {lens.mean():.0f} 字   P99 {np.percentile(lens,99):.0f} 字")
    print()
    print("【噪声占比】")
    for name, v in [("含广告/网址/站名", n_ad), ("章节标题类", n_chapter),
                    ("纯符号行", n_junk), ("含英文单词", n_latin), ("含引号(对话)", n_quote)]:
        print(f"  {name:<12} {v:>11,} 行 ({v/n_lines*100:5.2f}%)")
    print()
    print("【字符频次 Top20】")
    print("  " + "  ".join(f"{c}:{n:,}" for c, n in chars.most_common(20)))
    print()
    print("【重复最多的行】")
    for h in np.argsort(cnt)[::-1][:8]:
        if cnt[h] < 3:
            continue
        idx = int(np.nonzero(hashes == uniq[h])[0][0])
        with corpus.open("r", encoding="utf-8", errors="replace") as f:
            for i, ln in enumerate(f):
                if i == idx:
                    print(f"  ×{cnt[h]:<6} {ln.strip()[:60]}")
                    break
    print()
    print("【示例】")
    for k, v in examples.items():
        print(f"  -- {k}")
        for s in v:
            print(f"     {s}")


if __name__ == "__main__":
    main()
