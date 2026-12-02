"""把 LCCC 口语/短消息对话按比例混入小说语料，生成混合语料并按需 tokenize。

为什么需要它:
    纯小说语料训练出的模型会输出「冷哼一声」「嘴角勾起」这类小说腔，而输入法的真实
    输入是短消息、聊天、搜索词。按 10~20% 的比例掺入口语对话，可以让候选更贴近平常
    说话，同时保留小说的长句语感。

关键约束:
    - 复用已有 vocab.json（--reuse-vocab），词表不变 → 已有 checkpoint 可直接继续训练
    - LCCC 原文是空格分词的，必须去掉空格才是自然文本
    - 按「字符占比」控制混合比例，并整体打乱，避免按行数混导致短句过度代表

用法:
    uv run scripts/prepare_lccc_data.py \
        --lccc _data_ext/lccc_base_train.jsonl.gz \
        --novel-corpus data_novel_big/cache/corpus.txt \
        --output-dir data_novel_mix \
        --chat-ratio 0.15 \
        --reuse-vocab data_novel_big/vocab.json
"""

import argparse
import gzip
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
AT_RE = re.compile(r"@[\w\u4e00-\u9fff\-]+")
PHONE_RE = re.compile(r"\b1[3-9]\d{9}\b")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

SENSITIVE_WORDS = ["小骚货", "操你", "逼", "屌", "鸡巴", "傻逼", "卧槽你妈", "艹", "日你"]


def clean_utterance(s: str) -> str:
    """LCCC 用空格分词，去掉空格即还原自然文本，同时剔除 URL/@/手机号。"""
    s = "".join(s.split())
    s = URL_RE.sub("", s)
    s = AT_RE.sub("", s)
    s = PHONE_RE.sub("", s)
    return s.replace("\u200b", "").replace("\xa0", "").strip()


def accept(text: str) -> bool:
    if not (8 <= len(text) <= 80):
        return False
    # 中文占比过低的多是英文、代码、颜文字
    if len(CJK_RE.findall(text)) / len(text) < 0.6:
        return False
    return not any(w in text for w in SENSITIVE_WORDS)


def join_utterances(utts: list[str]) -> str:
    """把一轮对话的多条消息拼成一行；前一句已有标点时不再补 '。'。"""
    out = ""
    for u in utts:
        if not out:
            out = u
        elif out[-1] in "。！？…，、；：~～!?.」』”’":
            out += u
        else:
            out += "。" + u
    return out


def iter_chat_lines(lccc_path: Path, max_chars: int):
    """逐条产出清洗后的对话（一句对话一行），去重并限制总字符数。"""
    seen = set()
    kept = 0
    chars = 0
    with gzip.open(lccc_path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                dialog = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(dialog, list):
                continue

            utts = [clean_utterance(u) for u in dialog if isinstance(u, str)]
            utts = [u for u in utts if u]
            # 单轮对话信息量太少；只保留至少两轮、且整体长度合理的
            if len(utts) < 2:
                continue
            text = join_utterances(utts)
            if not accept(text):
                continue

            h = int.from_bytes(
                hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big"
            )
            if h in seen:
                continue
            seen.add(h)

            yield text
            kept += 1
            chars += len(text)
            if chars >= max_chars:
                break


def main():
    ap = argparse.ArgumentParser(description="按比例把 LCCC 口语混入小说语料")
    ap.add_argument("--lccc", default="_data_ext/lccc_base_train.jsonl.gz")
    ap.add_argument("--novel-corpus", default="data_novel_big/cache/corpus.txt")
    ap.add_argument("--output-dir", default="data_novel_mix")
    ap.add_argument("--chat-ratio", type=float, default=0.15, help="口语语料占比（按字符）")
    ap.add_argument("--max-chat-mb", type=int, default=0, help="口语上限（MB），0=按比例算")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reuse-vocab", default=None,
                    help="复用该 vocab.json，只做 tokenize（推荐，保证 checkpoint 兼容）")
    ap.add_argument("--corpus-only", action="store_true", help="只生成 corpus.txt")
    ap.add_argument("--val-ratio", type=float, default=0.02)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "cache" / "corpus.txt"
    corpus_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 读小说语料
    novel_lines = []
    novel_chars = 0
    with open(args.novel_corpus, encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\n")
            if s:
                novel_lines.append(s)
                novel_chars += len(s)
    print(f"小说语料: {len(novel_lines):,} 行, {novel_chars:,} 字符")

    # 2. 目标口语字符数
    target_chat_chars = int(novel_chars * args.chat_ratio / (1 - args.chat_ratio))
    if args.max_chat_mb:
        target_chat_chars = min(target_chat_chars, args.max_chat_mb * 1024 * 1024 // 3)
    print(f"目标口语: {target_chat_chars:,} 字符"
          f"（目标占比 {args.chat_ratio*100:.0f}%）")

    chat_lines = list(iter_chat_lines(Path(args.lccc), target_chat_chars))
    chat_chars = sum(len(s) for s in chat_lines)
    print(f"口语对话: {len(chat_lines):,} 行, {chat_chars:,} 字符"
          f"（平均 {chat_chars/max(1,len(chat_lines)):.0f} 字/行）")

    # 3. 打乱后写出，保证窗口内两域自然交错
    all_lines = novel_lines + chat_lines
    rng = random.Random(args.seed)
    rng.shuffle(all_lines)
    with open(corpus_path, "w", encoding="utf-8") as out:
        for s in all_lines:
            out.write(s + "\n")

    total = novel_chars + chat_chars
    print(f"\n混合语料: {len(all_lines):,} 行, {total:,} 字符 "
          f"→ {corpus_path} ({corpus_path.stat().st_size/1024**2:.0f} MB)")
    print(f"实际口语占比: {chat_chars/total*100:.1f}%")

    if args.corpus_only:
        return

    # 4. Tokenize（复用词表，词表 id 与现有模型完全一致）
    if not args.reuse_vocab:
        print("\n未指定 --reuse-vocab：将重新训练词表（与现有 checkpoint 不兼容）")
        cmd = [
            sys.executable, "scripts/analyze_and_prune_vocab.py",
            "--corpus", str(corpus_path),
            "--output-dir", str(out_dir),
            "--val-ratio", str(args.val_ratio),
            "--shuffle-split",
        ]
    else:
        print(f"\n复用词表: {args.reuse_vocab}")
        cmd = [
            sys.executable, "scripts/analyze_and_prune_vocab.py",
            "--corpus", str(corpus_path),
            "--output-dir", str(out_dir),
            "--val-ratio", str(args.val_ratio),
            "--shuffle-split",
            "--reuse-vocab", args.reuse_vocab,
        ]

    print("执行:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    print("\n训练命令:")
    print(f"  uv run src/train.py --model-size base --data-dir {out_dir} "
          f"--use-prepared-data --stride 64")


if __name__ == "__main__":
    main()
