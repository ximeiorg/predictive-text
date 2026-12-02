#!/usr/bin/env python3
"""从小说 TXT 合集构建预测性文本语料。

特性:
  - 自动识别 GBK/GB18030/UTF-8/UTF-16 编码（网文 TXT 多为 GBK）
  - 过滤广告、书名作者页、章节标题等噪声行
  - 默认按文件均匀抽样（--max-mb 控制总量）；--sample-all 时读完整本
  - --exclude-lines 可把评测文本完全排除，避免全量语料造成数据泄漏
  - 输出 <output-dir>/cache/corpus.txt，再交给
    scripts/analyze_and_prune_vocab.py（BPE -> label.txt 剪枝 -> tokenize）
    或 scripts/build_word_data.py（整词词表）

用法:
  # 抽样 400MB（小数据快速实验）
  uv run scripts/prepare_novel_data.py \
      --novel-dir "/run/media/kkch/JN/小说合集（5.37GB）" \
      --output-dir data_novel --max-mb 400 \
      --initial-vocab-size 12000 --target-vocab-size 8000

  # 全量语料（配合整词管线）
  uv run scripts/prepare_novel_data.py \
      --novel-dir "/run/media/kkch/JN/小说合集（5.37GB）" \
      --output-dir data_novel_full --sample-all --corpus-only \
      --exclude-lines data_novel_word/neutral_holdout.txt
"""

import argparse
import hashlib
import random
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CJK = r"\u4e00-\u9fff"

# 只保留中文、中文标点、数字、英文字母
KEEP_RE = re.compile(f"[^{CJK}，。！？、；：“”‘’（）《》…—·0-9a-zA-Z]")

# 噪声行：广告、站点信息、书名页、章节标题
JUNK_PATTERNS = [
    r"^=+$",
    r"^-{3,}$",
    r"知轩|zxcs|笔趣|新笔趣|书趣阁|顶点小说|无弹窗|txt下载|全本小说",
    r"https?://|www\.|\.com|\.net|\.me|\.cc",
    r"微信公众号|QQ群|群号|更多精校",
    r"^(书\s*名|作\s*者|内容简介|简\s*介|声\s*明|类\s*别|状\s*态|字\s*数|更新时间|最新|下载|来源|标签|总点击|总推荐|完成字数)\s*[：:]",
    r"请记住|首发域名|最新章节|手机版阅读|本章未完|加入书签|投推荐票|求收藏|求月票|求推荐|求订阅|点击下一页",
    r"^(正文|目录|序章|楔子|尾声|后记)$",
    r"^[（(【\[]?本章完[）)】\]]?$",
    r"^[\W_]+$",
]
JUNK_RES = [re.compile(p) for p in JUNK_PATTERNS]

# 章节标题（整行且较短时才丢弃，避免误删正文）
CHAPTER_RE = re.compile(
    r"^第\s*[0-9零一二三四五六七八九十百千两]+\s*[章节回卷集部篇]"
    r"|^\s*(正文\s*)?第\s*[0-9零一二三四五六七八九十百千两]+\s*[章节回回]"
)


def detect_encoding(path: Path) -> str:
    """从前 1MB 探测编码，截断到换行符以保证字符边界。"""
    with open(path, "rb") as f:
        raw = f.read(1 << 20)
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    cut = raw.rfind(b"\n")
    if cut > 0:
        raw = raw[:cut]
    for enc in ("utf-8", "gb18030"):
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "gb18030"


def is_junk(line: str) -> bool:
    for rx in JUNK_RES:
        if rx.search(line):
            return True
    if len(line) <= 40 and CHAPTER_RE.search(line):
        return True
    return False


def clean_line(line: str) -> str | None:
    line = line.replace("\u3000", " ").replace("\r", "").strip()
    if len(line) < 8:
        return None
    if is_junk(line):
        return None

    text = KEEP_RE.sub("", line)
    if len(text) < 8:
        return None

    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    if cjk / len(text) < 0.6:
        return None
    return text


def split_long(line: str, max_len: int = 400) -> list[str]:
    """把超长段落按句末标点切成不超过 max_len 的片段，避免被 loader 截断丢字。"""
    if len(line) <= max_len:
        return [line]
    pieces: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for sentence in re.split(r"(?<=[。！？…])", line):
        if buf_len + len(sentence) > max_len and buf:
            pieces.append("".join(buf))
            buf, buf_len = [], 0
        buf.append(sentence)
        buf_len += len(sentence)
    if buf:
        pieces.append("".join(buf))
    return [p for p in pieces if len(p) >= 8]


def line_hash(text: str) -> int:
    """行级去重/隔离用的 64bit 指纹。"""
    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big"
    )


def read_window(path: Path, budget: int | None, rng: random.Random) -> tuple[str, str]:
    """读取文本内容；budget 为 None 时读整本（全量模式）。"""
    size = path.stat().st_size
    enc = detect_encoding(path)

    with open(path, "rb") as f:
        if budget is None or size <= budget:
            raw = f.read()
        else:
            start = rng.randint(int(size * 0.03), max(int(size * 0.03) + 1, size - budget))
            f.seek(start)
            raw = f.read(budget)
            nl = raw.find(b"\n")
            if 0 <= nl < len(raw) - 1:
                raw = raw[nl + 1 :]

    try:
        text = raw.decode(enc, errors="ignore")
    except LookupError:
        text = raw.decode("gb18030", errors="ignore")
    return text, enc


def build_corpus(
    novel_dir: Path,
    corpus_path: Path,
    max_bytes: int,
    seed: int = 42,
    sample_all: bool = False,
    exclude_lines: Path | None = None,
) -> dict:
    files = sorted(novel_dir.glob("*.txt")) + sorted(novel_dir.glob("*.TXT"))
    if not files:
        raise SystemExit(f"未找到 txt 文件: {novel_dir}")

    rng = random.Random(seed)
    rng.shuffle(files)  # 均匀覆盖不同作者，而不是字母序前几本

    if sample_all:
        budget = None
        max_bytes = 100 * 1024**3  # 全量模式不按体积提前截断
        print(f"共 {len(files)} 个文件，全量读取（不抽样窗口）")
    else:
        budget = max(max_bytes // len(files), 64 * 1024)
        print(
            f"共 {len(files)} 个文件，目标语料 {max_bytes / 1024**2:.0f} MB，"
            f"每文件约 {budget / 1024:.0f} KB"
        )

    seen: set[int] = set()
    excluded = 0
    if exclude_lines is not None:
        with exclude_lines.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    seen.add(line_hash(line))
        excluded = len(seen)
        print(f"  评测隔离：预置 {excluded:,} 行，语料中命中即跳过")

    written_bytes = 0
    lines_kept = 0
    lines_junk = 0
    lines_excluded = 0
    enc_stat: dict[str, int] = {}
    t0 = time.time()

    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    with open(corpus_path, "w", encoding="utf-8") as out:
        for idx, path in enumerate(files, 1):
            if written_bytes >= max_bytes:
                break
            try:
                text, enc = read_window(path, budget, rng)
            except OSError as e:
                print(f"  [skip] {path.name}: {e}")
                continue
            enc_stat[enc] = enc_stat.get(enc, 0) + 1

            for raw_line in text.split("\n"):
                line = clean_line(raw_line)
                if line is None:
                    lines_junk += 1
                    continue
                for piece in split_long(line):
                    h = line_hash(piece)
                    if h in seen:
                        lines_excluded += 1
                        continue
                    seen.add(h)
                    out.write(piece + "\n")
                    lines_kept += 1
                    written_bytes += len(piece.encode("utf-8")) + 1
                    if written_bytes >= max_bytes:
                        break
                if written_bytes >= max_bytes:
                    break

            if idx % 50 == 0 or idx == len(files):
                el = time.time() - t0
                print(
                    f"  [{idx}/{len(files)}] 语料 {written_bytes / 1024**2:.1f} MB, "
                    f"保留 {lines_kept:,} 行, 过滤 {lines_junk:,} 行, "
                    f"隔离命中 {lines_excluded:,} 行, 用时 {el:.0f}s",
                    flush=True,
                )

    return {
        "files": len(files),
        "lines_kept": lines_kept,
        "lines_filtered": lines_junk,
        "lines_excluded": lines_excluded,
        "excluded_seed_lines": excluded,
        "corpus_mb": written_bytes / 1024**2,
        "encodings": enc_stat,
        "seconds": time.time() - t0,
        "sample_all": sample_all,
    }


def main():
    ap = argparse.ArgumentParser(description="从小说 TXT 构建语料")
    ap.add_argument("--novel-dir", default="/run/media/kkch/JN/小说合集（5.37GB）")
    ap.add_argument("--output-dir", default="data_novel")
    ap.add_argument("--max-mb", type=int, default=400, help="语料上限（MB）")
    ap.add_argument("--sample-all", action="store_true",
                     help="读完整本小说而不是随机窗口；全量语料必须开")
    ap.add_argument("--exclude-lines", type=str, default=None,
                     help="这些行不写入语料（把中立评测集完全隔离，避免数据泄漏）")
    ap.add_argument("--initial-vocab-size", type=int, default=12000, help="BPE 初始词表")
    ap.add_argument("--target-vocab-size", type=int, default=8000, help="剪枝后词表")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument(
        "--no-shuffle-split",
        dest="shuffle_split",
        action="store_false",
        help="用尾部切分代替哈希随机切分",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="重新生成语料/词表/bin")
    ap.add_argument("--corpus-only", action="store_true", help="只生成 corpus.txt，不做 tokenize")
    args = ap.parse_args()

    novel_dir = Path(args.novel_dir)
    out_dir = Path(args.output_dir)
    if not novel_dir.is_dir():
        raise SystemExit(f"小说目录不存在: {novel_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "cache" / "corpus.txt"

    if corpus_path.exists() and not args.force:
        print(f"已存在语料，跳过抽取: {corpus_path}（--force 可重建）")
    else:
        if args.force:
            for p in (
                corpus_path,
                out_dir / "vocab.json",
                out_dir / "tokenizer.json",
                out_dir / "tokenizer_bpe.json",
                out_dir / "train.bin",
                out_dir / "val.bin",
                out_dir / "meta.json",
            ):
                p.unlink(missing_ok=True)

        print(f"\n从 {novel_dir} 抽取语料 ...")
        stats = build_corpus(
            novel_dir, corpus_path, args.max_mb * 1024**2, seed=args.seed,
            sample_all=args.sample_all,
            exclude_lines=Path(args.exclude_lines) if args.exclude_lines else None,
        )
        print("\n抽取完成:")
        for k, v in stats.items():
            print(f"  {k}: {v}")

    if args.corpus_only:
        print(f"\n语料: {corpus_path}")
        return

    # 交给项目标准管线：BPE -> label.txt 剪枝 -> tokenize
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "analyze_and_prune_vocab.py"),
        "--corpus", str(corpus_path),
        "--output-dir", str(out_dir),
        "--initial-vocab-size", str(args.initial_vocab_size),
        "--target-vocab-size", str(args.target_vocab_size),
        "--val-ratio", str(args.val_ratio),
    ]
    if args.shuffle_split:
        cmd.append("--shuffle-split")

    print("\n训练词表并打包训练数据 ...")
    print("  " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))

    print("\n完成:")
    print(f"  词表:     {out_dir / 'vocab.json'}")
    print(f"  训练集:   {out_dir / 'train.bin'}")
    print(f"  验证集:   {out_dir / 'val.bin'}")
    print("\n训练命令:")
    print(f"  uv run src/train.py --model-size small --data-dir {out_dir} --use-prepared-data")


if __name__ == "__main__":
    main()
