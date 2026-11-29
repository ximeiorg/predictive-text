"""Utility functions for loading text data with BPE tokenizer."""

import json
import re
import numpy as np
from pathlib import Path
from typing import Tuple
from tqdm import tqdm
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders


def clean_text(text):
    """清洗文本，只保留中文、英文、数字和基本标点"""
    cleaned = re.sub(r"[^\u4e00-\u9fff，。！？、0-9a-zA-Z]", "", text)
    return cleaned.strip()


def train_bpe_tokenizer(corpus_path: str, output_path: str, vocab_size: int = 16000):
    """训练 BPE tokenizer 并保存为 tokenizer.json (适合中文)"""
    print(f"\nTraining BPE tokenizer (vocab_size={vocab_size})...")

    tokenizer = Tokenizer(models.BPE())

    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=r"([，。！？、])", behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ]
    )

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[BOS]", "[EOS]", "[UNK]"],
        min_frequency=1,
        show_progress=True,
        initial_alphabet=list(
            "，。！？、0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        ),
    )

    tokenizer.train([corpus_path], trainer)

    tokenizer.decoder = decoders.ByteLevel()

    tokenizer.save(output_path)
    print(f"BPE tokenizer saved to {output_path}")

    vocab = tokenizer.get_vocab()
    multi_char = sum(
        1
        for w in vocab
        if len(w.replace("Ġ", "")) > 1 and w not in ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
    )
    print(
        f"Vocabulary size: {len(vocab)}, multi-char tokens: {multi_char} ({multi_char / len(vocab) * 100:.1f}%)"
    )

    return tokenizer


def load_text_data(
    data_path: str,
    output_dir: str = "data",
    vocab_size: int = 8000,
    val_ratio: float = 0.05,
    max_seq_len: int = 32,
    stride: int = 16,
    paragraph_lines: int = 10,
    filter_unk: bool = True,
) -> Tuple[str, str, str]:
    """
    Load text data, train BPE tokenizer, and create train/val splits.

    Args:
        data_path: Path to text file or directory
        output_dir: Output directory for vocab and data files
        vocab_size: Vocabulary size (default 8000)
        val_ratio: Validation ratio
        max_seq_len: Maximum sequence length
        stride: Stride for sequence extraction
        paragraph_lines: Merge N lines into one paragraph
        filter_unk: Filter out samples containing UNK tokens

    Returns:
        Tuple of (vocab_path, train_path, val_path)
    """
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = output_dir / "vocab.json"
    tokenizer_path = output_dir / "tokenizer.json"
    train_path = output_dir / "train.bin"
    val_path = output_dir / "val.bin"

    corpus_path = cache_dir / "corpus.txt"

    # Step 1: Extract and clean text
    if not corpus_path.exists():
        print("Extracting and cleaning text...")

        if data_path.is_dir():
            files = (
                list(data_path.glob("*.json"))
                + list(data_path.glob("*.jsonl"))
                + list(data_path.glob("*.txt"))
            )
        else:
            files = [data_path]

        total_lines = 0

        with open(corpus_path, "w", encoding="utf-8") as out_f:
            for file_path in tqdm(files, desc="Processing files"):
                with open(file_path, "r", encoding="utf-8") as in_f:
                    for line in in_f:
                        if not line.strip():
                            continue

                        if file_path.suffix == ".jsonl":
                            try:
                                data = json.loads(line)
                                text = (
                                    data.get("content")
                                    or data.get("input")
                                    or data.get("text", "")
                                )
                                if not text:
                                    continue
                            except json.JSONDecodeError:
                                continue
                        elif file_path.suffix == ".json":
                            try:
                                data = json.loads(line)
                                text = data.get("text", "")
                            except json.JSONDecodeError:
                                continue
                        else:
                            text = line.strip()

                        # 只保留中文内容
                        chinese_chars = sum(
                            1 for c in text if "\u4e00" <= c <= "\u9fff"
                        )
                        if len(text) < 20 or chinese_chars / max(len(text), 1) < 0.5:
                            continue

                        text = clean_text(text)
                        if len(text) >= 10:
                            out_f.write(text + "\n")
                            total_lines += 1

        print(f"Extracted {total_lines:,} lines")

    else:
        print(f"Loading cached corpus from {corpus_path}")
        total_lines = sum(1 for _ in open(corpus_path, "r", encoding="utf-8"))

    # Step 2: Train BPE tokenizer
    if not tokenizer_path.exists():
        tokenizer = train_bpe_tokenizer(
            str(corpus_path), str(tokenizer_path), vocab_size
        )
    else:
        print(f"Loading existing tokenizer from {tokenizer_path}")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    # Step 3: Build vocab.json (兼容旧接口)
    if not vocab_path.exists():
        print("\nBuilding vocabulary...")
        vocab = {}
        for i in range(tokenizer.get_vocab_size()):
            token = tokenizer.id_to_token(i)
            vocab[token] = i
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)
        print(f"Vocabulary size: {tokenizer.get_vocab_size()}")

    # Step 4: Tokenize and split data
    print("\nTokenizing and splitting data...")

    import gc

    with open(corpus_path, "r", encoding="utf-8") as f:
        total_lines_count = sum(1 for _ in f)

    split_line = int(total_lines_count * (1 - val_ratio))

    # 获取特殊 token IDs
    pad_id = tokenizer.token_to_id("[PAD]")
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    unk_id = tokenizer.token_to_id("[UNK]")

    train_file = open(str(train_path) + ".tmp", "wb")
    val_file = open(str(val_path) + ".tmp", "wb")

    train_count = 0
    val_count = 0
    train_samples = 0
    val_samples = 0
    unk_samples = 0

    accumulated_ids = []
    paragraph_count = 0

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(
            tqdm(f, total=total_lines_count, desc="Tokenizing")
        ):
            line = line.strip()
            if not line:
                continue

            encoding = tokenizer.encode(line)
            ids = encoding.ids

            if filter_unk and unk_id in ids:
                unk_samples += 1
                continue

            accumulated_ids.extend(ids)

            max_paragraph_len = 512

            if (line_idx + 1) % paragraph_lines == 0 or len(accumulated_ids) >= 200:
                if len(accumulated_ids) > max_paragraph_len:
                    accumulated_ids = accumulated_ids[:max_paragraph_len]

                paragraph_ids = [bos_id] + accumulated_ids + [eos_id]

                batch_arr = np.array(paragraph_ids, dtype=np.uint16)
                if line_idx < split_line:
                    train_file.write(batch_arr.tobytes())
                    train_count += len(paragraph_ids)
                    train_samples += 1
                else:
                    val_file.write(batch_arr.tobytes())
                    val_count += len(paragraph_ids)
                    val_samples += 1

                accumulated_ids = []
                paragraph_count += 1

            if line_idx % 10000 == 0:
                gc.collect()

    if accumulated_ids:
        paragraph_ids = [bos_id] + accumulated_ids + [eos_id]
        batch_arr = np.array(paragraph_ids, dtype=np.uint16)
        if line_idx < split_line:
            train_file.write(batch_arr.tobytes())
            train_count += len(paragraph_ids)
            train_samples += 1
        else:
            val_file.write(batch_arr.tobytes())
            val_count += len(paragraph_ids)
            val_samples += 1

    train_file.close()
    val_file.close()

    import shutil

    shutil.move(str(train_path) + ".tmp", str(train_path))
    shutil.move(str(val_path) + ".tmp", str(val_path))

    gc.collect()

    print(f"\nTrain tokens: {train_count:,} ({train_samples:,} samples)")
    print(f"Val tokens: {val_count:,} ({val_samples:,} samples)")
    print(f"Total tokens: {train_count + val_count:,}")
    print(f"Filtered UNK samples: {unk_samples:,}")
    print(f"Train data saved to: {train_path}")
    print(f"Val data saved to: {val_path}")

    return str(vocab_path), str(train_path), str(val_path)
