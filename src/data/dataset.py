"""Dataset and DataLoader for word-level text data."""

import json
import numpy as np
from pathlib import Path
from typing import Dict
import torch
from torch.utils.data import Dataset as TorchDataset


class WikipediaDataset(TorchDataset):
    """Dataset for word-level text data for next-word prediction."""

    # 纯标点 token（如 '，' '。' '：“' ）用于下调 loss 权重。
    # 语料里逗号占 8%+，若等权训练，模型会频繁把 '，' 当成首选候选。
    PUNCT_CHARS = set("，。、？！：；…—“”‘’（）《》〈〉·「」『』【】,.?!:;\"'()[]<>-~～")

    def __init__(
        self,
        data_path: str,
        vocab_path: str,
        max_seq_len: int = 32,
        stride: int = 16,
        punct_loss_weight: float = 1.0,
    ):
        self.data_path = Path(data_path)
        self.vocab_path = Path(vocab_path)
        self.max_seq_len = max_seq_len
        self.stride = stride
        self.punct_loss_weight = punct_loss_weight

        with open(self.vocab_path, "r", encoding="utf-8") as f:
            self.word2id = json.load(f)
        self.id2word = {v: k for k, v in self.word2id.items()}

        # 纯标点 token 的 id（多字 token 如 '。”' 也算）
        self.punct_ids = [
            i
            for tok, i in self.word2id.items()
            if tok and all(c in self.PUNCT_CHARS for c in tok)
        ]

        self.tokens = self._load_tokens()

    def _load_tokens(self) -> np.ndarray:
        """Load pre-tokenized data; 大语料用 mmap，避免多 worker 各复制一份。"""
        if self.data_path.suffix == ".bin":
            if self.data_path.stat().st_size >= 512 * 1024**2:
                return np.memmap(str(self.data_path), dtype=np.uint16, mode="r")
            return np.fromfile(str(self.data_path), dtype=np.uint16)
        else:
            raise ValueError(f"Unsupported data format: {self.data_path}")

    def __len__(self) -> int:
        # 构造 (input_ids, labels) 各 max_seq_len 个需要 max_seq_len + 1 个 token。
        # 末尾不足一整个窗口的样本必须排除：val_loader 没有 drop_last，
        # 会取到只有 63 个元素的样本，collate 时形状不一致直接崩。
        need = self.max_seq_len + 1
        num_sequences = (len(self.tokens) - need) // self.stride + 1
        return max(0, num_sequences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = idx * self.stride
        end = start + self.max_seq_len + 1

        # memmap 切片是视图，直接交给 torch.tensor 会得到不可 resize 的 storage，
        # DataLoader 的 default_collate 会报 "Trying to resize storage that is not
        # resizable"。复制成普通 owner ndarray 后再建张量（每样本仅约 130 字节）。
        chunk = np.array(self.tokens[start:end], dtype=np.uint16, copy=True)
        need = self.max_seq_len + 1
        if len(chunk) < need:  # 防御：即使 __len__ 有边界疏漏也保证形状恒定
            chunk = np.pad(
                chunk, (0, need - len(chunk)),
                constant_values=self.word2id.get("[PAD]", 0),
            )

        input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
        labels = torch.tensor(chunk[1:], dtype=torch.long)

        item = {"input_ids": input_ids, "labels": labels}

        if self.punct_loss_weight != 1.0 and self.punct_ids:
            weight = torch.ones(labels.shape, dtype=torch.float32)
            is_punct = torch.isin(labels, torch.tensor(self.punct_ids, dtype=torch.long))
            weight[is_punct] = self.punct_loss_weight
            item["loss_weight"] = weight

        return item

    def decode(self, ids):
        """Decode token ids to words."""
        return [self.id2word.get(int(i), "[UNK]") for i in ids]

    def encode(self, words):
        """Encode words to token ids."""
        return [self.word2id.get(w, self.word2id.get("[UNK]", 3)) for w in words]


def collate_batch(batch):
    """显式 stack，绕开 default_collate 在 worker 内的 shared-storage 优化路径。

    Lightning + 多 worker + 大 memmap 语料的真实训练中，default_collate 会走
    elem.storage()._new_shared(...) 再 resize_，偶发 "Trying to resize storage
    that is not resizable"（单独复现 DataLoader 不复现）。torch.stack 每次分配
    全新张量，行为确定；单个 batch 约 400KB，额外开销可忽略。
    """
    return {key: torch.stack([item[key] for item in batch]) for key in batch[0]}


class DataLoader:
    """Simple DataLoader wrapper."""

    def __init__(
        self,
        dataset: WikipediaDataset,
        batch_size: int = 32,
        shuffle: bool = True,
        drop_last: bool = True,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self):
        indices = list(range(len(self.dataset)))

        if self.shuffle:
            np.random.shuffle(indices)

        for i in range(0, len(indices) - self.batch_size + 1, self.batch_size):
            batch_indices = indices[i : i + self.batch_size]
            batch = [self.dataset[idx] for idx in batch_indices]

            input_ids = torch.stack([item["input_ids"] for item in batch])
            labels = torch.stack([item["labels"] for item in batch])

            yield {"input_ids": input_ids, "labels": labels}

    def __len__(self):
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


class Encoding:
    """与 tokenizers.Encoding 的最小兼容封装（只暴露 .ids / .tokens）"""

    __slots__ = ("ids", "tokens")

    def __init__(self, ids, tokens=None):
        self.ids = ids
        self.tokens = tokens if tokens is not None else []


class PrunedVocabTokenizer:
    """剪枝词表（vocab.json）的最长匹配 tokenizer。

    编码逻辑与 scripts/analyze_and_prune_vocab.py 生成 train.bin/val.bin 时
    使用的 simple_encode 保持一致，避免训练/推理切词不一致。
    """

    SPECIAL_TOKENS = ("[PAD]", "[BOS]", "[EOS]", "[UNK]")

    def __init__(self, vocab: Dict[str, int]):
        self.vocab = vocab
        self.id2token = {v: k for k, v in vocab.items()}
        self.vocab_size = len(vocab)

        self.pad_id = vocab.get("[PAD]", 0)
        self.bos_id = vocab.get("[BOS]", 1)
        self.eos_id = vocab.get("[EOS]", 2)
        self.unk_id = vocab.get("[UNK]", 3)

        # 多字 token 按首字分组、长度降序，供最长匹配使用
        self._multi_index: Dict[str, list] = {}
        for token in vocab:
            if len(token) > 1 and token not in self.SPECIAL_TOKENS:
                self._multi_index.setdefault(token[0], []).append(token)
        for tokens in self._multi_index.values():
            tokens.sort(key=len, reverse=True)

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def token_to_id(self, token: str):
        return self.vocab.get(token)

    def id_to_token(self, idx: int) -> str:
        return self.id2token.get(idx, "[UNK]")

    def encode(self, text: str, add_special_tokens: bool = True) -> Encoding:
        ids = [self.bos_id] if add_special_tokens else []
        tokens = ["[BOS]"] if add_special_tokens else []

        i, n = 0, len(text)
        while i < n:
            matched = False
            c = text[i]
            if n - i >= 2 and c in self._multi_index:
                for token in self._multi_index[c]:
                    if text.startswith(token, i):
                        ids.append(self.vocab[token])
                        tokens.append(token)
                        i += len(token)
                        matched = True
                        break
            if not matched:
                tid = self.vocab.get(c)
                if tid is not None:
                    ids.append(tid)
                    tokens.append(c)
                i += 1

        if add_special_tokens:
            ids.append(self.eos_id)
            tokens.append("[EOS]")
        return Encoding(ids, tokens)

    def decode(self, ids) -> str:
        if isinstance(ids, Encoding):
            ids = ids.ids
        skip = {self.pad_id, self.bos_id, self.eos_id}
        return "".join(
            self.id2token.get(int(i), "") for i in ids if int(i) not in skip
        )

    def __len__(self) -> int:
        return self.vocab_size


def load_vocab(path: str) -> PrunedVocabTokenizer:
    """加载 vocab.json（{token: id}）并返回 tokenizer 对象。"""
    with open(path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    return PrunedVocabTokenizer(vocab)


# 兼容 scripts/export_onnx.py 等处的旧命名
SimpleTokenizer = PrunedVocabTokenizer
