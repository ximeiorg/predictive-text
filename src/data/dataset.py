"""Dataset and DataLoader for word-level text data."""

import json
import numpy as np
from pathlib import Path
from typing import Dict
import torch
from torch.utils.data import Dataset as TorchDataset


class WikipediaDataset(TorchDataset):
    """Dataset for word-level text data for next-word prediction."""

    def __init__(
        self, data_path: str, vocab_path: str, max_seq_len: int = 32, stride: int = 16
    ):
        self.data_path = Path(data_path)
        self.vocab_path = Path(vocab_path)
        self.max_seq_len = max_seq_len
        self.stride = stride

        with open(self.vocab_path, "r", encoding="utf-8") as f:
            self.word2id = json.load(f)
        self.id2word = {v: k for k, v in self.word2id.items()}

        self.tokens = self._load_tokens()

    def _load_tokens(self) -> np.ndarray:
        """Load pre-tokenized data."""
        if self.data_path.suffix == ".bin":
            return np.fromfile(str(self.data_path), dtype=np.uint16)
        else:
            raise ValueError(f"Unsupported data format: {self.data_path}")

    def __len__(self) -> int:
        num_sequences = (len(self.tokens) - self.max_seq_len) // self.stride + 1
        return max(0, num_sequences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = idx * self.stride
        end = start + self.max_seq_len + 1

        chunk = self.tokens[start:end]

        input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
        labels = torch.tensor(chunk[1:], dtype=torch.long)

        return {"input_ids": input_ids, "labels": labels}

    def decode(self, ids):
        """Decode token ids to words."""
        return [self.id2word.get(int(i), "[UNK]") for i in ids]

    def encode(self, words):
        """Encode words to token ids."""
        return [self.word2id.get(w, self.word2id.get("[UNK]", 3)) for w in words]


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
