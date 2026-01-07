"""
Preprocessing for the scratch LSTM baseline:
- simple regex tokenization
- vocab building (top-K)
- integer encoding + padding/truncation

This mirrors the pipeline used in the assignment notebook, but with CLI-friendly functions.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

def tokenize(text: str) -> List[str]:
    text = text.lower()
    return re.findall(r"[a-zA-Z0-9]+", text)

@dataclass
class Vocab:
    stoi: Dict[str, int]
    itos: List[str]
    pad_idx: int
    unk_idx: int

def build_vocab(texts: List[str], max_vocab: int = 5000) -> Vocab:
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))

    itos = [PAD_TOKEN, UNK_TOKEN] + [w for w,_ in counter.most_common(max_vocab)]
    stoi = {w:i for i,w in enumerate(itos)}
    return Vocab(stoi=stoi, itos=itos, pad_idx=stoi[PAD_TOKEN], unk_idx=stoi[UNK_TOKEN])

def encode_text(text: str, vocab: Vocab) -> List[int]:
    return [vocab.stoi.get(tok, vocab.unk_idx) for tok in tokenize(text)]

def pad_sequence(seq: List[int], max_len: int, pad_value: int) -> List[int]:
    if len(seq) >= max_len:
        return seq[:max_len]
    return seq + [pad_value] * (max_len - len(seq))

def encode_and_pad(texts: List[str], vocab: Vocab, max_len: int = 300) -> List[List[int]]:
    return [pad_sequence(encode_text(t, vocab), max_len=max_len, pad_value=vocab.pad_idx) for t in texts]


import torch
from torch.utils.data import Dataset

class WOSLSTMDataset(Dataset):
    def __init__(self, X, y1, y2):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y1 = torch.tensor(y1, dtype=torch.long)
        self.y2 = torch.tensor(y2, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y1[idx], self.y2[idx]
