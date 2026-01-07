"""
BERT tokenization/encoding helpers.
"""
from __future__ import annotations

from typing import Dict, List

import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

def build_tokenizer(model_name: str = "bert-base-uncased") -> BertTokenizer:
    return BertTokenizer.from_pretrained(model_name)

def encode_bert(texts: List[str], tokenizer: BertTokenizer, max_len: int = 256) -> Dict[str, torch.Tensor]:
    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )

class WOSBERTDataset(Dataset):
    def __init__(self, encodings: Dict[str, torch.Tensor], y1: List[int], y2: List[int]):
        self.encodings = encodings
        self.y1 = torch.tensor(y1, dtype=torch.long)
        self.y2 = torch.tensor(y2, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y1)

    def __getitem__(self, idx: int):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels_l1"] = self.y1[idx]
        item["labels_l2"] = self.y2[idx]
        return item
