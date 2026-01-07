"""
Utilities to load the Web of Science (WOS) dataset used in COMP 551 Assignment 4.

Expected folder layout (dataset not included in this repo):
data/raw/WOS11967/
  X.txt
  YL1.txt
  YL2.txt

Labels in the original files are 1-indexed; we convert them to 0-indexed ints.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple

def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f]

@dataclass
class WOSData:
    texts: List[str]
    labels_l1: List[int]
    labels_l2: List[int]

def load_wos(data_dir: str) -> WOSData:
    x_path = os.path.join(data_dir, "X.txt")
    y1_path = os.path.join(data_dir, "YL1.txt")
    y2_path = os.path.join(data_dir, "YL2.txt")

    texts = read_lines(x_path)
    labels_l1 = [int(x) - 1 for x in read_lines(y1_path)]
    labels_l2 = [int(x) - 1 for x in read_lines(y2_path)]

    if not (len(texts) == len(labels_l1) == len(labels_l2)):
        raise ValueError("X.txt, YL1.txt, YL2.txt must have the same number of lines.")

    return WOSData(texts=texts, labels_l1=labels_l1, labels_l2=labels_l2)
