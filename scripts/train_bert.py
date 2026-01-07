#!/usr/bin/env python3
"""
Fine-tune BERT on Web of Science abstracts.

Example:
  python scripts/train_bert.py --data_dir data/raw/WOS11967 --epochs 3
"""
from __future__ import annotations

import argparse
import os

from torch.utils.data import DataLoader

from src.data.wos_io import load_wos
from src.data.split import split_indices, subset
from src.data.bert_encode import build_tokenizer, encode_bert, WOSBERTDataset
from src.models.bert import BERTClassifier

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data/raw/WOS11967", help="Folder containing X.txt, YL1.txt, YL2.txt")
    ap.add_argument("--model_name", type=str, default="bert-base-uncased")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()

    if not os.path.exists(args.data_dir):
        raise FileNotFoundError(f"Dataset folder not found: {args.data_dir}. See README for setup.")

    data = load_wos(args.data_dir)
    train_idx, val_idx, test_idx = split_indices(len(data.texts), test_size=0.2, val_size=0.1, seed=42)

    train_texts = subset(data.texts, train_idx)
    val_texts   = subset(data.texts, val_idx)
    test_texts  = subset(data.texts, test_idx)

    train_l1 = subset(data.labels_l1, train_idx)
    val_l1   = subset(data.labels_l1, val_idx)
    test_l1  = subset(data.labels_l1, test_idx)

    train_l2 = subset(data.labels_l2, train_idx)
    val_l2   = subset(data.labels_l2, val_idx)
    test_l2  = subset(data.labels_l2, test_idx)

    tokenizer = build_tokenizer(args.model_name)

    train_enc = encode_bert(train_texts, tokenizer, max_len=args.max_len)
    val_enc   = encode_bert(val_texts,   tokenizer, max_len=args.max_len)
    test_enc  = encode_bert(test_texts,  tokenizer, max_len=args.max_len)

    train_ds = WOSBERTDataset(train_enc, train_l1, train_l2)
    val_ds   = WOSBERTDataset(val_enc,   val_l1,   val_l2)
    test_ds  = WOSBERTDataset(test_enc,  test_l1,  test_l2)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size)

    num_classes_l1 = max(data.labels_l1) + 1
    num_classes_l2 = max(data.labels_l2) + 1

    model = BERTClassifier(args.model_name, num_classes_l1=num_classes_l1, num_classes_l2=num_classes_l2)

    print("Starting BERT fine-tuning...")
    model.fit(train_loader, val_loader, epochs=args.epochs)

    acc_l1, acc_l2 = model.evaluate_acc(test_loader)
    print(f"Test accuracy  L1: {acc_l1*100:.2f}% | L2: {acc_l2*100:.2f}%")

if __name__ == "__main__":
    main()
