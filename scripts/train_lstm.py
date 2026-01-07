#!/usr/bin/env python3
"""
Train the scratch LSTM baseline on Web of Science abstracts.

Example:
  python scripts/train_lstm.py --data_dir data/raw/WOS11967 --epochs 40 --lr 1e-3
"""
from __future__ import annotations

import argparse
import os

from torch.utils.data import DataLoader

from src.data.wos_io import load_wos
from src.data.split import split_indices, subset
from src.data.preprocess_lstm import build_vocab, encode_and_pad, WOSLSTMDataset
from src.models.lstm import LSTMClassifier

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data/raw/WOS11967", help="Folder containing X.txt, YL1.txt, YL2.txt")
    ap.add_argument("--max_vocab", type=int, default=5000)
    ap.add_argument("--max_len", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--hidden_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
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

    vocab = build_vocab(train_texts, max_vocab=args.max_vocab)

    X_train = encode_and_pad(train_texts, vocab, max_len=args.max_len)
    X_val   = encode_and_pad(val_texts, vocab, max_len=args.max_len)
    X_test  = encode_and_pad(test_texts, vocab, max_len=args.max_len)

    train_ds = WOSLSTMDataset(X_train, train_l1, train_l2)
    val_ds   = WOSLSTMDataset(X_val,   val_l1,   val_l2)
    test_ds  = WOSLSTMDataset(X_test,  test_l1,  test_l2)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size)

    num_classes_l1 = max(data.labels_l1) + 1
    num_classes_l2 = max(data.labels_l2) + 1

    model = LSTMClassifier(
        vocab_size=len(vocab.itos),
        embed_dim=args.embed_dim,
        hidden_size=args.hidden_size,
        num_classes_l1=num_classes_l1,
        num_classes_l2=num_classes_l2,
        pad_idx=vocab.pad_idx,
    )

    print("Starting LSTM training...")
    model.fit(train_loader, val_loader, epochs=args.epochs, lr=args.lr)

    acc_l1, acc_l2 = model.evaluate_acc(test_loader)
    print(f"Test accuracy  L1: {acc_l1*100:.2f}% | L2: {acc_l2*100:.2f}%")

if __name__ == "__main__":
    main()
