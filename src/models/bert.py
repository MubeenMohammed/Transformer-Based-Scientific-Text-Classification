"""
BERT fine-tuning model used in the COMP 551 Assignment 4 notebook.

This wraps a pretrained BERT encoder and trains two classification heads:
- L1 (coarse): 7 classes
- L2 (fine): inferred from data; pass num_classes_l2

Tip: Use scripts/train_bert.py to run training end-to-end.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from tqdm import tqdm

from transformers import BertModel, get_linear_schedule_with_warmup
from torch.optim import AdamW

class BERTClassifier(nn.Module):
    def __init__(self, model_name, num_classes_l1, num_classes_l2):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name, output_attentions=True)
        self.drop = nn.Dropout(p=0.3)
        self.out_l1 = nn.Linear(self.bert.config.hidden_size, num_classes_l1)
        self.out_l2 = nn.Linear(self.bert.config.hidden_size, num_classes_l2)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        output = self.drop(pooled_output)
        return self.out_l1(output), self.out_l2(output), outputs.attentions

    def fit(self, train_loader, val_loader, epochs=3):
        optimizer = AdamW(self.parameters(), lr=2e-5)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            self.train()
            total_loss = 0
            for batch in tqdm(train_loader, desc=f"BERT Epoch {epoch+1}"):
                input_ids = batch['input_ids'].to(self.device)
                mask = batch['attention_mask'].to(self.device)
                y1 = batch['labels_l1'].to(self.device)
                y2 = batch['labels_l2'].to(self.device)

                optimizer.zero_grad()
                out_l1, out_l2, _ = self(input_ids, mask)
                loss = criterion(out_l1, y1) + criterion(out_l2, y2)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            val_acc_l1, val_acc_l2 = self.evaluate_acc(val_loader)
            print(f"Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f} | Val L1 Acc: {val_acc_l1:.4f} | Val L2 Acc: {val_acc_l2:.4f}")

    def predict(self, loader):
        self.eval()
        preds_l1 = []
        preds_l2 = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                mask = batch['attention_mask'].to(self.device)
                out_l1, out_l2, _ = self(input_ids, mask)
                preds_l1.append(out_l1.argmax(dim=1))
                preds_l2.append(out_l2.argmax(dim=1))
        return torch.cat(preds_l1), torch.cat(preds_l2)

    def evaluate_acc(self, loader):
        pred_l1, pred_l2 = self.predict(loader)

        true_l1, true_l2 = [], []
        for batch in loader:
            true_l1.append(batch['labels_l1'])
            true_l2.append(batch['labels_l2'])
        true_l1 = torch.cat(true_l1).to(self.device)
        true_l2 = torch.cat(true_l2).to(self.device)

        acc_l1 = (pred_l1 == true_l1).sum().item() / len(true_l1)
        acc_l2 = (pred_l2 == true_l2).sum().item() / len(true_l2)
        return acc_l1, acc_l2
