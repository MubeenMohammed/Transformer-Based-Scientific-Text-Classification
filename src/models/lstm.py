"""
Scratch LSTM baseline (implemented without nn.LSTM), matching the COMP 551 Assignment 4 notebook.

The model predicts:
- L1: 7 coarse fields
- L2: fine-grained sub-fields (inferred from data; pass num_classes_l2)

Tip: Use scripts/train_lstm.py to run training end-to-end.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_i = nn.Linear(input_size, hidden_size)
        self.U_i = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_f = nn.Linear(input_size, hidden_size)
        self.U_f = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_o = nn.Linear(input_size, hidden_size)
        self.U_o = nn.Linear(hidden_size, hidden_size, bias=True)
        self.W_c = nn.Linear(input_size, hidden_size)
        self.U_c = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x_t, h_prev, c_prev):
        i_t = torch.sigmoid(self.W_i(x_t) + self.U_i(h_prev))
        f_t = torch.sigmoid(self.W_f(x_t) + self.U_f(h_prev))
        o_t = torch.sigmoid(self.W_o(x_t) + self.U_o(h_prev))
        g_t = torch.tanh(self.W_c(x_t) + self.U_c(h_prev))

        c_t = f_t * c_prev + i_t * g_t
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes_l1, num_classes_l2, pad_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm_cell = LSTMCell(embed_dim, hidden_size)
        self.dropout = nn.Dropout(p=0.4)
        self.fc_l1 = nn.Linear(hidden_size, num_classes_l1)
        self.fc_l2 = nn.Linear(hidden_size, num_classes_l2)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)
        batch_size, seq_len, _ = emb.shape
        h = torch.zeros(batch_size, self.lstm_cell.hidden_size, device=emb.device)
        c = torch.zeros(batch_size, self.lstm_cell.hidden_size, device=emb.device)

        for t in range(seq_len):
            x_t = emb[:, t, :]
            h, c = self.lstm_cell(x_t, h, c)

        h = self.dropout(h)
        logits_l1 = self.fc_l1(h)
        logits_l2 = self.fc_l2(h)
        return logits_l1, logits_l2

    def fit(self, train_loader, val_loader, epochs=5, lr=0.001):
        optimizer = optim.Adam(self.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            self.train()
            total_loss = 0
            for x, y1, y2 in tqdm(train_loader, desc=f"LSTM Epoch {epoch+1}"):
                x, y1, y2 = x.to(self.device), y1.to(self.device), y2.to(self.device)

                optimizer.zero_grad()
                out_l1, out_l2 = self(x)
                loss = criterion(out_l1, y1) + criterion(out_l2, y2)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
                optimizer.step()
                total_loss += loss.item()

            # Validation Step (using evaluate_acc)
            val_acc_l1, val_acc_l2 = self.evaluate_acc(val_loader)
            print(f"Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f} | Val L1 Acc: {val_acc_l1:.4f} | Val L2 Acc: {val_acc_l2:.4f}")

    def predict(self, loader):
        self.eval()
        preds_l1 = []
        preds_l2 = []
        with torch.no_grad():
            for x, _, _ in loader:
                x = x.to(self.device)
                out_l1, out_l2 = self(x)
                preds_l1.append(out_l1.argmax(dim=1))
                preds_l2.append(out_l2.argmax(dim=1))
        return torch.cat(preds_l1), torch.cat(preds_l2)

    def evaluate_acc(self, loader):
        pred_l1, pred_l2 = self.predict(loader)

        # Get true labels from loader
        true_l1, true_l2 = [], []
        for _, y1, y2 in loader:
            true_l1.append(y1)
            true_l2.append(y2)
        true_l1 = torch.cat(true_l1).to(self.device)
        true_l2 = torch.cat(true_l2).to(self.device)

        acc_l1 = (pred_l1 == true_l1).sum().item() / len(true_l1)
        acc_l2 = (pred_l2 == true_l2).sum().item() / len(true_l2)
        return acc_l1, acc_l2
