# Transformer-Based Scientific Text Classification (LSTM vs BERT)

This project compares:
- a **scratch LSTM** (implemented without `nn.LSTM`) trained from scratch on Web of Science abstracts, and
- a **fine-tuned BERT** (`bert-base-uncased`) with two classification heads.

**Tasks (multi-task classification):**
- **L1 (coarse):** 7 scientific fields  
- **L2 (fine):** sub-fields (dataset-dependent; inferred from labels)

## Results (from the course report)
| Model | L1 Accuracy | L2 Accuracy |
|------:|------------:|------------:|
| Scratch LSTM | 77.9% | 69.1% |
| Fine-tuned BERT | 94.1% | 86.5% |

## Repo structure
- `src/` reusable code (data + models)
- `scripts/` runnable training entrypoints
- `notebooks/` the original notebook (kept for reference/plots)

## Setup

### 1) Create environment & install deps
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Download dataset (not included)
This repo does **not** include the WOS dataset. Place the files here:

```
data/raw/WOS11967/
  X.txt
  YL1.txt
  YL2.txt
```

> The original assignment used the WOS-11967 dataset (11,967 abstracts).

## Train

### Scratch LSTM
```bash
python scripts/train_lstm.py --data_dir data/raw/WOS11967 --epochs 40 --lr 1e-3
```

### Fine-tune BERT
```bash
python scripts/train_bert.py --data_dir data/raw/WOS11967 --epochs 3
```

## Notes
- This repo keeps the original notebook in `notebooks/` but moves runnable code into `src/` so it looks professional on GitHub.
- For reproducibility, the split uses a fixed seed (mirrors the notebook).
