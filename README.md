# Transformer

An encoder–decoder Transformer for multivariate financial time-series forecasting, written from scratch in PyTorch.

## Layout

| File | Purpose |
|---|---|
| `transformer/Embedding.py` | Token, positional and time-feature embeddings |
| `transformer/Attention.py`, `Mask.py` | Scaled dot-product and multi-head attention, causal mask |
| `transformer/EncodingnDecoding.py` | Encoder and decoder layers and stacks |
| `transformer/Model.py` | Full encoder–decoder model |
| `transformer/DataFrame.py`, `DataProcessed.py` | Sliding-window dataset and feature preprocessing |
| `transformer/Interface.py` | Training (chronological train/val/test split, early stopping) and inference |
| `transformer/Metrics.py`, `Tools.py` | Evaluation metrics, LR schedule, early stopping |

## Usage

```bash
pip install -r requirements.txt
python -m transformer.Interface --data-path all_stocks_processed.csv
pytest
```
