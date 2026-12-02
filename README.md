# Transformer

[![tests](https://github.com/DylanTombs/Transformer/actions/workflows/tests.yml/badge.svg)](https://github.com/DylanTombs/Transformer/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white)
![Last commit](https://img.shields.io/github/last-commit/DylanTombs/Transformer)
![Code size](https://img.shields.io/github/languages/code-size/DylanTombs/Transformer)

A from-scratch encoder–decoder Transformer in PyTorch that forecasts a stock's next-day close from the previous 30 days of price and technical-indicator data. Every component (embeddings, attention, masking, encoder and decoder layers) is written by hand, so the repo doubles as a guide to how a Transformer works on time series.

![Architecture: a 30-day window goes through embedding, a 3-layer encoder and a 2-layer decoder, and comes out as one predicted close](docs/architecture.png)

## The forward pass

Shapes use the defaults: batch `B`, 34 features per day (33 indicators + `close`), `d_model = 256`, 8 heads.

| Step | Shape | Code |
|---|---|---|
| Encoder input: the last 30 days | `B × 30 × 34` | `DataFrame.py` |
| Decoder input: the last 10 days, then 1 zeroed day to predict | `B × 11 × 34` | `Interface.py` |
| Embedding | `B × L × 256` | `Embedding.py` |
| Encoder: 3 layers of self-attention + feed-forward | `B × 30 × 256` | `EncodingnDecoding.py` |
| Decoder: 2 layers of masked self-attention, cross-attention, feed-forward | `B × 11 × 256` | `EncodingnDecoding.py` |
| Linear head, keeping the last position | `B × 1 × 1` | `Model.py` |

### 1. Embedding: `transformer/Embedding.py`

Each day becomes a 256-d token. Three embeddings are added together:

- **Value:** a 1-D convolution (kernel 3, circular padding) over the 34 features, so each token also sees the day before and the day after.
- **Calendar:** a linear layer over `(month, day, weekday)`.
- **Position:** fixed sinusoids, so the model knows the order of the days:

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

### 2. Attention: `transformer/Attention.py`

`AttentionLayer` projects the tokens into queries, keys and values, splits them into 8 heads of 32 dimensions each, and runs scaled dot-product attention on each head:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$

The heads are then concatenated and projected back to 256-d.

- **Encoder self-attention:** `M = 0`, so every day attends to every other day in the window.
- **Decoder self-attention:** `M` is the causal mask (`-∞` above the diagonal, built in `FullAttention` / `Mask.py`), so day `t` can only see days `≤ t`.
- **Cross-attention:** queries come from the decoder; keys and values come from the encoder output (the "memory").

### 3. Encoder and decoder layers: `transformer/EncodingnDecoding.py`

Each sub-layer is wrapped in a residual connection followed by LayerNorm (post-norm). The feed-forward block is two 1×1 convolutions with GELU between them: 256 → 512 → 256.

```
EncoderLayer: x → +SelfAttn → Norm → +FFN → Norm
DecoderLayer: x → +MaskedSelfAttn → Norm → +CrossAttn(memory) → Norm → +FFN → Norm
```

### 4. Output: `transformer/Model.py`

The decoder's final LayerNorm is followed by `Linear(256 → 1)`. Only the last position (the blank day) is returned: that value is the predicted close, still in scaled units.

## Data: `transformer/DataProcessed.py`, `transformer/DataFrame.py`

- `create_combined_csv` takes per-ticker OHLCV CSVs (with a `timestamp` column) and adds 33 indicators: pivot points, RSI, MACD, moving averages, Stochastic RSI, ATR, lagged returns, volatility and others. It writes all tickers into one CSV.
- `DataFrameDataset` standardises the features and the target separately, fitting both scalers on the training split only. It slides a 30-day window over each ticker, one step at a time, so no window crosses from one stock into another.

## Training: `transformer/Interface.py`

- **Split:** chronological 70 / 15 / 15 train / validation / test.
- **Loss and optimiser:** MSE loss, Adam (lr `5e-4`), and the learning rate halves every epoch.
- **Early stopping:** stops after 10 epochs without a better validation MSE and keeps the best checkpoint.
- **Reproducibility:** seeded (`--seed 42`), with single-process data loading.
- **Saved files:** the model weights (`checkpoint.pth`) and both scalers (`featureScaler.pkl`, `targetScaler.pkl`), so predictions can be converted back to prices.

## Usage

```bash
pip install -r requirements.txt

# build the dataset from per-ticker CSVs
python -c "from transformer.DataProcessed import create_combined_csv; create_combined_csv(['AAPL_data.csv', 'MSFT_data.csv'])"

# train (every hyperparameter is a flag: see --help)
python -m transformer.Interface --data-path all_stocks_processed.csv --epochs 100

# test
pytest
```

For inference, use `Model_Interface(args).predict(seq_x, seq_x_mark, seq_y_mark, targetScaler=ts)`. It builds the decoder input itself and returns the prediction in price units.

## Layout

```
transformer/
  Embedding.py           value, calendar and positional embeddings
  Attention.py           scaled dot-product attention, multi-head wrapper
  Mask.py                causal mask
  EncodingnDecoding.py   encoder/decoder layers and stacks
  Model.py               the full encoder–decoder
  DataProcessed.py       technical-indicator feature engineering
  DataFrame.py           scaled, per-ticker sliding-window dataset
  Interface.py           training loop, validation, inference, CLI
  Metrics.py, Tools.py   metrics, LR schedule, early stopping
tests/                   shape, attention and determinism tests
docs/manim/              source for the diagram (manimgl)
```

The diagram is drawn with [manim](https://github.com/3b1b/manim):
`manimgl docs/manim/architecture.py Architecture -s -w -r 1920x1080 --video_dir docs/manim/out`
