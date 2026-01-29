# Transformer Modules (From Scratch, PyTorch)

Hi, this is one of the series repos recorded Yi's learning notes on AI.

In this repo, we will implement the Transformer model from scratch using PyTorch. The code is organized as a Python package (`transformer_modules/`) where each core component (attention, encoder/decoder, MLP/FFN, normalization, positional encoding, and the top-level model wrapper) lives in its own file.

> Goal: readable Transformer building blocks you can inspect, run, and extend.

---


## Repository Structure

transformer_modules/
├── init.py
├── attention.py
├── config.py
├── decoder.py
├── encoder.py
├── mlp.py
├── model.py
├── normalization.py
└── positional_encoding.py
train_demo.py

### What each module contains (high level)

- `attention.py`  
  Attention primitives (typically scaled dot-product attention) and Multi-Head Attention.

- `positional_encoding.py`  
  Positional encoding logic (commonly sinusoidal positional encoding).

- `normalization.py`  
  Normalization utilities (commonly LayerNorm and related wrappers).

- `mlp.py`  
  Feed-Forward Network (FFN / MLP) used inside Transformer blocks.

- `encoder.py`  
  Encoder block and/or encoder stack (self-attention + FFN + residuals + norm).

- `decoder.py`  
  Decoder block and/or decoder stack (masked self-attention + cross-attention + FFN + residuals + norm).

- `model.py`  
  The Transformer model wrapper that connects embeddings, encoder/decoder stacks, and output heads.

- `config.py`  
  Hyperparameter/config definitions (commonly a config object / dataclass).

---

## Requirements

Minimal dependencies (typical):
- Python 3.9+
- PyTorch

If you have a `requirements.txt`, install with:

```bash
pip install -r requirements.txt