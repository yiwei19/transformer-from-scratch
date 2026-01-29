# Transformer Modules (From Scratch, PyTorch)

Hi! This repo is part of a series where I record my learning notes on AI engineering.

Here I implement the **Transformer** from scratch using **PyTorch**. The code is organized as a Python package (`transformer_modules/`), where each core component (attention, encoder/decoder, FFN/MLP, normalization, positional encoding, and the top-level model wrapper) lives in its own file.

> Goal: readable Transformer building blocks you can inspect, run, and extend.

---


## Repository Structure
```text
transformer_modules/
  __init__.py
  attention.py
  config.py
  decoder.py
  encoder.py
  mlp.py
  model.py
  normalization.py
  positional_encoding.py
train_demo.py
```
## What each module contains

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
