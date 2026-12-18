
#Sequence Models From Scratch

> **A hands-on implementation of sequence models, covering their evolution from basic recurrent networks to efficient Transformers**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Latest-red)
![FastAPI](https://img.shields.io/badge/FastAPI-Latest-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

# 📖 Overview

## The project follows three implementation stages:

- **NumPy:** Implement models from scratch to understand the underlying mathematics, forward pass, backward pass, and gradient computation.

- **PyTorch:** Reimplement the same architectures using PyTorch tensors and autograd.

- **TensorFlow:** Reimplement the architectures using TensorFlow and its automatic differentiation tools.

---

# Sequence Models From Scratch

A hands-on implementation of sequence models, covering their evolution from basic recurrent networks to efficient Transformers.

The project follows three implementation stages:

1. **NumPy:** Implement models from scratch to understand the underlying mathematics, forward pass, backward pass, and gradient computation.
2. **PyTorch:** Reimplement the same architectures using PyTorch tensors and autograd.
3. **TensorFlow:** Reimplement the architectures using TensorFlow and its automatic differentiation tools.

## Learning Roadmap

| # | Architecture | Year | Key Concepts |
|---|---|---|---|
| 01 | RNN | 1986 | Recurrent computation, hidden states, BPTT |
| 02 | LSTM | 1997 | Memory cells, input/forget/output gates |
| 03 | GRU | 2014 | Update/reset gates, simplified recurrent architecture |
| 04 | BiLSTM | 1997* | Bidirectional processing, forward/backward hidden states |
| 05 | BiGRU | 2014* | Bidirectional GRU, contextual sequence representations |
| 06 | Seq2Seq | 2014 | Encoder-decoder architecture, sequence generation |
| 07 | Bahdanau Attention | 2014 | Additive attention, alignment |
| 08 | Luong Attention | 2015 | Multiplicative attention, global/local attention |
| 09 | ResNet + LayerNorm | 2016 | Residual connections, normalization |
| 10 | Transformer | 2017 | Self-attention, multi-head attention, positional encoding |
| 11 | LogTrans | 2019 | LogSparse attention, long-sequence forecasting |
| 12 | Informer | 2021 | ProbSparse attention, efficient time-series forecasting |

*BiLSTM and BiGRU are bidirectional variants rather than entirely new recurrent cell designs. The years indicate the origins of the underlying bidirectional or recurrent architecture families.*

## Project Objectives

- Understand the mathematical foundations of sequence models.
- Implement core architectures using NumPy before using deep-learning frameworks.
- Implement forward and backward propagation manually where applicable.
- Reproduce implementations using PyTorch and TensorFlow.
- Understand unidirectional and bidirectional sequence processing.
- Visualize hidden states, gating mechanisms, and attention weights.
- Compare model accuracy, computational complexity, and memory usage.
- Document experiments, observations, and implementation decisions.

## Implementation Stages

| Stage | Framework | Main Focus |
|---|---|---|
| 1 | NumPy | Manual mathematical implementation and backpropagation |
| 2 | PyTorch | Tensor operations, autograd, and model training |
| 3 | TensorFlow | Tensor operations, GradientTape, and model training |

## Project Structure

```text
sequence-models-from-scratch/
├── configs/
├── data/
├── src/
│   └── sequence_models/
│       ├── numpy/
│       │   ├── recurrent/
│       │   │   ├── rnn.py
│       │   │   ├── lstm.py
│       │   │   ├── gru.py
│       │   │   ├── bilstm.py
│       │   │   └── bigru.py
│       │   ├── seq2seq/
│       │   ├── attention/
│       │   ├── transformer/
│       │   └── forecasting/
│       ├── pytorch/
│       │   ├── recurrent/
│       │   ├── seq2seq/
│       │   ├── attention/
│       │   ├── transformer/
│       │   └── forecasting/
│       ├── tensorflow/
│       │   ├── recurrent/
│       │   ├── seq2seq/
│       │   ├── attention/
│       │   ├── transformer/
│       │   └── forecasting/
│       ├── training/
│       ├── evaluation/
│       └── utils/
├── experiments/
│   ├── 01_rnn/
│   ├── 02_lstm/
│   ├── 03_gru/
│   ├── 04_bilstm/
│   ├── 05_bigru/
│   ├── 06_seq2seq/
│   ├── 07_bahdanau_attention/
│   ├── 08_luong_attention/
│   ├── 09_resnet_layernorm/
│   ├── 10_transformer/
│   ├── 11_logtrans/
│   └── 12_informer/
├── tests/
├── notebooks/
├── docs/
├── decisions/
├── outputs/
├── README.md
└── pyproject.toml
```

## Technology Stack

- **Core:** Python, NumPy
- **Deep Learning:** PyTorch, TensorFlow
- **Data Processing:** Pandas
- **Visualization:** Matplotlib
- **Testing:** pytest
- **Experiment Tracking:** MLflow
- **Environment Management:** uv

## Development Principles

- Start with mathematical derivations before implementation.
- Use NumPy as the primary learning and reference implementation.
- Implement backward propagation manually in the NumPy stage.
- Use framework autograd in PyTorch and TensorFlow stages.
- Validate implementations with unit tests and numerical checks.
- Use consistent datasets, splits, and evaluation metrics for comparisons.
- Document assumptions, results, limitations, and observations.
- Prioritize correctness, reproducibility, and computational efficiency.

## Long-Term Goal

Build a reusable understanding and implementation library for sequence modeling, establishing a strong foundation for research in efficient Transformers, time-series forecasting, probabilistic modeling, and reliable knowledge distillation.
