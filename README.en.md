# WikiGPT from Scratch

[Русский](README.md) · **English**

A small GPT-style model built from scratch in PyTorch to continue English text. The project covers byte-level BPE training, WikiText-103 preprocessing, next-token training from scratch, perplexity evaluation, and generation. The same architecture can use either a manual implementation of causal attention or PyTorch SDPA.

On an **RTX 2070**, the SDPA run completed the same **5,000 steps** in **84.01 s**, compared with **115.13 s** for manual attention. Both runs reached a test loss of about **5.6028**.

## Architecture

```mermaid
flowchart TD
    A["Input · up to 256 tokens"] --> B["Token and position embeddings · 128"]
    B --> C["4 Transformer blocks · 4 heads each"]
    C --> D["LayerNorm and linear projection"]
    D --> E["Next-token logits · 8,192 vocabulary entries"]
```

The decoder-only Transformer has **2,929,920 parameters**. Each block has two pre-normalized residual branches. The first performs causal self-attention and the second applies a GELU MLP. Manual attention explicitly computes scores, applies a causal mask, and evaluates softmax. The SDPA version calls `torch.nn.functional.scaled_dot_product_attention` with `is_causal=True`.

## Data and training

The experiments use the `wikitext-103-raw-v1` configuration of WikiText-103 (Merity et al.). The byte-level BPE tokenizer is trained on the training split. An `[EOS]` marker follows each nonempty line. The model learns next-token prediction in windows of 256 tokens. The token streams contain **20,000,000** training, **283,756** validation, and **324,436** test tokens. [Dataset card and licensing](https://huggingface.co/datasets/Salesforce/wikitext) · [Pointer Sentinel Mixture Models paper](https://arxiv.org/abs/1609.07843)

| Setting | Value |
|---|---:|
| Seed | 42 |
| Batch size | 16 |
| Training steps | 5,000 |
| Optimizer | AdamW |
| Peak learning rate | 0.0003 |
| Warmup | 200 steps |
| Learning rate after cosine decay | 0.00003 |
| CUDA precision | FP16 autocast with GradScaler |

## Experiment results

Both runs used identical initial parameters and completed 5,000 AdamW updates. Measurements were taken on Windows with Python 3.13.2 and PyTorch 2.14.1+cu126. Validation and test losses are token-weighted means across all complete windows in each split.

| Metric | Manual Attention | SDPA |
|---|---:|---:|
| Forward pass | 5.157 ms | **2.792 ms** |
| Training step | 20.727 ms | **14.662 ms** |
| Final batch training loss | 5.475555 | 5.475606 |
| Validation loss | 5.611425 | 5.611441 |
| Test loss | 5.602811 | 5.602818 |
| Test perplexity | 271.1876 | 271.1895 |
| Total `train.py` wall time | 115.13 s | **84.01 s** |

SDPA was **1.85×** faster for the forward pass, **1.41×** for the training step, and **1.37×** for the full `train.py` run. Wall time includes data loading, training, validation, and checkpoint saving. With identical weights and inputs, `src/benchmark.py` measured a maximum absolute FP32 logit difference of **1.43 × 10⁻⁶**. Timing followed 10 warmup iterations and averaged 50 forward passes or 20 training steps. [Exact metrics and test conditions](reports/metrics.json)

### Training curves

Loss was recorded every ten steps, yielding 500 points per run. Faint lines show individual batch losses. The emphasized lines are 15-point moving averages. The curves almost entirely overlap.

[![Training loss for Manual Attention and SDPA](reports/training_loss.en.png)](reports/training_loss.en.png)

Both runs used the same warmup and cosine learning rate schedule.

[![Learning rate for Manual Attention and SDPA](reports/learning_rate.en.png)](reports/learning_rate.en.png)

[Manual Attention CSV](reports/manual_history.csv) · [SDPA CSV](reports/sdpa_history.csv)

### Generation sample

Both models received the prompt `The history of the Roman Empire` and produced the same text with temperature 0.7, top-k 40, and seed 42.

> The history of the Roman Empire . The A. Lolo is the first two and his gest @-@ century .

The continuation drifts away from the prompt and contains grammatical errors and punctuation artifacts. This example reflects a single prompt. [Manual Attention output](reports/manual_generate.txt) · [SDPA output](reports/sdpa_generate.txt)

## Run on Windows

Run these commands from the repository root. GPU training requires a CUDA-enabled build of PyTorch. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```powershell
git clone https://github.com/Awuiga/wikigpt-from-scratch.git
cd wikigpt-from-scratch
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/data.py
python src/benchmark.py
python src/train.py
python src/evaluate.py
python src/generate.py
```

`data.py` downloads the dataset and creates the tokenizer and tensors in `data/`. After training, `evaluate.py` reports test loss and perplexity, and `generate.py` uses the same checkpoint to continue the built-in prompt.

The default config selects SDPA and writes to `data/checkpoint_sdpa.pt`. For manual attention, set `use_sdpa: false` and `checkpoint_path: data/checkpoint_manual.pt` in `config.yaml`. For a fresh run, choose a new path or move the existing checkpoint first. Prepared data and checkpoints are stored locally. [Manual Attention config](reports/config_manual.yaml) · [SDPA config](reports/config_sdpa.yaml)
