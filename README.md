# LoopLM-C 50M (52.3M) — Offline Pretraining, Distillation & Assistant SFT Archive

An end-to-end, fully offline Apple Silicon (MLX) training, distillation, and evaluation archive for **LoopLM-C** (`52,307,712` parameters), trained from random initialization up to **500M tokens** on an 8 GiB Apple M2 MacBook.

---

## 1. Model Architecture

- **Variant**: `LoopLM-C` ([`src/model.py`](src/model.py))
- **Parameters**: `52,307,712` (52.3M)
- **Recurrence**: `1 Prelude + 4 Core blocks looped R=4 + 1 Coda = 18 effective layers`
- **Hidden / Heads / Context**: `d_model=768`, `n_heads=12`, RoPE, SwiGLU (`3 * width`), RMSNorm
- **Tokenizer**: Frozen `8,192`-vocab SentencePiece BPE with byte fallback ([`tokenizer/looplm-8192.model`](tokenizer/looplm-8192.model), ~1.06 Chinese chars/token)

---

## 2. Repository Layout

- [`src/`](src/): Training (`trainer.py`, `tools/train_zh_fast.py`), data packing, evaluation (`evaluator.py`), and chat CLI (`tools/chat.py`).
- [`tokenizer/`](tokenizer/): Frozen `looplm-8192.model` and `.vocab`.
- [`benchmarks/`](benchmarks/): Private **LoopBench** (`core` + `extended`, `dev` + `test`) and **Language Modeling** holdout (`dev.jsonl.gz`, `test.jsonl.gz`), plus [`build_loopbench.py`](benchmarks/build_loopbench.py) and [`data_profile.json`](benchmarks/data_profile.json).
- [`distillation/`](distillation/): Program-verified Gemma 4 E2B distillation datasets (`D1-program-answers.jsonl`, `D2-gemma-verified.jsonl`, and 1,200 Simplified Chinese summary/rewrite pairs in `sft-zh-assistant-distilled.jsonl`).
- [`results/`](results/): Complete per-step training `metrics.jsonl`, `config.json`, and evaluation summaries across all stages (`C100M` → `C200M-enriched` → `C300M-zh` → `C300M-zh-SFT` → `C500M-zh-pure` → `C500M-zh-pure-SFT`), including [`paper-diagnostics-2026-12-07.json`](results/evaluations/paper-diagnostics-2026-12-07.json).
- [`docs/`](docs/): Archive summary and offline verification manifests.
- [`paper/`](paper/): Full 10-page Chinese research report ([`LoopLM-Paper.pdf`](paper/LoopLM-Paper.pdf)).

---

## 3. Benchmark Results Summary

### Development Set Progression (`context=512`, `repeats=4`)

| Stage / Model | Cumulative Tokens | Pure-SC Web PPL ↓ | Pure-SC Wiki PPL ↓ | Mixed-Trad Orig Dev PPL ↓ | Year Extraction (32, rand 25%) ↑ | ChID (692, rand 10%) ↑ | C³ (256, rand 26.9%) ↑ | Sampled Writing Stop / Loop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `C100M` | 100M | — | — | 12.13 | — | 12.0% (83) | 32.8% (84) | — |
| `C200M-enriched` | 200M | 51.72 *(all web)* | 18.20 *(mixed)* | 10.29 | 81.3% (26) | 11.7% (81) | 35.9% (92) | — |
| `C300M-zh` (base) | 300M | 31.59 *(all web)* | 17.99 *(mixed)* | **10.11** | 81.3% (26) | **15.8% (109)** | 35.9% (92) | 85.9% / 9.4% |
| `C300M-zh-SFT` (`s219`) | 300M + SFT | 28.91 *(pure SC)* | 18.61 *(pure SC)* | 10.47 | **87.5% (28)** | 13.3% (92) | **37.9% (97)** | **96.9% / 0.0%** |
| `C500M-zh-pure` (base) | 500M *(pure SC)* | **21.58** *(pure SC)* | 14.47 *(pure SC)* | 39.98 *(Trad forgotten)* | 75.0% (24) | — | — | 78.1% / 9.4% |
| `C500M-zh-pure-SFT` (`s200`) | 500M + SFT | **22.09** *(pure SC)* | **14.40** *(pure SC)* | 41.58 *(Trad forgotten)* | 84.4% (27) | 13.6% (94) | 35.9% (92) | SC **88.2% / 2.0%** |

- **Held-out Full Test (`C300M-zh`, [`results/evaluations/round3-final-report.json`](results/evaluations/round3-final-report.json))**:
  - Language Modeling (698 docs, 505,630 tokens): PPL `11.60`, next-token accuracy `53.15%`
  - CLUE 1.0 ChID (23,209 blanks): `14.43%`
  - CLUE 1.0 C³ (3,892 questions): `35.79%`
  - LoopBench Core (4,000 items): `4.50%` (`id` `8.06%`, `length_ood` `3.19%`, `format_ood` `0.00%`)
- **Paired Script-Variant Counterfactual & Recurrence-Depth Ablation ([`results/evaluations/paper-diagnostics-2026-12-07.json`](results/evaluations/paper-diagnostics-2026-12-07.json))**:
  - **Frozen Test T2S Counterfactual (698 docs, 505K tokens)**: On untouched Simplified Chinese (`140` docs), `C500M-zh-pure` drops PPL from `10.23` (`C300M-zh-SFT`) to **`8.72`** (`-14.7%`); on Traditional-containing docs converted with `CFStringTransform` (`342` docs), PPL drops from `25.83` to **`18.89`** (`-26.9%`), bringing overall T2S test PPL from `12.35` down to **`11.18`** (`-9.5%`), whereas unnormalized Traditional text increases from `24.83` to `229.25`.
  - **Recurrence Depth (`R=1..8` on frozen dev)**: Monotonic refinement from `R=1 → 4` (`60.13 → 10.93` on `C300M-zh-SFT`, `63.91 → 9.95` on `C500M-zh-pure` T2S dev PPL) and monotonic degradation for `R>4` (`13.51` and `12.69` at `R=8`), showing fixed-`R` training does not extrapolate at test time.
  - **Apple M2 Precision Micro-Benchmark**: `mx.compile` + FP16 mixed precision (`mb=2`) reaches **`1,946.7 tok/s`** (`+51.0%` over eager FP32 `1,288.9 tok/s`, and `+14.6%` over compiled BF16 `1,698.0 tok/s`).
- **Key Takeaway**: Concentrating the final 200M tokens on pure Simplified Chinese via macOS `CFStringTransform` + FP16 mixed-precision (`1,641 tok/s` sustained over 6,104 steps on Apple M2) cut pure Simplified Chinese perplexity substantially across both dev and frozen test sets, while naturally trading off Traditional Chinese capacity (`C300M-zh-SFT` remains the balanced Trad+Simp checkpoint).

---

## 4. Download Weights & Run Locally (Apple Silicon / MLX)

The 3 archived `model.safetensors` weights (~200 MB each) are hosted in **GitHub Release `v1.0`**:

- `C500M-zh-pure-SFT-step-00000200.tar.gz` — 500M Pure Simplified Chinese SFT (best pure-SC perplexity)
- `C500M-zh-pure-step-00006104.tar.gz` — 500M Pure Simplified Chinese Pretrained Base
- `C300M-zh-SFT-step-00000219.tar.gz` — 300M Balanced Trad+Simp SFT (highest `C³` & reading score)

```bash
# 1. Clone repo and install dependencies on Apple Silicon Python 3.12
git clone https://github.com/k4its1t/looplm-50m-zh.git
cd looplm-50m-zh
python3 -m venv .venv && source .venv/bin/activate
pip install mlx numpy pyarrow sentencepiece pyahocorasick

# 2. Download and extract a v1.0 Release checkpoint (e.g., 500M SFT)
mkdir -p weights
gh release download v1.0 -p "C500M-zh-pure-SFT-step-00000200.tar.gz" -D weights
tar -xzf weights/C500M-zh-pure-SFT-step-00000200.tar.gz -C weights

# 3. Chat interactively (or pass --prompt "...")
python src/tools/chat.py --run weights/C500M-zh-pure-SFT-step-00000200
```
