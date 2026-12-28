SLUG: `lora-one`

# SELECTION: LoRA-One (arXiv 2502.01235), which sub-experiment to migrate to TPU v5e-1

Paper: *One-Step Full Gradient Could Suffice for Fine-Tuning LLMs, Provably and Efficiently* (Zhang, Liu, Chen; ICML 2025).
Code: https://github.com/YuanheZ/LoRA-One @ `b797a10dcb818e9553b57fa060baa7b00df4484d` (commit 1 of this repository).

Headline claim: initialising the LoRA adapters from the best rank-r approximation of the one-step full gradient
(Spectral-init, "LoRA-One") gives significant improvements over LoRA and its variants; the gains are largest on
small NLU datasets (CoLA, MRPC; Section 6.1, Table 2), and also hold for NLG (Table 3).

## Candidates

| # | Model | Dataset (paper number) | Train size → steps (bs 32, 1 epoch) | Est. run time on v5e-1 | Fits v5e-1 (16 GB) | Script/config in repo | Data/ckpt access |
|---|---|---|---|---|---|---|---|
| 1 | T5-base (220M), LoRA-One r=8 | GLUE **MRPC** (Table 2: 87.83 ± 0.37; LoRA 68.38) | 3,668 → 115 | ~5–15 min | yes (fp32, ~3 GB) | `run_exp.py` + `conf/model/t5base.yaml`, `load_mrpc` in `data.py` | public (`glue/mrpc`, `t5-base`) |
| 2 | T5-base, LoRA-One r=8 | GLUE CoLA (Table 2: 82.04 ± 0.22) | 8,551 → 268 | ~10–30 min | yes | same | public |
| 3 | T5-base, LoRA-One r=8 | GLUE SST-2 (Table 2: 94.53 ± 0.13) | 67,349 → 2,105 | ~1–2 h | yes | same | public |
| 4 | T5-base, LoRA-One r=8 | GLUE QNLI (Table 2: 93.37 ± 0.02) | 104,743 → 3,274 | ~1.5–3 h | yes | same | public |
| 5 | T5-base, LoRA-One r=8 | GLUE MNLI (Table 2: 85.89 ± 0.08) | 392,702 → 12,272 | > 5 h | yes | same | public |
| 6 | Llama-2-7B, LoRA-One r=8 | MetaMathQA-100k → GSM8K (Table 3: 60.44) | 100k, bs 32 | paper: 6 h 23 min on A100-40GB (Table 4) | no: 7B in bf16 is 13.5 GB of weights alone, paper reports 21.7 GB | `run_exp.py` (README command) | gated (Meta Llama-2 licence) |
| 7 | Llama-2-7B | Alpaca → MMLU / Code-Feedback → HumanEval (Table 3) | 52k / 100k | paper: 3.4 h / 6.4 h on A100 | no (23 GB) | same | gated |

## Choice: candidate 1, T5-base + LoRA-One (r = 8) on GLUE MRPC, seed 42

MRPC is the sub-experiment where Table 2 shows LoRA-One's largest gain (87.83 vs 68.38 for LoRA, +19.45 pp, and best of all eight
methods), and the paper states that "significant gains appear on the smaller benchmarks, i.e. CoLA and MRPC". That is the core of the
headline claim (one-step full gradient suffices). The repository ships the T5-base config (`conf/model/t5base.yaml`), the MRPC
loader and the soft-label accuracy metric used for MRPC/CoLA (`utils.compute_metrics`). A full run (115 optimiser steps, fp32,
batch 32, max length 128) fits easily on one v5e chip and takes minutes, so it is well inside the 4-hour budget. The data and
the model are public; no permission is needed. The Llama-2-7B experiments (Table 3) need gated weights and do not fit in 16 GB,
and MNLI would likely exceed the time budget. CoLA would have been an equally valid second choice.

## Exact command (from the repository's README pattern and configs) and hyperparameters

The README gives only Llama commands; for T5 the repository ships `conf/model/t5base.yaml` (epochs 1, batch 32, max length 128,
fp32, lr 1e-4, logging every step). I instantiate the README command pattern with the T5-base config and the paper's
MRPC settings (Appendix G.4, Table 10, and "scale parameters for LoRA-One ... 64 for MRPC"):

```bash
cd <repo> && WANDB_MODE=offline python run_exp.py -m model=t5base ++dataset_name=mrpc \
  model.epochs=1 model.eval_epochs=1 ++model.saving=false ++model.weight_decay=0.0 \
  +init=gradient ++init.direction=LoRA-One ++init.scale=stable ++init.stable_gamma=64 ++init.max_length=128 \
  +peft=all ++peft.lora_r=8 peft.use_rslora=True peft.lora_alpha=16 \
  model.learning_rate=1e-4 ++seed=42 wandb.name=lora-one-mrpc
```

| Hyperparameter | Value | Source |
|---|---|---|
| Model | `t5-base`, fp32 (`bf16: False`) | `conf/model/t5base.yaml`; Table 10 "Precision FP32" |
| Task | GLUE MRPC, train 3,668, evaluated on the validation split (408) with the soft binary-label accuracy | `data.load_mrpc`, `utils.compute_metrics` |
| LoRA | rank 8 on all linear layers (`+peft=all`), alpha 16, rsLoRA scaling alpha/sqrt(r), dropout 0 | Table 2 "rank 8", Table 10 "LoRA Alpha 16", README (`use_rslora=True`) |
| Init | LoRA-One, gradient from 8 samples (`bsz 1 × iters 8`), stable scale, gamma = 64 | `conf/init/gradient.yaml`, Table 10 "Gradient Batch Size 8", App. G.4 (gamma 64 for MRPC) |
| Optimiser | AdamW (β 0.9/0.999, ε 1e-8), lr 1e-4, weight decay 0, linear schedule, 100 warm-up steps | `utils.train_text_to_text_model`, `t5base.yaml` (lr 1e-4 is the config default and in the paper's grid) |
| Batch | global 32 = per-device 32 × accumulation 1 | `t5base.yaml`, Table 10 |
| Length | max length 128 (training and gradient estimation) | `t5base.yaml`, Table 10 "Sequence Length 128"; README: keep `init.max_length` = `model.max_length` |
| Schedule | 1 epoch = 115 optimiser steps; evaluation every `3668 // 32 = 114` steps (so one evaluation at step 114); checkpoint at the end of the epoch, plus the final adapter in `safe_results/` | `utils.train_text_to_text_model` |
| Seed | 42 (the config's sweeper default) | `conf/config.yaml` |

Notes. `++model.weight_decay=0.0` and `++model.saving=false` are required because `t5base.yaml` lacks these keys that `run_exp.py`
reads (the values equal Table 10 and the README default). `WANDB_MODE=offline` is required because the code calls
`wandb.init(entity="xxx")`; it changes no computation. The paper does not list the chosen per-task learning rate for LoRA-One on
T5 (only the grid {1e-3, 5e-4, 2e-4, 1e-4}); I keep the repository default 1e-4.

**Smoke caps** (both GPU and TPU smoke runs, same seed 42): `model.epochs=0.99`, i.e. `ceil(0.99 × 115) = 114` optimiser
steps (≥ 50), the one evaluation at step 114 and the end-of-epoch checkpoint, plus the final adapter save. Everything else is
unchanged. *Amended 2026-12-28 03:36 UTC, before any TPU run:* the first choice `model.epochs=0.5 model.eval_epochs=0.5` (58
steps) crashed on the GPU ([E8] #9) because the code uses `eval_epochs` as the Trainer's `save_total_limit`, which must be an
integer; with an integer `eval_epochs` the first evaluation is at step `3668 // 32 = 114`, so 0.99 epochs is the only cap that
still exercises the evaluation and the checkpoint save. The full run is short (115 steps), so the smoke is nearly as long.

## Consistency criteria (Part A.3), fixed before the first TPU run

Reference: one GPU full run (L4) of the original code with seed 42. TPU and GPU use different RNG streams on device (the random
sketch in `torch.svd_lowrank` for the init) and different matmul/reduction orders, so the runs cannot be bit-identical; with
the same seed, the data order and LoRA-One initial subspace are the same, so they should behave like two very close runs.

**Full-run criteria (all must pass):**

| ID | Metric | Threshold | Justification |
|---|---|---|---|
| F1 | MRPC validation accuracy at the last evaluation (step 114), the Table 2 metric | abs(TPU − GPU) ≤ **1.23 pp** (≈ 5 of 408 examples) | 1.23 pp is LoRA-One's margin over the best baseline on MRPC in Table 2 (87.83 vs LoRA-Pro 86.60); a smaller difference cannot change the paper's ranking. It is also ≈ 3.3 × the paper's 3-run std (0.37). |
| F2 | Validation loss at the last evaluation | relative diff ≤ **5 %** | Same evaluation; a loss shift > 5 % would indicate a numerical change in the model, not run-to-run noise at a fixed seed. |
| F3 | Training loss at step 1 (after the LoRA-One init, before any update) | relative diff ≤ **1 %** | Same seed → same batch and the same init subspace (Section 3/Algorithm 1: spectral init from the one-step gradient); this checks the gradient estimate + SVD init on the TPU. |
| F4 | Mean training loss over all 115 steps | relative diff ≤ **5 %** | Checks the whole training trajectory (Figure 1-style convergence claim), allowing small float drift. |
| F5 | Health | both runs: 115 steps, the evaluation ran, no NaN/Inf loss, final adapter checkpoint saved | Part A.1. |

**Smoke check (looser; 114 steps):**

| ID | Metric | Threshold |
|---|---|---|
| S1 | validation accuracy at step 114 | abs(TPU − GPU) ≤ 3.0 pp |
| S2 | training loss at step 1 | relative diff ≤ 2 % |
| S3 | mean training loss over the 114 steps | relative diff ≤ 10 % |
| S4 | health | 114 steps, evaluation ran, no NaN/Inf, adapter checkpoint saved |
