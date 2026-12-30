# GatedOPSD: Gated On-Policy Self-Distillation for Reasoning Models

<p align="center">
<a href="https://arxiv.org/pdf/2601.18734v3"><img src="https://img.shields.io/badge/Base%20Paper%20arXiv-2601.18734-b31b1b.svg"></a>
<a href="https://siyan-zhao.github.io/blog/2026/opsd/"><img src="https://img.shields.io/badge/OPSD%20Blog-Post-blue.svg"></a>
</p>

---
## Overview

**GatedOPSD** extends **On-Policy Self-Distillation (OPSD)** to stabilize and scale thinking-mode reasoning distillation — supporting both **self-distillation** and **cross-size distillation** (e.g., `4B → 4B` and `8B → 4B`) — without premature-stopping degeneration.

In standard OPSD, comparing an unprivileged student prompt against a reference-conditioned teacher prompt conflates the true reference signal with prompt-wrapper / RoPE-position mismatch (~75% spurious KL) and drives premature wrap-up collapse on long reasoning traces. **GatedOPSD** resolves this through a unified **4-level gating framework**:

1. **Attention Gate (Matched-Context Reference Masking + Aligned Dropout):** Both student and teacher consume the *exact same* `teacher_input_ids` (identical prompt wrapper and RoPE positions), differing only in a negative attention bias (`S` vs `T`) on the reference-solution span (`--student_ref_attn_bias_start`, `--teacher_reference_attn_bias`). Paired with **aligned bias-dropout** (`--student_ref_dropout 0.2` at `S=-6.0, T=-2.5`), this eliminates spurious prompt/RoPE KL (cutting `ΔNLL_c` by ~10×) while preventing reference-amplification shortcuts at high LoRA rank (e.g., `r=256`).
2. **Schedule Gate (Closed-Loop Adaptive Curriculum):** Splits student reference-bias annealing (`S: -2.2 → -4.0`) into `N=10` constant stages (`--adaptive_ref_stages 10`) and adaptively steps teacher bias (`T: -1.6 → -2.5`) to keep the EMA `opsd_loss` locked to its Stage-0 midpoint target.
3. **Loss / Teacher Gate (`log1p` Clipping, Entropy Gate & Confidence-Advantage Blending):** Uses `--jsd_clip_mode pointwise_log1p --jsd_token_clip_min -0.05` and `--teacher_entropy_gate` to suppress premature wrap-up bias. For cross-size distillation (`--teacher_model_name_or_path`), `--external_teacher_conf_gate` blends the external teacher (`α=0.5`) *only* on tokens where `H_self − H_ext > margin` (`0.1` nats), falling back to the frozen self-teacher elsewhere and preserving those math forks through the entropy gate.
4. **Rollout Gate (Optional Trajectory Surgery + Keypoint Loss):** Block-level (`--guided_rollout_block_size 256`) colocate vLLM drafting with KV-cached student / external-teacher verification (`H_student − H_ext > margin`), intervening with the external teacher's top-1 token on a stratified fraction of prompts (`--guided_rollout_prob 0.5`) and adding an un-diluted JSD loss against pure external-teacher logits at the recorded intervention keypoints (`--guided_rollout_keypoint_weight`).

### GatedOPSD Results on `Qwen3-4B` (Thinking Mode, 5 Benchmarks)

| Model | AIME24 | AIME25 | HMMT25 | AMO-Bench | Minerva | 4-Olym Avg | **5-Bench Avg** | `DiscGap / Δstop_w / ΔNLL_c` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Naive OPSD (`BaseGate`, 300) | `73.33%` | `64.44%` | `40.56%` | `8.83%` | `47.06%` | `46.79%` | `46.85%` | `+1.73 / +4.53 / +0.0107` |
| **Base `Qwen3-4B`** | `73.89%` | `65.28%` | `43.61%` | `12.67%` | `46.97%` | `48.86%` | **`48.48%`** | `0.00 / 0.00 / 0.0000` |
| + Attention Gate only (`Effect A`, `r=256`) | `72.50%` | `66.94%` | `41.11%` | `13.33%` | `46.69%` | `48.47%` | `48.12%` | `+1.32 / +1.21 / +0.0011` |
| + Schedule Gate (`r=64`, `adapt10s`) | `74.72%` | `66.39%` | `42.78%` | `12.50%` | `46.97%` | `49.10%` | `48.67%` | `+0.29 / +0.48 / +0.0008` |
| **`GatedOPSD` (`4B → 4B`, `r=256`)** | `74.44%` | `65.00%` | **`45.00%`** | **`14.00%`** | `47.61%` | **`49.61%`** | **`49.21%`** (`+0.73`) | `+0.65 / +0.67 / +0.0008` |
| **`GatedOPSD` (`8B → 4B`, `α=0.5, cg=0.1`)** | **`75.56%`** | **`66.11%`** | `42.78%` | `13.50%` | **`48.35%`** | `49.49%` | **`49.26%`** (`+0.78`) | `+0.82 / +0.84 / +0.0018` |

> **Evaluation settings:** thinking mode enabled, `temperature=1.0`, `top_p=0.95`, `max_new_tokens=38912`, `val_n=12` (AIME24, AIME25, HMMT25, AMO-Bench) and `val_n=4` (Minerva).

## Updates

- **Dec 2026**: Introduced **GatedOPSD** — matched-context (RoPE-aligned) reference attention masking, aligned bias-dropout, closed-loop 10-stage adaptive curriculum, `pointwise_log1p` + entropy gating, confidence-advantage gated cross-size distillation, optional KV-cached guided rollouts with keypoint loss, and fast zero-generation stop-calibration screening (`scripts/eval_stop_calibration.py`).

- **Mar 18, 2026**: Released updated upstream OPSD code (fixed chat template / ZeRO-2 bugs and added per-token point-wise KL clipping).

- **Mar 3, 2026**: Initial OPSD code release.

## Installation


```bash
conda env create -f environment.yml
conda activate opsd
```

On Linux x86-64, the environment installs the FlashAttention 2.8.3 wheel for Python 3.10 and PyTorch 2.8 with CUDA 12. For a different PyTorch or CUDA build, check the [FlashAttention releases page](https://github.com/Dao-AILab/flash-attention/releases) for a matching wheel. To build from source, install PyTorch and make the CUDA toolkit available first, then run:

```bash
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

The code uses `trl`'s experimental GOLD trainer as a base.

## Repository Structure

```
├── opsd_trainer.py                    # SelfDistillationTrainer (GatedOPSD core)
├── data_collator.py                   # Matched-context & reference-span mask collator
├── opsd_train.py                      # GatedOPSD / OPSD training entry point
├── sft_train.py                       # SFT baseline training entry point
├── grpo_train.py                      # GRPO baseline training entry point
├── accelerate.yaml                    # Accelerate config (DeepSpeed ZeRO-2)
├── scripts/
│   ├── run_opsd_4b.sh                 # Qwen3-4B launch script
│   ├── run_opsd_1b.sh                 # Qwen3-1.7B launch script
│   ├── run_opsd_8b.sh                 # Qwen3-8B launch script
│   ├── eval_stop_calibration.py       # Fast (~10s/ckpt) zero-gen DiscGap / Δstop_w screen
│   ├── run_sft.sh                     # SFT baseline launch script
│   └── run_grpo.sh                    # GRPO baseline launch script
└── eval/
    ├── evaluate_math.py               # vLLM evaluation script (auto LoRA rank & long-path safe)
    └── run_eval.sh                    # Evaluation wrapper script
```

## Quick Start

### 1. GatedOPSD on `Qwen3-4B` (4× H200 / H100)

**Self-distillation (`4B → 4B`, `49.21%` 5-bench / `49.61%` 4-olym):**
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 PER_DEVICE_BS=8 OPSD_MAX_STEPS=600 OPSD_SAVE_STEPS=100 \
bash scripts/run_opsd_4b.sh \
  --run_config qwen34b_think_gen2048_hardmix10k_basegate_sturef_s600_r256 \
  --dataset_name data/hardmix_10k.json \
  --student_thinking --teacher_thinking \
  --max_completion_length 2048 \
  --lora_r 256 --lora_alpha 512 \
  --teacher_reference_attn_bias \
  --teacher_reference_attn_bias_start -1.6 --teacher_ref_attn_bias_end -2.5 \
  --jsd_clip_mode pointwise_log1p --jsd_token_clip_min -0.05 \
  --teacher_entropy_gate \
  --student_ref_attn_bias_start -2.2 --student_ref_attn_bias_end -4.0 \
  --student_ref_anneal_ratio 0.67 \
  --student_ref_dropout 0.2 --student_ref_dropout_bias -6.0 --student_ref_dropout_teacher_bias -2.5 \
  --adaptive_ref_stages 10
```

**Cross-size confidence-gated distillation (`8B → 4B`, `49.26%` 5-bench SOTA):**
Add the following flags to the command above:
```bash
  --teacher_model_name_or_path Qwen/Qwen3-8B \
  --external_teacher_blend_alpha 0.5 \
  --external_teacher_conf_gate \
  --external_teacher_conf_margin 0.1
```

**Optional Rollout Gate (Trajectory Surgery + Keypoint Loss):**
Add to the `8B → 4B` command above to enable block-level `8B` intervention + keypoint JSD loss:
```bash
  --guided_rollout_block_size 256 \
  --guided_rollout_prob 0.5 \
  --guided_rollout_margin 0.6 \
  --guided_rollout_max_interventions 8 \
  --guided_rollout_keypoint_weight 0.05
```

**Fast Stop-Calibration Diagnostic (~10s/checkpoint, zero generation):**
Screen checkpoints for premature-stopping degeneration (`Δstop_w`), discrimination (`DiscGap`), and drift (`ΔNLL_c`) before running full vLLM evals:
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_stop_calibration.py \
  output/<run_dir>/checkpoint-300 output/<run_dir>/checkpoint-600
```

### 2. Upstream OPSD Quick Start (`Qwen3-1.7B`)

For the Qwen3.5 2B LoRA setup on 4x RTX 5090 with DeepSpeed and W&B, see
[docs/qwen35_5090_training.md](docs/qwen35_5090_training.md).

Reproduce results on Qwen3-1.7B (🚀 training only takes **~15 minutes** on 4×H100 and peaks within 100 steps):

```bash
bash scripts/run_opsd_1b.sh
```
Evaluation: (evaluation takes ~ 30-50 minutes on 4xh100 for each checkpoint) 
```bash
cd eval
bash run_eval.sh
```

The launcher defaults to `aime24`. Repeat `--dataset` to evaluate datasets in order, for example `bash run_eval.sh --dataset aime25 --dataset math500 25 50`. Set `BASE_MODEL` to select the model or `EXP_DIR` to override the inferred experiment directory.

By default, the launcher creates a standalone W&B run in project `OPSD` for each dataset and checkpoint. For example, `SKIP_BASELINE=1 EXP_DIR=output/my-experiment bash eval/run_eval.sh --dataset aime25 400` creates `my-experiment-checkpoint-400-aime25`. A standalone baseline uses `baseline` in place of `checkpoint-400`. Set `WANDB_MODE=disabled` to skip tracking, or override `OPSD_EVAL_WANDB_PROJECT` or `OPSD_EVAL_WANDB_ENTITY` to change the destination.

Pass `--resume-training` to log to an existing training run instead. Set `OPSD_EVAL_WANDB_TRAIN_RUN_ID` to select the run explicitly. Otherwise, the evaluator searches local `wandb/run-*` logs for the newest training run whose saved `output_dir` matches `EXP_DIR`. It checks the current directory and repository root by default; set `WANDB_DIR` to the parent of `wandb/` if your training logs are elsewhere. If no local run matches or W&B rejects the resume, evaluation warns and continues without tracking.

Progressive accuracy is logged as `<dataset>-acc` (for example, `aime25-acc` or `aime24-acc`) against `<dataset>-completed-generations`. Baseline and checkpoint evaluations of the same dataset share that dataset's series within a run.

### Evaluation Results across Tasks on Qwen3-1.7B

## Thinking Mode Eval:

<div align="center">
<table>
<tr>
<th align="center">AIME24</th>
<th align="center">AIME25</th>
<th align="center">HMMT25</th>
</tr>
<tr>
<td>

| Step | Avg@12 |
|---|---|
| Base | 51.5% |
| 25 | 51.4% |
| 50 | 52.8% |
| 75 | 54.4% |
| 100 | 57.2% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 36.7% |
| 25 | 42.5% |
| 50 | 43.9% |
| 75 | 40.6% |
| 100 | 41.1% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 23.1% |
| 25 | 24.7% |
| 50 | 27.8% |
| 75 | 26.9% |
| 100 | 29.2% |

</td>
</tr>
</table>
</div>

> **Evaluation settings:** temperature=1.0, thinking mode enabled, max new tokens=38912, top-p=none, top-k disabled, min-p=0, presence penalty=0, num samples=12

**Reproducibility note:** The results above report Avg@12 using a single seed run, so some variation across runs is expected. We acknowledge that multi-seed evaluation should be adopted and more reliable. For reference, the authors of [OP²SD](https://github.com/MBZUAI-reasoninglab/OP2SD#results-snapshot) have independently evaluated OPSD across 4 decoding seeds; their results may serve as a helpful reference.


## Non-Thinking Mode

OPSD can also run in non-thinking setting where both the Qwen student and teacher are enabled_thinking=False during training (`--student_thinking False --teacher_thinking False`) and evaluated with non-thinking inference (`--no_thinking`), with faster evaluation time than thinking mode.

Training:
```bash
bash scripts/run_opsd_4b_nonthink.sh
bash scripts/run_opsd_8b_nonthink.sh
```

Evaluation:
```bash
cd eval
bash run_eval_nonthink.sh
```

### Evaluation Results with Non-Thinking Mode across Models

#### Qwen3-8B (`--jsd_token_clip 1e-7`)

<div align="center">
<table>
<tr>
<th align="center">AIME24</th>
<th align="center">AIME25</th>
<th align="center">HMMT25</th>
</tr>
<tr>
<td>

| Step | Avg@12 |
|---|---|
| Base | 26.4% |
| 50 | 49.7% |
| 75 | 45.3% |
| 100 | 38.3% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 19.7% |
| 50 | 35.0% |
| 75 | 26.9% |
| 100 | 27.5% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 10.8% |
| 50 | 18.3% |
| 75 | 17.5% |
| 100 | 15.3% |

</td>
</tr>
</table>
</div>

#### Qwen3-4B (`--jsd_token_clip 1e-6`)

<div align="center">
<table>
<tr>
<th align="center">AIME24</th>
<th align="center">AIME25</th>
<th align="center">HMMT25</th>
</tr>
<tr>
<td>

| Step | Avg@12 |
|---|---|
| Base | 23.1% |
| 50 | 20.3% |
| 75 | 27.5% |
| 100 | 31.1% |
| 150 | 32.8% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 21.4% |
| 50 | 21.4% |
| 75 | 20.8% |
| 100 | 21.1% |
| 150 | 21.9% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 10.8% |
| 50 | 11.1% |
| 75 | 13.1% |
| 100 | 16.4% |
| 150 | 14.4% |

</td>
</tr>
</table>
</div>

#### Qwen3-1.7B (`--jsd_token_clip 1e-6`)

<div align="center">
<table>
<tr>
<th align="center">AIME24</th>
<th align="center">AIME25</th>
<th align="center">HMMT25</th>
</tr>
<tr>
<td>

| Step | Avg@12 |
|---|---|
| Base | 11.9% |
| 50 | 15.0% |
| 75 | 13.9% |
| 100 | 12.5% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 9.2% |
| 50 | 6.2% |
| 75 | 8.3% |
| 100 | 8.1% |

</td>
<td>

| Step | Avg@12 |
|---|---|
| Base | 5.0% |
| 25 | 7.2% |
| 50 | 5.8% |
| 75 | 5.0% |

</td>
</tr>
</table>
</div>

> **Evaluation settings:** temperature=1.0, non-thinking mode, num samples=12.



## Key GatedOPSD & OPSD Arguments

| Argument | Default | Description |
|---|---|---|
| `--student_ref_attn_bias_start` / `_end` | `None` / `-4.0` | **Attention Gate:** Enables matched-context (RoPE-aligned) reference masking for the student on `teacher_input_ids`, annealing the reference-span attention logit bias from `start` to `end` over `--student_ref_anneal_ratio` of training. |
| `--student_ref_dropout` | `0.2` | Fraction of training microbatches applying **aligned bias-dropout** (`--student_ref_dropout_bias -6.0`, `--student_ref_dropout_teacher_bias -2.5`) on `teacher_input_ids` to prevent reference-amplification shortcuts at high LoRA rank. |
| `--teacher_reference_attn_bias` | `False` | Enables negative attention logit bias on the teacher's reference span (`--teacher_reference_attn_bias_start`, `--teacher_ref_attn_bias_end`). |
| `--adaptive_ref_stages` | `0` | **Schedule Gate:** If `>= 2` (e.g. `10`), splits student ref-bias annealing into `N` constant stages and adaptively steps teacher ref-bias down to hold EMA `opsd_loss` at the Stage-0 midpoint target. |
| `--jsd_clip_mode` / `--jsd_token_clip_min` | `pointwise` / `None` | **Loss Gate:** Use `pointwise_log1p` with `--jsd_token_clip_min -0.05` for smooth logarithmic clipping of extreme per-token JSD contributions. |
| `--teacher_entropy_gate` | `False` | Filters out tokens where the reference-conditioned teacher has lower entropy than the unprivileged base model (mitigating premature wrap-up bias), while preserving `external_teacher_conf_gate` tokens. |
| `--teacher_model_name_or_path` | `None` | Optional external frozen teacher (e.g. `Qwen/Qwen3-8B`) for cross-size distillation. |
| `--external_teacher_blend_alpha` | `1.0` | Logit-space blending weight for the external teacher vs. frozen self-teacher (chunked in-place to save ~26 GiB VRAM). |
| `--external_teacher_conf_gate` / `_margin` | `False` / `0.1` | **Teacher Gate:** Applies `--external_teacher_blend_alpha` *only* on tokens where `H_self − H_ext > margin` (falling back to frozen self-teacher elsewhere). |
| `--guided_rollout_block_size` / `_prob` / `_margin` / `_max_interventions` | `0` / `0.5` / `0.2` / `8` | **Rollout Gate:** Enables block-level colocate vLLM drafting with KV-cached student/external-teacher verification and top-1 intervention where `H_student − H_ext > margin`. |
| `--guided_rollout_keypoint_weight` | `0.0` | Adds an extra un-diluted JSD loss against pure external-teacher logits at the recorded guided-rollout intervention keypoints (separate from `opsd_loss`). |
| `--fixed_teacher` | `False` | Fix the self-teacher to the initial policy (step 0) by disabling LoRA adapters during teacher forward passes. |
| `--use_tinker_loss` | `False` | Use sampled-token policy-gradient objective instead of full-vocabulary JSD. More memory efficient, but unclipped. |
| `--max_completion_length` | — | Student generation length for distillation (`2048` in our main `GatedOPSD` runs; `1024` in upstream OPSD). |
| `--beta` | — | Interpolation weight for the JSD mixture distribution (`0` = forward KL, `1` = reverse KL). |
| `--jsd_token_clip` | `0.05` | Upper clip for point-wise JSD loss contributions before summing over vocabulary. |
| `--reason_first` | `False` | Prepend an explicit rationalization to the teacher context before distillation. |
| `--run_config` | `None` | Custom name suffix for the output directory and WandB run. |

### SFT Baseline

See [`scripts/run_sft.sh`](scripts/run_sft.sh).

### GRPO Baseline

See [`scripts/run_grpo.sh`](scripts/run_grpo.sh).

### Acknowledgements
Our implementation builds on [TRL GOLD Trainer](https://huggingface.co/docs/trl/gold_trainer). We sincerely thank [@simran135](https://github.com/simran135) and [@beanie00](https://github.com/beanie00) for identifying the prompt template bugs and the zero-2 issue, respectively!

## Citation
If you find this work useful, please consider citing:
```bibtex
@article{li2027gatedopsd,
  title={GatedOPSD: Stabilizing On-Policy Self-Distillation for Reasoning Models via Multi-Level Gating},
  author={Li, Shaohua and Sui, Xiuchao and Sun, Xiaobing and Wu, Yuhang and Zhou, Jun and Goh, Rick and Liu, Yong},
  journal={arXiv preprint arXiv:27XX.XXXXX},
  year={2027}
}
```
