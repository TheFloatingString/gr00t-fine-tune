# NVIDIA Isaac-GR00T Mini Fine-Tune on Modal

Minimal, reproducible pipeline for fine-tuning **NVIDIA Isaac-GR00T** (`NVIDIA/Isaac-GR00T`) on **Modal** following [`getting_started/finetune_new_embodiment.md`](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/finetune_new_embodiment.md), built on `nvcr.io/nvidia/isaac-sim:6.0.0` with an isolated `uv` virtual environment for `Isaac-GR00T`.

## Prerequisites

- Modal CLI authenticated (`uv run modal setup`)
- Modal Hugging Face secret (`huggingface` / `huggingface-secret`) with `HF_TOKEN` and accepted access for `nvidia/GR00T-N1.7-3B` (and its `nvidia/Cosmos-Reason2-2B` backbone)

## Usage

### 1. Preflight Check (GPU, Isaac Sim 6.0.0, GR00T venv, Git LFS dataset, HF access)

```powershell
.venv\Scripts\python.exe -u -m modal run modal_app.py::preflight
```

### 2. Run 50-Step Mini Fine-Tune + Open-Loop Evaluation

Runs `gr00t/experiment/launch_finetune.py` on the repo-bundled 5-episode SO-100 dataset (`demo_data/cube_to_bowl_5` + `examples/SO100/so100_config.py` + `NEW_EMBODIMENT`), saves checkpoints to the `gr00t-finetune-outputs` Modal Volume, runs `open_loop_eval.py`, and downloads logs + plots to `./outputs/<run_id>/`:

```powershell
.venv\Scripts\python.exe -u -m modal run modal_app.py --max-steps 50 --save-steps 50 --global-batch-size 8
```

### 3. Inspect or Download Saved Checkpoints

```powershell
.venv\Scripts\python.exe -m modal volume ls gr00t-finetune-outputs
.venv\Scripts\python.exe -m modal volume get gr00t-finetune-outputs <run_id>/checkpoints ./outputs/<run_id>/checkpoints
```
