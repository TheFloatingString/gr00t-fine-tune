"""Modal application for fine-tuning NVIDIA Isaac-GR00T on nvcr.io/nvidia/isaac-sim:6.0.0.

Usage:
  # 1. Verify GPU, CUDA, Isaac Sim 6.0.0, GR00T venv, Git LFS dataset, and HF access:
  .venv\\Scripts\\python.exe -u -m modal run modal_app.py::preflight

  # 2. Run a 2,000-step fine-tune on demo_data/cube_to_bowl_5 with W&B + val loss every 100 steps:
  .venv\\Scripts\\python.exe -u -m modal run modal_app.py --max-steps 2000 --save-steps 500 --eval-every-steps 100 --use-wandb
"""

from __future__ import annotations

import os
import subprocess
import time
import uuid
from pathlib import Path

import modal

app = modal.App("gr00t-mini-finetune")

# Persistent Modal Volumes (reusing Isaac cache volume names from nurec-demo)
hf_cache_vol = modal.Volume.from_name("gr00t-hf-cache", create_if_missing=True)
outputs_vol = modal.Volume.from_name("gr00t-finetune-outputs", create_if_missing=True)
ov_cache_vol = modal.Volume.from_name("isaac-ov-cache", create_if_missing=True)
nv_cache_vol = modal.Volume.from_name("isaac-nv-cache", create_if_missing=True)

# Prefer A100-80GB for 3B VLA fine-tuning; fall back automatically if congested
DEFAULT_GPU = ["A100-80GB", "L40S", "H100"]

# Combine existing HF and W&B secrets so whichever token key is newest takes effect
ALL_SECRETS = [
    modal.Secret.from_name("huggingface-secret"),
    modal.Secret.from_name("huggingface"),
    modal.Secret.from_name("wandb-api-key"),
    modal.Secret.from_name("wandb-secret"),
]

GROOT_DIR = "/opt/Isaac-GR00T"
GROOT_PYTHON = "/opt/Isaac-GR00T/.venv/bin/python"
GROOT_CUDA_HOME = "/opt/Isaac-GR00T/.venv/lib/python3.12/site-packages/nvidia/cuda_nvcc"
OUTPUTS_DIR = Path("/outputs")

# ---------------------------------------------------------------------------
# Container Image: NVIDIA Isaac Sim 6.0.0 + isolated Isaac-GR00T uv venv
# (Keep layers identical to preserve Modal's cached image!)
# ---------------------------------------------------------------------------
isaac_groot_image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/isaac-sim:6.0.0",
        add_python="3.12",
    )
    .apt_install(
        "git",
        "git-lfs",
        "curl",
        "ffmpeg",
        "libgl1",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "build-essential",
        "ninja-build",
        "vulkan-tools",
        "libvulkan1",
        "xvfb",
    )
    .pip_install("uv")
    .env(
        {
            "ACCEPT_EULA": "Y",
            "PRIVACY_CONSENT": "Y",
            "OMNI_KIT_ACCEPT_EULA": "yes",
            "OMNI_KIT_ALLOW_ROOT": "1",
            "CARB_RENDERER_USE_VULKAN": "1",
            "HF_HOME": "/root/.cache/huggingface",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "WANDB_DISABLED": "true",
            "UV_LINK_MODE": "copy",
        }
    )
    .run_commands(
        "mkdir -p /root/.cache/huggingface /root/.cache/ov /root/.nv/ComputeCache /outputs",
        "git lfs install",
        f"git clone --depth 1 https://github.com/NVIDIA/Isaac-GR00T.git {GROOT_DIR}",
        f"cd {GROOT_DIR} && git lfs pull",
        f"cd {GROOT_DIR} && UV_PROJECT_ENVIRONMENT={GROOT_DIR}/.venv uv sync --python 3.12",
        f'{GROOT_PYTHON} -c "import torch, gr00t; print(\'GR00T image build OK | torch:\', torch.__version__)"',
    )
    .run_commands(
        # Isaac Sim 6.0.0 is a runtime image without nvcc; install nvcc so DeepSpeed/Accelerate sees CUDA_HOME/bin/nvcc
        "apt-get update && apt-get install -y --no-install-recommends nvidia-cuda-toolkit && rm -rf /var/lib/apt/lists/*",
        "/usr/bin/nvcc -V",
    )
    .entrypoint([])
)


# Helper script written at runtime to run launch_finetune with held-out validation loss every N steps
VAL_WRAPPER_SCRIPT = r'''
import copy
import json
import os
import runpy
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from transformers import TrainerCallback

import gr00t.experiment.experiment as exp_mod


def split_lerobot_dataset(src_dir: Path, train_dir: Path, val_dir: Path, val_ep_idx: int = 4) -> tuple[Path, Path]:
    """Split a small LeRobot v2 dataset into train (all episodes except val_ep_idx) and val (val_ep_idx)."""
    for d in (train_dir, val_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    with (src_dir / "meta" / "episodes.jsonl").open("r", encoding="utf-8") as f:
        episodes = [json.loads(line) for line in f if line.strip()]

    with (src_dir / "meta" / "info.json").open("r", encoding="utf-8") as f:
        info = json.load(f)

    if len(episodes) < 2:
        raise ValueError(f"Need at least 2 episodes to split train/val, found {len(episodes)}")
    if val_ep_idx >= len(episodes):
        val_ep_idx = len(episodes) - 1

    train_eps = [ep for ep in episodes if ep["episode_index"] != val_ep_idx]
    val_eps = [ep for ep in episodes if ep["episode_index"] == val_ep_idx]

    video_root = src_dir / "videos" / "chunk-000"
    video_keys = sorted(p.name for p in video_root.iterdir() if p.is_dir()) if video_root.exists() else []

    for split_dir, split_eps in ((train_dir, train_eps), (val_dir, val_eps)):
        (split_dir / "meta").mkdir(parents=True, exist_ok=True)
        (split_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        for vk in video_keys:
            (split_dir / "videos" / "chunk-000" / vk).mkdir(parents=True, exist_ok=True)

        # Copy modality.json & tasks.jsonl (let GR00T recompute stats on train split cleanly)
        for meta_name in ("modality.json", "tasks.jsonl"):
            src_meta = src_dir / "meta" / meta_name
            if src_meta.exists():
                shutil.copy2(src_meta, split_dir / "meta" / meta_name)

        new_eps = []
        total_frames = 0
        for new_idx, ep in enumerate(split_eps):
            old_idx = ep["episode_index"]
            old_stem = f"episode_{old_idx:06d}"
            new_stem = f"episode_{new_idx:06d}"

            # Copy parquet and rewrite episode_index column if needed
            src_pq = src_dir / "data" / "chunk-000" / f"{old_stem}.parquet"
            dst_pq = split_dir / "data" / "chunk-000" / f"{new_stem}.parquet"
            import pyarrow as pa
            import pyarrow.parquet as pq
            table = pq.read_table(src_pq)
            if "episode_index" in table.column_names:
                col_i = table.column_names.index("episode_index")
                new_col = pa.array([new_idx] * table.num_rows, type=table.schema.field(col_i).type)
                table = table.set_column(col_i, "episode_index", new_col)
            pq.write_table(table, dst_pq)

            for vk in video_keys:
                src_mp4 = src_dir / "videos" / "chunk-000" / vk / f"{old_stem}.mp4"
                dst_mp4 = split_dir / "videos" / "chunk-000" / vk / f"{new_stem}.mp4"
                if src_mp4.exists():
                    os.symlink(src_mp4.resolve(), dst_mp4)

            ep_copy = dict(ep)
            ep_copy["episode_index"] = new_idx
            new_eps.append(ep_copy)
            total_frames += int(ep.get("length", table.num_rows))

        with (split_dir / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as f:
            for ep in new_eps:
                f.write(json.dumps(ep) + "\n")

        split_info = copy.deepcopy(info)
        split_info["total_episodes"] = len(new_eps)
        split_info["total_frames"] = total_frames
        split_info["total_videos"] = len(new_eps) * len(video_keys)
        split_info["splits"] = {"train": f"0:{len(new_eps)}"}
        with (split_dir / "meta" / "info.json").open("w", encoding="utf-8") as f:
            json.dump(split_info, f, indent=4)

    print(
        f"[val-split] Split {src_dir}: train={len(train_eps)} eps -> {train_dir}, "
        f"val={len(val_eps)} ep (orig ep {val_ep_idx}) -> {val_dir}",
        flush=True,
    )
    return train_dir, val_dir


def _move_to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_move_to_device(v, device) for v in obj)
    return obj


def _save_loss_plot(train_hist: list[dict], val_hist: list[dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    if train_hist:
        ax.plot(
            [p["step"] for p in train_hist],
            [p["loss"] for p in train_hist],
            label="Train Loss",
            color="#1f77b4",
            linewidth=1.6,
            alpha=0.9,
        )
    if val_hist:
        ax.plot(
            [p["step"] for p in val_hist],
            [p["val_loss"] for p in val_hist],
            label="Validation Loss (held-out ep 4)",
            color="#ff7f0e",
            marker="o",
            markersize=4,
            linewidth=2.0,
        )
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Flow-Matching Loss")
    ax.set_title("GR00T-N1.7-3B Fine-Tuning: Train vs. Held-Out Validation Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


class ValLossCallback(TrainerCallback):
    def __init__(self, val_dataset, data_collator, eval_every: int, val_batches: int, batch_size: int, run_dir: Path):
        self.val_dataset = val_dataset
        self.data_collator = data_collator
        self.eval_every = eval_every
        self.val_batches = val_batches
        self.batch_size = batch_size
        self.run_dir = run_dir
        self.train_hist: list[dict] = []
        self.val_hist: list[dict] = []

    def _compute_val_loss(self, model) -> float:
        was_training = model.training
        model.eval()
        device = next(model.parameters()).device
        loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            collate_fn=self.data_collator,
            num_workers=0,
        )
        losses = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i, batch in enumerate(loader):
                if i >= self.val_batches:
                    break
                batch = _move_to_device(batch, device)
                out = model(**batch)
                loss_val = out["loss"] if isinstance(out, dict) else out.loss
                losses.append(float(loss_val.detach().float().cpu().item()))
        if was_training:
            model.train()
        return sum(losses) / max(len(losses), 1)

    def _log_val(self, model, step: int) -> None:
        val_loss = self._compute_val_loss(model)
        self.val_hist.append({"step": step, "val_loss": val_loss})
        print(f"[val] step={step} val/loss={val_loss:.4f} (over {self.val_batches} batches)", flush=True)
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({"val/loss": val_loss, "eval/loss": val_loss}, step=step)
        except Exception as e:
            print(f"[val] wandb log warning: {e}", flush=True)
        self._flush_artifacts()

    def _flush_artifacts(self) -> None:
        metrics_path = self.run_dir / "train_val_metrics.json"
        metrics_path.write_text(
            json.dumps({"train": self.train_hist, "val": self.val_hist}, indent=2),
            encoding="utf-8",
        )
        _save_loss_plot(self.train_hist, self.val_hist, self.run_dir / "train_val_loss.png")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.train_hist.append({"step": int(state.global_step), "loss": float(logs["loss"])})

    def on_step_end(self, args, state, control, model=None, **kwargs):
        step = int(state.global_step)
        if model is not None and (step == 1 or (self.eval_every > 0 and step % self.eval_every == 0)):
            self._log_val(model, step)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        self._flush_artifacts()
        try:
            import wandb
            plot_path = self.run_dir / "train_val_loss.png"
            if wandb.run is not None and plot_path.exists():
                wandb.log({"plots/train_val_loss": wandb.Image(str(plot_path))}, step=int(state.global_step))
        except Exception as e:
            print(f"[val] wandb plot log warning: {e}", flush=True)


def main():
    eval_every = int(os.environ.get("VAL_EVAL_EVERY", "100"))
    val_batches = int(os.environ.get("VAL_BATCHES", "16"))
    val_ep_idx = int(os.environ.get("VAL_EPISODE_IDX", "4"))
    run_dir = Path(os.environ["VAL_RUN_DIR"])

    # Locate and replace --dataset-path in sys.argv
    ds_arg_idx = sys.argv.index("--dataset-path") + 1
    orig_dataset = Path(sys.argv[ds_arg_idx])
    if not orig_dataset.is_absolute():
        orig_dataset = Path.cwd() / orig_dataset

    train_dir, val_dir = split_lerobot_dataset(
        orig_dataset,
        Path("/tmp/cube_to_bowl_train"),
        Path("/tmp/cube_to_bowl_val"),
        val_ep_idx=val_ep_idx,
    )
    sys.argv[ds_arg_idx] = str(train_dir)

    # Capture the pipeline + build val_dataset with the exact same processor (train stats) without double-loading model
    orig_trainer_cls = exp_mod.Gr00tTrainer
    captured = {}

    def _wrap_pipeline_cls(cls):
        def wrapped_cls(cfg, save_cfg_dir):
            inst = cls(cfg, save_cfg_dir)
            captured["pipeline"] = inst
            captured["save_cfg_dir"] = save_cfg_dir
            captured["config"] = cfg
            return inst
        return wrapped_cls

    def patched_trainer(*a, **kw):
        trainer = orig_trainer_cls(*a, **kw)
        pipeline = captured["pipeline"]
        val_cfg = copy.deepcopy(captured["config"])
        for ds_cfg in val_cfg.data.datasets:
            ds_cfg.dataset_paths = [str(val_dir)]
        val_pipeline = type(pipeline)(val_cfg, captured["save_cfg_dir"])
        # Reuse the already-loaded model & training processor/stats without double-loading weights
        val_pipeline._create_model = lambda: pipeline.return_model()
        val_pipeline.setup()
        val_ds, _ = val_pipeline.return_dataset()
        if hasattr(val_ds, "processor"):
            val_ds.processor = pipeline.return_processor()
        val_bs = min(max(1, trainer.args.per_device_train_batch_size), 8)
        trainer.add_callback(
            ValLossCallback(
                val_dataset=val_ds,
                data_collator=kw.get("data_collator"),
                eval_every=eval_every,
                val_batches=val_batches,
                batch_size=val_bs,
                run_dir=run_dir,
            )
        )
        return trainer

    exp_mod.MODEL_REGISTRY = {k: _wrap_pipeline_cls(v) for k, v in exp_mod.MODEL_REGISTRY.items()}
    exp_mod.Gr00tTrainer = patched_trainer
    runpy.run_path("gr00t/experiment/launch_finetune.py", run_name="__main__")


if __name__ == "__main__":
    main()
'''


def _find_cuda_home() -> str:
    for candidate in (Path("/usr/local/cuda"), Path("/usr")):
        if (candidate / "bin" / "nvcc").is_file():
            return str(candidate)
    return "/usr"


def _groot_env(use_wandb: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    hf_token = (
        env.get("HF_TOKEN")
        or env.get("HUGGING_FACE_HUB_TOKEN")
        or env.get("HUGGINGFACE_TOKEN")
        or env.get("HUGGINGFACE_API_KEY")
    )
    if hf_token:
        env["HF_TOKEN"] = hf_token
        env["HUGGING_FACE_HUB_TOKEN"] = hf_token

    if use_wandb:
        wandb_key = env.get("WANDB_API_KEY") or env.get("WANDB_KEY") or env.get("WANDB_TOKEN")
        if wandb_key:
            env["WANDB_API_KEY"] = wandb_key
        env.pop("WANDB_DISABLED", None)
        env["WANDB_MODE"] = "online"
    else:
        env["WANDB_DISABLED"] = "true"

    cuda_home = _find_cuda_home()
    print(f"[modal] Resolved CUDA_HOME={cuda_home}", flush=True)
    env["HF_HOME"] = "/root/.cache/huggingface"
    env["CUDA_HOME"] = cuda_home
    env["PATH"] = f"{cuda_home}/bin:{env.get('PATH', '')}"
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["NUM_GPUS"] = "1"
    Path("/root/.triton/autotune").mkdir(parents=True, exist_ok=True)
    return env


def _stream_subprocess(cmd: list[str], cwd: str, env: dict[str, str], log_path: Path | None = None) -> None:
    print(f"[modal] Running: {' '.join(cmd)}", flush=True)
    log_file = log_path.open("w", encoding="utf-8") if log_path is not None else None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            if log_file is not None:
                log_file.write(line)
                log_file.flush()
        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
    finally:
        if log_file is not None:
            log_file.close()


# ---------------------------------------------------------------------------
# Stage 0: Preflight Verification
# ---------------------------------------------------------------------------
@app.function(
    gpu=DEFAULT_GPU,
    image=isaac_groot_image,
    secrets=ALL_SECRETS,
    timeout=900,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/ov": ov_cache_vol,
        "/root/.nv/ComputeCache": nv_cache_vol,
    },
)
def preflight(base_model_path: str = "nvidia/GR00T-N1.7-3B") -> str:
    """Verify GPU, Isaac Sim 6.0.0, GR00T venv, demo_data LFS files, and HF access."""
    env = _groot_env(use_wandb=True)

    print("=== 1. GPU Check ===", flush=True)
    subprocess.run(["nvidia-smi"], check=True)

    print("\n=== 2. Isaac Sim 6.0.0 Check ===", flush=True)
    subprocess.run(["/isaac-sim/python.sh", "--version"], check=True)

    print("\n=== 3. GR00T Python / CUDA / flash-attn / wandb Check ===", flush=True)
    check_code = (
        "import os, torch, gr00t, wandb\n"
        "print('torch:', torch.__version__, 'cuda_avail:', torch.cuda.is_available())\n"
        "print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')\n"
        "print('wandb:', wandb.__version__, 'WANDB_API_KEY set:', bool(os.environ.get('WANDB_API_KEY')))\n"
        "try:\n"
        "    import flash_attn\n"
        "    print('flash_attn:', flash_attn.__version__)\n"
        "except Exception as e:\n"
        "    print('flash_attn import warning:', e)\n"
    )
    subprocess.run([GROOT_PYTHON, "-c", check_code], cwd=GROOT_DIR, env=env, check=True)

    print("\n=== 4. Demo Dataset (Git LFS) Check ===", flush=True)
    dataset_dir = Path(GROOT_DIR) / "demo_data" / "cube_to_bowl_5"
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Expected demo dataset not found at {dataset_dir}")
    sample_files = sorted(p for p in dataset_dir.rglob("*") if p.is_file())
    print(f"Found {len(sample_files)} files in {dataset_dir}", flush=True)
    large_media = [p for p in sample_files if p.suffix in {".mp4", ".parquet"} and p.stat().st_size > 1024]
    if not large_media:
        raise RuntimeError("No materialized .mp4/.parquet files > 1KB found; Git LFS pull may have failed.")
    print(f"Materialized media/parquet files (>1KB): {len(large_media)}", flush=True)

    print("\n=== 5. Hugging Face Access Check ===", flush=True)
    hf_check = (
        "import os; from huggingface_hub import HfApi; "
        f"info = HfApi(token=os.environ.get('HF_TOKEN')).model_info('{base_model_path}'); "
        "print('HF model reachable:', info.id, '| gated:', info.gated, '| sha:', info.sha[:12])"
    )
    subprocess.run([GROOT_PYTHON, "-c", hf_check], cwd=GROOT_DIR, env=env, check=True)

    hf_cache_vol.commit()
    return "preflight_ok"


# ---------------------------------------------------------------------------
# Stage 1: Fine-Tune on Tiny Dataset (with W&B + Validation Loss Callback)
# ---------------------------------------------------------------------------
@app.function(
    gpu=DEFAULT_GPU,
    image=isaac_groot_image,
    secrets=ALL_SECRETS,
    timeout=7200,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/outputs": outputs_vol,
        "/root/.cache/ov": ov_cache_vol,
        "/root/.nv/ComputeCache": nv_cache_vol,
    },
)
def mini_finetune(
    run_id: str,
    base_model_path: str = "nvidia/GR00T-N1.7-3B",
    dataset_path: str = "demo_data/cube_to_bowl_5",
    modality_config_path: str = "examples/SO100/so100_config.py",
    embodiment_tag: str = "NEW_EMBODIMENT",
    max_steps: int = 2000,
    save_steps: int = 500,
    global_batch_size: int = 16,
    gradient_accumulation_steps: int = 2,
    dataloader_num_workers: int = 4,
    use_wandb: bool = True,
    wandb_project: str = "finetune-gr00t-n1d7",
    eval_every_steps: int = 100,
    val_batches: int = 16,
    save_only_model: bool = True,
) -> dict[str, object]:
    """Run fine-tuning of Isaac-GR00T with optional W&B logging and periodic held-out validation loss."""
    env = _groot_env(use_wandb=use_wandb)
    run_dir = OUTPUTS_DIR / run_id
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"

    if eval_every_steps > 0:
        wrapper_path = Path("/tmp/run_finetune_with_val.py")
        wrapper_path.write_text(VAL_WRAPPER_SCRIPT, encoding="utf-8")
        entry_script = str(wrapper_path)
        env["VAL_EVAL_EVERY"] = str(eval_every_steps)
        env["VAL_BATCHES"] = str(val_batches)
        env["VAL_EPISODE_IDX"] = "4"
        env["VAL_RUN_DIR"] = str(run_dir)
    else:
        entry_script = "gr00t/experiment/launch_finetune.py"

    cmd = [
        GROOT_PYTHON,
        entry_script,
        "--base-model-path",
        base_model_path,
        "--dataset-path",
        dataset_path,
        "--embodiment-tag",
        embodiment_tag,
        "--modality-config-path",
        modality_config_path,
        "--num-gpus",
        "1",
        "--output-dir",
        str(ckpt_dir),
        "--experiment-name",
        run_id,
        "--wandb-project",
        wandb_project,
        "--save-total-limit",
        "2",
        "--save-steps",
        str(save_steps),
        "--max-steps",
        str(max_steps),
        "--global-batch-size",
        str(global_batch_size),
        "--gradient-accumulation-steps",
        str(gradient_accumulation_steps),
        "--dataloader-num-workers",
        str(dataloader_num_workers),
    ]
    if use_wandb:
        cmd.append("--use-wandb")
    else:
        cmd.append("--no-use-wandb")
    if save_only_model:
        cmd.append("--save-only-model")

    t0 = time.time()
    _stream_subprocess(cmd, cwd=GROOT_DIR, env=env, log_path=log_path)
    elapsed = time.time() - t0

    # experiment.py writes under output_dir / experiment_name when --experiment-name is set
    exp_dir = ckpt_dir / run_id
    search_root = exp_dir if exp_dir.exists() else ckpt_dir
    checkpoints = sorted(
        [p for p in search_root.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    latest_ckpt = str(checkpoints[-1]) if checkpoints else str(search_root)

    hf_cache_vol.commit()
    outputs_vol.commit()

    return {
        "run_id": run_id,
        "checkpoint_dir": latest_ckpt,
        "elapsed_sec": round(elapsed, 2),
        "num_checkpoints": len(checkpoints),
        "has_val_plot": (run_dir / "train_val_loss.png").exists(),
    }


# ---------------------------------------------------------------------------
# Stage 2: Open-Loop Evaluation on Fine-Tuned Checkpoint
# ---------------------------------------------------------------------------
@app.function(
    gpu=DEFAULT_GPU,
    image=isaac_groot_image,
    secrets=ALL_SECRETS,
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/outputs": outputs_vol,
    },
)
def eval_open_loop(
    run_id: str,
    checkpoint_path: str,
    dataset_path: str = "demo_data/cube_to_bowl_5",
    embodiment_tag: str = "NEW_EMBODIMENT",
    traj_ids: list[int] | None = None,
    steps: int = 200,
) -> list[str]:
    """Run open-loop trajectory evaluation on one or more trajectories."""
    env = _groot_env(use_wandb=False)
    outputs_vol.reload()

    if traj_ids is None:
        traj_ids = [0, 4]

    eval_dir = OUTPUTS_DIR / run_id / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    help_text = subprocess.run(
        [GROOT_PYTHON, "gr00t/eval/open_loop_eval.py", "--help"],
        cwd=GROOT_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    for tid in traj_ids:
        log_path = eval_dir / f"eval_traj_{tid}.log"
        cmd = [
            GROOT_PYTHON,
            "gr00t/eval/open_loop_eval.py",
            "--dataset-path",
            dataset_path,
            "--embodiment-tag",
            embodiment_tag,
            "--model-path",
            checkpoint_path,
            "--traj-ids",
            str(tid),
            "--steps",
            str(steps),
        ]
        if "--save-plot-path" in help_text:
            cmd += ["--save-plot-path", str(eval_dir / f"traj_{tid}.png")]
        elif "--output-dir" in help_text:
            cmd += ["--output-dir", str(eval_dir)]
        _stream_subprocess(cmd, cwd=GROOT_DIR, env=env, log_path=log_path)

    outputs_vol.commit()
    return [str(p.relative_to(OUTPUTS_DIR / run_id)) for p in eval_dir.rglob("*") if p.is_file()]


# ---------------------------------------------------------------------------
# Local CLI Entrypoint
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(
    base_model_path: str = "nvidia/GR00T-N1.7-3B",
    dataset_path: str = "demo_data/cube_to_bowl_5",
    modality_config_path: str = "examples/SO100/so100_config.py",
    embodiment_tag: str = "NEW_EMBODIMENT",
    max_steps: int = 2000,
    save_steps: int = 500,
    global_batch_size: int = 16,
    gradient_accumulation_steps: int = 2,
    dataloader_num_workers: int = 4,
    use_wandb: bool = True,
    wandb_project: str = "finetune-gr00t-n1d7",
    eval_every_steps: int = 100,
    val_batches: int = 16,
    skip_eval: bool = False,
    run_id: str = "",
) -> None:
    if not run_id:
        run_id = f"so100-ft-{uuid.uuid4().hex[:8]}"

    print(f"[local] Starting fine-tune run_id={run_id} (max_steps={max_steps}, use_wandb={use_wandb})", flush=True)
    result = mini_finetune.remote(
        run_id=run_id,
        base_model_path=base_model_path,
        dataset_path=dataset_path,
        modality_config_path=modality_config_path,
        embodiment_tag=embodiment_tag,
        max_steps=max_steps,
        save_steps=save_steps,
        global_batch_size=global_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        dataloader_num_workers=dataloader_num_workers,
        use_wandb=use_wandb,
        wandb_project=wandb_project,
        eval_every_steps=eval_every_steps,
        val_batches=val_batches,
    )
    print(f"[local] Fine-tune finished: {result}", flush=True)

    eval_files: list[str] = []
    if not skip_eval:
        print("[local] Running open-loop evaluation on train traj 0 and held-out val traj 4...", flush=True)
        eval_files = eval_open_loop.remote(
            run_id=run_id,
            checkpoint_path=str(result["checkpoint_dir"]),
            dataset_path=dataset_path,
            embodiment_tag=embodiment_tag,
            traj_ids=[0, 4],
            steps=200,
        )
        print(f"[local] Eval files on volume: {eval_files}", flush=True)

    # Download logs, loss curves, and eval plots locally
    local_out = Path("outputs") / run_id
    local_out.mkdir(parents=True, exist_ok=True)
    to_download = ["train.log", *eval_files]
    if result.get("has_val_plot"):
        to_download.extend(["train_val_loss.png", "train_val_metrics.json"])

    for rel_path in to_download:
        dest = local_out / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as f:
            for chunk in outputs_vol.read_file(f"{run_id}/{rel_path}"):
                f.write(chunk)
        print(f"[local] Downloaded {dest}", flush=True)

    # Copy key plots into workspace root for quick inspection
    for src_rel, dst_name in (
        ("train_val_loss.png", "train_val_loss.png"),
        ("eval/traj_0.png", "traj_0.png"),
        ("eval/traj_4.png", "traj_4.png"),
    ):
        src_p = local_out / src_rel
        if src_p.exists():
            Path(dst_name).write_bytes(src_p.read_bytes())
            print(f"[local] Copied {dst_name} to workspace root", flush=True)

    print(f"[local] Done! Local artifacts saved to {local_out.resolve()}", flush=True)
