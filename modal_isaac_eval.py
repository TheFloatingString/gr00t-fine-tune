"""Closed-loop Isaac Sim 6.0.0 / Isaac Lab evaluation for fine-tuned GR00T SO-100 checkpoints.

Reuses the proven Isaac Sim 6.0.0 + IsaacLab Modal image setup from nurec-demo
and shares the `gr00t-finetune-outputs` and `gr00t-hf-cache` Modal Volumes with `modal_app.py`.

Usage:
  # 1. Dry-run smoke test (SO-100 scene + cube + bowl + front/wrist cameras, scripted motion):
  .venv\\Scripts\\python.exe -u -m modal run modal_isaac_eval.py --dry-run

  # 2. Closed-loop GR00T rollout using a checkpoint from modal_app.py:
  .venv\\Scripts\\python.exe -u -m modal run modal_isaac_eval.py --run-id so100-ft-cdfb32d2
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

app = modal.App("gr00t-isaaclab-eval")

hf_cache_vol = modal.Volume.from_name("gr00t-hf-cache", create_if_missing=True)
outputs_vol = modal.Volume.from_name("gr00t-finetune-outputs", create_if_missing=True)
ov_cache_vol = modal.Volume.from_name("isaac-ov-cache", create_if_missing=True)
nv_cache_vol = modal.Volume.from_name("isaac-nv-cache", create_if_missing=True)

# Prefer L40S (native RTX + 48GB VRAM) with A100-80GB / H100 fallback
DEFAULT_GPU = ["L40S", "A100-80GB", "H100"]

ALL_SECRETS = [
    modal.Secret.from_name("huggingface-secret"),
    modal.Secret.from_name("huggingface"),
]

GROOT_DIR = "/opt/Isaac-GR00T"
OUTPUTS_DIR = Path("/outputs")
LOCAL_DIR = Path(__file__).parent

# ---------------------------------------------------------------------------
# Container Image: Isaac Sim 6.0.0 + IsaacLab + SO-ARM100 URDF + GR00T venv
# ---------------------------------------------------------------------------
isaac_sim_eval_image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/isaac-sim:6.0.0",
        add_python="3.12",
    )
    .apt_install(
        "git",
        "git-lfs",
        "curl",
        "vulkan-tools",
        "libvulkan1",
        "ffmpeg",
        "xvfb",
        "libgl1",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "build-essential",
        "ninja-build",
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
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            "UV_LINK_MODE": "copy",
        }
    )
    .run_commands(
        "mkdir -p /root/.cache/huggingface /root/.cache/ov /root/.nv/ComputeCache /outputs /opt/gr00t_eval",
        # 1. Install IsaacLab into /isaac-sim/python.sh (proven recipe from nurec-demo)
        "git clone --depth 1 https://github.com/isaac-sim/IsaacLab.git /opt/IsaacLab",
        "/isaac-sim/python.sh -m pip install --no-deps -e /opt/IsaacLab/source/isaaclab -e /opt/IsaacLab/source/isaaclab_assets",
        "/isaac-sim/python.sh -m pip install torch --index-url https://download.pytorch.org/whl/cu128",
        '/isaac-sim/python.sh -m pip install "numpy>=2.0,<2.4" flatdict gymnasium prettytable hidapi toml plyfile "imageio[ffmpeg]" pillow',
        "/isaac-sim/python.sh -m pip install --no-deps tensordict",
    )
    .run_commands(
        "/isaac-sim/python.sh -m pip install lazy_loader einops trimesh scipy pyyaml h5py warp-lang onnx rich tqdm hydra-core omegaconf",
        'for d in /opt/IsaacLab/source/*; do if [ -f "$d/pyproject.toml" ] || [ -f "$d/setup.py" ]; then /isaac-sim/python.sh -m pip install --no-deps -e "$d"; fi; done',
        '/isaac-sim/python.sh -m pip install --force-reinstall --no-deps "numpy==2.3.1"',
        '/isaac-sim/python.sh -c "from isaaclab.app import AppLauncher; print(\'IsaacLab AppLauncher OK\')"',
    )
    .run_commands(
        # 2. Clone official SO-100 / SO-101 URDF assets
        "git clone --depth 1 https://github.com/TheRobotStudio/SO-ARM100.git /opt/SO-ARM100",
        # 3. Clone & sync Isaac-GR00T into its own isolated uv venv for the policy worker
        "git lfs install",
        f"git clone --depth 1 https://github.com/NVIDIA/Isaac-GR00T.git {GROOT_DIR}",
        f"cd {GROOT_DIR} && UV_PROJECT_ENVIRONMENT={GROOT_DIR}/.venv uv sync --python 3.12",
        f'{GROOT_DIR}/.venv/bin/python -c "import torch, gr00t; print(\'GR00T worker venv OK\')"',
    )
    .run_commands(
        # Install ovstorage + exact pinned newton dep from IsaacLab's pyproject.toml (proven in nurec-demo)
        (
            '/isaac-sim/python.sh -c "'
            "import subprocess, sys, tomllib; "
            "d = tomllib.load(open('/opt/IsaacLab/pyproject.toml', 'rb')).get('project', {}).get('dependencies', []); "
            "newton_deps = [x for x in d if x.lower().startswith(('newton', 'mujoco'))]; "
            "print('Installing pinned deps:', newton_deps); "
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--extra-index-url', 'https://pypi.nvidia.com', 'ovstorage', *(newton_deps or ['newton'])]); "
            "import ovstorage; from newton.actuators import CommandInterfaceDelay; print('ovstorage + newton OK')"
            '"'
        ),
        '/isaac-sim/python.sh -m pip install --force-reinstall --no-deps "numpy==2.3.1"',
    )
    .run_commands(
        # Install all remaining declared deps from IsaacLab's pyproject.toml files (e.g. warp-nn)
        (
            '/isaac-sim/python.sh -c "'
            "import glob, subprocess, sys, tomllib; "
            "skip = ('torch', 'isaacsim', 'isaaclab', 'newton', 'numpy', 'mujoco'); "
            "files = ['/opt/IsaacLab/pyproject.toml', *glob.glob('/opt/IsaacLab/source/*/pyproject.toml')]; "
            "deps = sorted({x for p in files for x in tomllib.load(open(p, 'rb')).get('project', {}).get('dependencies', []) if not x.lower().startswith(skip)}); "
            "print('Installing remaining IsaacLab deps:', deps); "
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--extra-index-url', 'https://pypi.nvidia.com', *deps]); "
            "from warp_nn.runtime import OnnxRuntime; print('warp_nn OK')"
            '"'
        ),
        '/isaac-sim/python.sh -m pip install --force-reinstall --no-deps "numpy==2.3.1"',
    )
    .entrypoint([])
    .add_local_file(str(LOCAL_DIR / "isaac_so100_eval.py"), "/opt/gr00t_eval/isaac_so100_eval.py")
    .add_local_file(str(LOCAL_DIR / "groot_policy_worker.py"), "/opt/gr00t_eval/groot_policy_worker.py")
)


def _eval_env() -> dict[str, str]:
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
    env["HF_HOME"] = "/root/.cache/huggingface"
    env["ACCEPT_EULA"] = "Y"
    env["OMNI_KIT_ACCEPT_EULA"] = "yes"
    env["OMNI_KIT_ALLOW_ROOT"] = "1"
    env["CARB_RENDERER_USE_VULKAN"] = "1"
    return env


def _resolve_latest_checkpoint(run_id: str) -> str:
    ckpt_root = OUTPUTS_DIR / run_id / "checkpoints"
    exp_dir = ckpt_root / run_id
    search_root = exp_dir if exp_dir.exists() else ckpt_root
    ckpts = sorted(
        [p for p in search_root.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint-* directories found under {search_root}")
    return str(ckpts[-1])


@app.function(
    gpu=DEFAULT_GPU,
    image=isaac_sim_eval_image,
    secrets=ALL_SECRETS,
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/outputs": outputs_vol,
        "/root/.cache/ov": ov_cache_vol,
        "/root/.nv/ComputeCache": nv_cache_vol,
    },
)
def run_isaac_eval(
    run_id: str,
    checkpoint_path: str = "",
    task_prompt: str = "Pick up the cube and place it in the bowl.",
    num_steps: int = 160,
    exec_horizon: int = 8,
    dry_run: bool = False,
) -> list[str]:
    outputs_vol.reload()
    env = _eval_env()

    if not dry_run and not checkpoint_path:
        checkpoint_path = _resolve_latest_checkpoint(run_id)
    print(f"[modal-isaac] run_id={run_id} dry_run={dry_run} checkpoint={checkpoint_path}", flush=True)

    out_dir = OUTPUTS_DIR / run_id / "isaac_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "/isaac-sim/python.sh",
        "/opt/gr00t_eval/isaac_so100_eval.py",
        "--output-dir",
        str(out_dir),
        "--task-prompt",
        task_prompt,
        "--num-steps",
        str(num_steps),
        "--exec-horizon",
        str(exec_horizon),
    ]
    if dry_run:
        cmd.append("--dry-run")
    else:
        cmd += ["--checkpoint-path", checkpoint_path]

    print(f"[modal-isaac] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)

    ov_cache_vol.commit()
    nv_cache_vol.commit()
    outputs_vol.commit()

    return [str(p.relative_to(OUTPUTS_DIR / run_id)) for p in out_dir.rglob("*") if p.is_file()]


@app.local_entrypoint()
def main(
    run_id: str = "isaac-dryrun",
    checkpoint_path: str = "",
    task_prompt: str = "Pick up the cube and place it in the bowl.",
    num_steps: int = 160,
    exec_horizon: int = 8,
    dry_run: bool = False,
) -> None:
    files = run_isaac_eval.remote(
        run_id=run_id,
        checkpoint_path=checkpoint_path,
        task_prompt=task_prompt,
        num_steps=num_steps,
        exec_horizon=exec_horizon,
        dry_run=dry_run,
    )
    print(f"[local] Isaac Lab eval artifacts on volume: {files}", flush=True)

    local_out = Path("outputs") / run_id
    local_out.mkdir(parents=True, exist_ok=True)
    for rel_path in files:
        dest = local_out / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as f:
            for chunk in outputs_vol.read_file(f"{run_id}/{rel_path}"):
                f.write(chunk)
        print(f"[local] Downloaded {dest}", flush=True)

    for src_rel, dst_name in (
        ("isaac_eval/sim_preview.png", "sim_preview.png"),
        ("isaac_eval/sim_rollout.mp4", "sim_rollout.mp4"),
    ):
        src_p = local_out / src_rel
        if src_p.exists():
            Path(dst_name).write_bytes(src_p.read_bytes())
            print(f"[local] Copied {dst_name} to workspace root", flush=True)
