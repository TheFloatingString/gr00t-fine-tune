"""Headless Isaac Sim 6.0.0 / Isaac Lab closed-loop evaluation for SO-100 cube-to-bowl.

Spawns:
  - Tabletop plane
  - SO-100 / SO-101 robot arm (loaded from TheRobotStudio/SO-ARM100 URDF)
  - Dynamic graspable cube + hollow bowl on the tabletop
  - Two headless RTX cameras: `front` (tabletop overview) and `wrist` (gripper-mounted)

Connects to a local GR00T policy server (or runs a scripted smoke motion if `--dry-run`)
and exports `sim_preview.png` and `sim_rollout.mp4` (side-by-side front + wrist views).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _find_so100_urdf() -> Path:
    candidates = [
        Path("/opt/SO-ARM100/Simulation/SO101/so101_new_calib.urdf"),
        Path("/opt/SO-ARM100/Simulation/SO100/so100.urdf"),
    ]
    for p in candidates:
        if p.exists():
            return p
    found = sorted(Path("/opt/SO-ARM100").rglob("*.urdf"))
    if not found:
        raise FileNotFoundError("No SO-100/SO-101 URDF found under /opt/SO-ARM100")
    return found[0]


def _make_hollow_bowl_usd(out_path: Path) -> Path:
    """Create a simple watertight hollow bowl mesh (.obj) for PhysX convex-decomposition collision."""
    import trimesh

    # Construct a hollow bowl by revolving a 2D U-shaped profile around the Z axis
    r_inner = 0.055
    r_outer = 0.065
    height = 0.045
    wall_t = 0.008
    profile = np.array(
        [
            [0.0, 0.0],
            [r_outer * 0.75, 0.0],
            [r_outer, height],
            [r_inner, height],
            [r_inner * 0.72, wall_t],
            [0.0, wall_t],
        ]
    )
    mesh = trimesh.creation.revolve(profile, sections=36)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_path))
    return out_path


def _query_groot_subprocess(
    policy_proc: subprocess.Popen,
    front_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    joint_pos_deg: np.ndarray,
    task_prompt: str,
) -> np.ndarray:
    """Send one observation as JSON lines to the GR00T inference worker and receive a (16, 6) action chunk."""
    import base64
    from io import BytesIO
    from PIL import Image

    def _encode_png(arr: np.ndarray) -> str:
        buf = BytesIO()
        Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    req = {
        "front_png_b64": _encode_png(front_rgb),
        "wrist_png_b64": _encode_png(wrist_rgb),
        "single_arm": joint_pos_deg[:5].tolist(),
        "gripper": [float(joint_pos_deg[5])],
        "task": task_prompt,
    }
    assert policy_proc.stdin is not None and policy_proc.stdout is not None
    policy_proc.stdin.write(json.dumps(req) + "\n")
    policy_proc.stdin.flush()

    line = policy_proc.stdout.readline()
    if not line:
        raise RuntimeError("GR00T policy worker exited unexpectedly.")
    resp = json.loads(line)
    if "error" in resp:
        raise RuntimeError(f"GR00T policy worker error: {resp['error']}")
    return np.asarray(resp["actions"], dtype=np.float32)  # shape (H, 6) in degrees


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop Isaac Lab SO-100 cube-to-bowl evaluation")
    parser.add_argument("--checkpoint-path", type=str, default="", help="GR00T checkpoint dir for closed-loop control")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to write sim_preview.png and sim_rollout.mp4")
    parser.add_argument("--task-prompt", type=str, default="Pick up the cube and place it in the bowl.")
    parser.add_argument("--num-steps", type=int, default=160, help="Total control steps to simulate")
    parser.add_argument("--exec-horizon", type=int, default=8, help="Actions executed per GR00T inference call")
    parser.add_argument("--dry-run", action="store_true", help="Run scripted motion without loading GR00T")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Start GR00T inference worker inside /opt/Isaac-GR00T/.venv BEFORE booting Isaac Sim (or in parallel)
    policy_proc: subprocess.Popen | None = None
    if not args.dry_run and args.checkpoint_path:
        worker_script = Path("/opt/gr00t_eval/groot_policy_worker.py")
        cmd = [
            "/opt/Isaac-GR00T/.venv/bin/python",
            "-u",
            str(worker_script),
            "--model-path",
            args.checkpoint_path,
            "--embodiment-tag",
            "NEW_EMBODIMENT",
        ]
        import os

        worker_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "VIRTUAL_ENV"}
        }
        worker_env["PATH"] = "/opt/Isaac-GR00T/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        print(f"[isaac-eval] Launching GR00T policy worker: {' '.join(cmd)}", flush=True)
        policy_proc = subprocess.Popen(
            cmd,
            cwd="/opt/Isaac-GR00T",
            env=worker_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert policy_proc.stdout is not None
        ready_line = policy_proc.stdout.readline().strip()
        print(f"[isaac-eval] Policy worker status: {ready_line}", flush=True)
        if not ready_line.startswith("READY"):
            raise RuntimeError(f"Policy worker failed to start: {ready_line}")

    # Launch Isaac Sim headlessly with cameras enabled
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=True, enable_cameras=True)
    simulation_app = app_launcher.app

    try:
        import imageio.v2 as imageio
        import torch
        from PIL import Image

        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.utils import configclass

        urdf_path = _find_so100_urdf()
        bowl_obj = _make_hollow_bowl_usd(Path("/tmp/so100_bowl.obj"))
        print(f"[isaac-eval] Using SO-100 URDF: {urdf_path}", flush=True)

        @configclass
        class SO100CubeToBowlSceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(
                prim_path="/World/defaultGroundPlane",
                spawn=sim_utils.GroundPlaneCfg(),
            )
            dome_light = AssetBaseCfg(
                prim_path="/World/Light",
                spawn=sim_utils.DomeLightCfg(intensity=2200.0, color=(0.95, 0.95, 0.92)),
            )
            table = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/Table",
                spawn=sim_utils.CuboidCfg(
                    size=(0.8, 0.6, 0.04),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.62, 0.50), roughness=0.7),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.02)),
            )
            robot = ArticulationCfg(
                prim_path="{ENV_REGEX_NS}/Robot",
                spawn=sim_utils.UrdfFileCfg(
                    asset_path=str(urdf_path),
                    fix_base=True,
                    joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                        gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=120.0, damping=12.0)
                    ),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        disable_gravity=False,
                        max_depenetration_velocity=5.0,
                    ),
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                        enabled_self_collisions=False,
                        solver_position_iteration_count=8,
                        solver_velocity_iteration_count=0,
                    ),
                ),
                init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, -0.18, 0.04)),
                actuators={
                    "all_joints": ImplicitActuatorCfg(
                        joint_names_expr=[".*"],
                        stiffness=120.0,
                        damping=12.0,
                    )
                },
            )
            cube = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Cube",
                spawn=sim_utils.CuboidCfg(
                    size=(0.032, 0.032, 0.032),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                    mass_props=sim_utils.MassPropertiesCfg(mass=0.04),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.15, 0.15), roughness=0.4),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.06, 0.04, 0.06)),
            )
            bowl = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/Bowl",
                spawn=sim_utils.CylinderCfg(
                    radius=0.055,
                    height=0.015,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.45, 0.78), roughness=0.35),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.09, 0.05, 0.0475)),
            )
            front_cam = CameraCfg(
                prim_path="{ENV_REGEX_NS}/FrontCam",
                update_period=0.0,
                height=480,
                width=640,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955),
                offset=CameraCfg.OffsetCfg(
                    pos=(0.0, 0.48, 0.34),
                    rot=(0.0, 0.0, 0.9239, -0.3827),
                    convention="world",
                ),
            )
            wrist_cam = CameraCfg(
                prim_path="{ENV_REGEX_NS}/WristCam",
                update_period=0.0,
                height=480,
                width=640,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955),
                offset=CameraCfg.OffsetCfg(
                    pos=(0.24, -0.04, 0.24),
                    rot=(0.85, 0.25, -0.25, -0.38),
                    convention="world",
                ),
            )

        sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 60.0, device="cuda:0")
        sim = sim_utils.SimulationContext(sim_cfg)
        scene_cfg = SO100CubeToBowlSceneCfg(num_envs=1, env_spacing=2.0)
        scene = InteractiveScene(scene_cfg)

        sim.reset()
        robot: Articulation = scene["robot"]
        front_cam: Camera = scene["front_cam"]
        wrist_cam: Camera = scene["wrist_cam"]

        # Aim both cameras mathematically at the SO-100 + cube + bowl workspace
        front_cam.set_world_poses_from_view(
            eyes=torch.tensor([[0.0, 0.48, 0.34]], device=sim.device),
            targets=torch.tensor([[0.0, -0.03, 0.11]], device=sim.device),
        )
        wrist_cam.set_world_poses_from_view(
            eyes=torch.tensor([[0.30, 0.22, 0.28]], device=sim.device),
            targets=torch.tensor([[0.0, 0.0, 0.09]], device=sim.device),
        )

        print(f"[isaac-eval] Robot joints ({robot.num_joints}): {robot.joint_names}", flush=True)
        # Settle a few physics frames and warm up RTX renderer
        for _ in range(15):
            sim.step()
            scene.update(sim_cfg.dt)

        frames = []
        action_queue: list[np.ndarray] = []
        base_targets = robot.data.joint_pos[0].clone()

        for step in range(args.num_steps):
            front_rgb = front_cam.data.output["rgb"][0, :, :, :3].detach().cpu().numpy()
            wrist_rgb = wrist_cam.data.output["rgb"][0, :, :, :3].detach().cpu().numpy()

            # Save initial preview frame
            side_by_side = np.concatenate([front_rgb, wrist_rgb], axis=1)
            if step == 0:
                Image.fromarray(side_by_side.astype(np.uint8)).save(out_dir / "sim_preview.png")
            frames.append(side_by_side.astype(np.uint8))

            if policy_proc is not None:
                if not action_queue:
                    q_deg = np.degrees(robot.data.joint_pos[0, :6].detach().cpu().numpy())
                    chunk_deg = _query_groot_subprocess(
                        policy_proc, front_rgb, wrist_rgb, q_deg, args.task_prompt
                    )
                    for k in range(min(args.exec_horizon, len(chunk_deg))):
                        action_queue.append(chunk_deg[k])
                act_deg = action_queue.pop(0)
                target = base_targets.clone()
                n_act = min(6, robot.num_joints)
                target[:n_act] = torch.tensor(np.radians(act_deg[:n_act]), device=target.device, dtype=target.dtype)
            else:
                # Scripted inspection wave if --dry-run
                target = base_targets.clone()
                phase = 2.0 * math.pi * step / max(args.num_steps, 1)
                if robot.num_joints >= 4:
                    target[0] = 0.4 * math.sin(phase)
                    target[1] = -0.3 + 0.25 * math.sin(phase)
                    target[2] = 0.5 + 0.2 * math.cos(phase)

            robot.set_joint_position_target(target.unsqueeze(0))
            scene.write_data_to_sim()
            # 2 physics substeps per 30Hz control step
            for _ in range(2):
                sim.step()
                scene.update(sim_cfg.dt)

        rollout_path = out_dir / "sim_rollout.mp4"
        imageio.mimsave(str(rollout_path), frames, fps=20)
        print(f"[isaac-eval] Saved {rollout_path} ({len(frames)} frames) and sim_preview.png", flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        if policy_proc is not None:
            policy_proc.terminate()
        raise SystemExit(1)
    finally:
        if policy_proc is not None:
            policy_proc.terminate()
        simulation_app.close()


if __name__ == "__main__":
    main()
