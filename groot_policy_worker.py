"""Lightweight stdin/stdout JSON-lines GR00T policy worker for closed-loop Isaac Lab eval.

Runs inside `/opt/Isaac-GR00T/.venv/bin/python` so Isaac Sim's `/isaac-sim/python.sh`
and GR00T's pinned PyTorch/Transformers/Flash-Attn environment stay cleanly isolated.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from io import BytesIO

import numpy as np
from PIL import Image


def _decode_png(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    return np.asarray(Image.open(BytesIO(raw)).convert("RGB"), dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--embodiment-tag", default="NEW_EMBODIMENT")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    # Keep stdout clean for JSON-lines protocol; route library chatter to stderr
    proto_out = sys.stdout
    sys.stdout = sys.stderr

    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    tag = EmbodimentTag(args.embodiment_tag.lower()) if hasattr(EmbodimentTag, "__call__") else EmbodimentTag[args.embodiment_tag]
    policy = Gr00tPolicy(
        embodiment_tag=tag,
        model_path=args.model_path,
        device=args.device,
    )
    proto_out.write("READY\n")
    proto_out.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            front = _decode_png(req["front_png_b64"])
            wrist = _decode_png(req["wrist_png_b64"])
            single_arm = np.asarray(req["single_arm"], dtype=np.float32)
            gripper = np.asarray(req["gripper"], dtype=np.float32)
            task = req.get("task", "Pick up the cube and place it in the bowl.")

            # GR00T N1.7 policy expects (B=1, T=1, ...) or (T=1, ...) numpy arrays
            obs = {
                "video": {
                    "front": front[None, None, ...],
                    "wrist": wrist[None, None, ...],
                },
                "state": {
                    "single_arm": single_arm[None, None, ...],
                    "gripper": gripper[None, None, ...],
                },
                "language": {
                    "annotation.human.task_description": [[task]],
                },
            }
            action_dict, _ = policy.get_action(obs)
            arm_act = np.asarray(action_dict["single_arm"], dtype=np.float32)
            grip_act = np.asarray(action_dict["gripper"], dtype=np.float32)
            # Squeeze batch dim if present -> (H, 5) and (H, 1)
            if arm_act.ndim == 3:
                arm_act = arm_act[0]
            if grip_act.ndim == 3:
                grip_act = grip_act[0]
            if grip_act.ndim == 1:
                grip_act = grip_act[:, None]
            actions = np.concatenate([arm_act, grip_act], axis=-1)
            proto_out.write(json.dumps({"actions": actions.tolist()}) + "\n")
            proto_out.flush()
        except Exception as e:
            proto_out.write(json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n")
            proto_out.flush()


if __name__ == "__main__":
    main()
