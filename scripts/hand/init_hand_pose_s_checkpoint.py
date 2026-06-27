#!/usr/bin/env python3
"""初始化 RTMPose-s hand checkpoint（backbone 预训练 + 随机 head，仅供导出链路验证）。"""
import argparse
import os
import sys

MMPOSE_ROOT = os.environ.get(
    "MMPOSE_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..", "mmpose")),
)
if MMPOSE_ROOT not in sys.path:
    sys.path.insert(0, MMPOSE_ROOT)

from mmengine.runner import CheckpointLoader  # noqa: E402
from mmpose.apis import init_model  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=os.path.join(
            os.path.dirname(__file__),
            "../../configs/hand/rtmpose-s_8xb32-210e_coco-wholebody-hand-256x256.py",
        ),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(
            os.path.dirname(__file__),
            "../../models/hand/intermediate/rtmpose-s_simcc-hand5_256x256.pth",
        ),
    )
    args = parser.parse_args()
    args.config = os.path.abspath(args.config)
    args.output = os.path.abspath(args.output)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    model = init_model(args.config, checkpoint=None, device="cpu")
    CheckpointLoader.save_checkpoint(model, args.output)
    print("saved:", args.output)


if __name__ == "__main__":
    main()
