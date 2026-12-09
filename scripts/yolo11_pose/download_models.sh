#!/usr/bin/env bash
# 官方途径获取 YOLO11-Pose ncnn 模型（完整转换，保留全部中间产物）
#
# 等价于 convert_official.sh，完整流程见:
#   models/yolo11_pose/README.md
#   scripts/yolo11_pose/README.md
#
# 依赖: conda 环境 hand（或 CONDA_ENV 指定），已安装 ultralytics pnnx ncnn
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec bash "$ROOT/scripts/yolo11_pose/convert_official.sh" "$@"
