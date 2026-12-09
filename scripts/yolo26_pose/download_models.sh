#!/usr/bin/env bash
# 官方途径获取 YOLO26-Pose ncnn 模型
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec bash "$ROOT/scripts/yolo26_pose/convert_official.sh" "$@"
