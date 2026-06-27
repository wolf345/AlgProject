#!/usr/bin/env bash
# 已弃用：ncnn 模型下载。请改用官方 .task 模型：
#   scripts/mediapipe/download_official_model.sh
echo "此脚本已弃用（ncnn 移植版）。请运行:"
echo "  bash scripts/mediapipe/download_official_model.sh"
exec bash "$(dirname "$0")/download_official_model.sh"
