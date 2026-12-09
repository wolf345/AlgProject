#!/usr/bin/env bash
# [可选] 下载第三方预转换 ncnn 模型（nihui/ncnn-android-yolo11）
# 仅作对照/应急；正式流程请用 download_models.sh -> convert_official.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEPLOY_DIR="$ROOT/models/yolo11_pose/deploy_thirdparty"
BASE_URL="https://raw.githubusercontent.com/nihui/ncnn-android-yolo11/master/app/src/main/assets"

mkdir -p "$DEPLOY_DIR"

download_one() {
    local src_name="$1"
    local dst_name="$2"
    local dst="$DEPLOY_DIR/$dst_name"
    if [[ -f "$dst" && -s "$dst" ]]; then
        echo "已存在: $dst"
        return 0
    fi
    echo "下载 $src_name -> $dst_name"
    if ! curl -fL --retry 3 --connect-timeout 30 --max-time 600 \
        "$BASE_URL/$src_name" -o "$dst"; then
        echo "直连失败，尝试 ghproxy ..."
        curl -fL --retry 3 --connect-timeout 30 --max-time 600 \
            "https://ghproxy.net/$BASE_URL/$src_name" -o "$dst"
    fi
}

download_one "yolo11n_pose.ncnn.param" "yolo11n-pose.ncnn.param"
download_one "yolo11n_pose.ncnn.bin" "yolo11n-pose.ncnn.bin"

echo "完成（第三方预转换，非官方流程）: $DEPLOY_DIR"
ls -lh "$DEPLOY_DIR"/yolo11n-pose.ncnn.*
