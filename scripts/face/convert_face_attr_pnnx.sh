#!/usr/bin/env bash
# 表情 EfficientNet-B0 + 眼镜/口罩 FaceAttribNet -> models/face/
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT/models/face/intermediate/attr"
CONDA_ENV="${CONDA_ENV:-hand}"
mkdir -p "$WORK"

download() {
    local url="$1" out="$2"
    if [[ -f "$out" ]]; then
        echo "已有 $out"
        return
    fi
    echo "下载 $out"
    curl --max-time 120 -fL --retry 2 -o "$out" "$url"
}

download \
    "https://cdn.jsdelivr.net/gh/sb-ai-lab/EmotiEffLib@main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx" \
    "$WORK/enet_b0_8_best_afew.onnx"
download \
    "https://github.com/yakhyo/face-attribute/releases/download/weights/face_attrib_net.onnx" \
    "$WORK/face_attrib_net.onnx"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

convert_one() {
    local onnx="$1" shape="$2" stem="$3"
    echo "pnnx $onnx inputshape=$shape"
    (
        cd "$WORK"
        pnnx "$(basename "$onnx")" "inputshape=$shape" "fp16=1" "optlevel=2"
    )
    local base="${onnx%.onnx}"
    local name
    name="$(basename "$base")"
    cp -f "$WORK/${name}.ncnn.param" "$ROOT/models/face/${stem}.param"
    cp -f "$WORK/${name}.ncnn.bin" "$ROOT/models/face/${stem}.bin"
}

convert_one "$WORK/enet_b0_8_best_afew.onnx" "[1,3,224,224]" "emotion8-opt"
convert_one "$WORK/face_attrib_net.onnx" "[1,3,128,128]" "face_attrib-opt"

echo "部署文件:"
ls -lh "$ROOT/models/face/emotion8-opt."* "$ROOT/models/face/face_attrib-opt."*
echo "转换中间文件在 $WORK ，确认 param 后可删"
