#!/usr/bin/env bash
# FastFace 三套性别年龄 ONNX -> ncnn
# large-128 / small-112 是 MobileNetV3，teacher-v2s-128 是 EfficientNetV2-S
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT/models/face/intermediate/fastface"
PY="${PY:-python3}"
PNNX="${PNNX:-pnnx}"
MIRROR="${FASTFACE_MIRROR:-https://hf-mirror.com/iFurySt/fastface/resolve/main}"
mkdir -p "$WORK"

download() {
    local name="$1"
    local dest="$WORK/${name}.onnx"
    if [[ -f "$dest" ]]; then
        return
    fi
    echo "下载 $name"
    curl -fL --retry 3 --connect-timeout 20 -o "$dest" \
        "$MIRROR/models/${name}/model_fp32.onnx"
}

convert() {
    local name="$1"
    local shape="$2"
    local src="$WORK/${name}.onnx"
    download "$name"
    echo "pnnx $name"
    (
        cd "$WORK"
        "$PNNX" "$(basename "$src")" "inputshape=${shape}" "fp16=0" "optlevel=2"
    )
    local stem="${name//-/_}"
    cp -f "$WORK/${stem}.ncnn.param" "$ROOT/models/face/${name}-opt.param"
    cp -f "$WORK/${stem}.ncnn.bin" "$ROOT/models/face/${name}-opt.bin"
    ls -lh "$ROOT/models/face/${name}-opt."*
}

convert "fastface-small-112" "[1,3,112,112]"
convert "fastface-large-128" "[1,3,128,128]"
convert "fastface-teacher-v2s-128" "[1,3,128,128]"
