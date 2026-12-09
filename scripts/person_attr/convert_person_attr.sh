#!/usr/bin/env bash
# OpenVINO IR person-attributes-recognition-crossroad-0230 -> ncnn
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT/models/person_attr/intermediate"
CONDA_ENV="${CONDA_ENV:-hand}"
mkdir -p "$WORK"

XML="$WORK/person-attributes-recognition-crossroad-0230.xml"
BIN="$WORK/person-attributes-recognition-crossroad-0230.bin"
ONNX="$WORK/person-attributes-recognition-crossroad-0230.onnx"

download() {
    local url="$1" out="$2"
    if [[ -f "$out" ]]; then
        echo "已有 $out"
        return
    fi
    echo "下载 $out"
    curl --max-time 180 -fL --retry 3 -o "$out" "$url"
}

download \
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/person-attributes-recognition-crossroad-0230/FP32/person-attributes-recognition-crossroad-0230.xml" \
    "$XML"
download \
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/person-attributes-recognition-crossroad-0230/FP32/person-attributes-recognition-crossroad-0230.bin" \
    "$BIN"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

python3 "$ROOT/scripts/person_attr/ir_to_onnx.py" --xml "$XML" --bin "$BIN" --onnx "$ONNX"

(
    cd "$WORK"
    # fp32：属性阈值 0.5，fp16 会在边界附近偏 0.006
    pnnx person-attributes-recognition-crossroad-0230.onnx "inputshape=[1,3,160,80]" "fp16=0" "optlevel=2"
)

PARAM="$WORK/person_attributes_recognition_crossroad_0230.ncnn.param"
BIN="$WORK/person_attributes_recognition_crossroad_0230.ncnn.bin"
python3 "$ROOT/scripts/person_attr/fix_person_attr_param.py" "$PARAM"

cp -f "$PARAM" "$ROOT/models/person_attr/person-attr-crossroad-0230-opt.param"
cp -f "$BIN" "$ROOT/models/person_attr/person-attr-crossroad-0230-opt.bin"

echo "部署文件:"
ls -lh "$ROOT/models/person_attr/person-attr-crossroad-0230-opt."*
echo "输入输出:"
grep -E "Input|Split|Permute" "$ROOT/models/person_attr/person-attr-crossroad-0230-opt.param" | head -20
