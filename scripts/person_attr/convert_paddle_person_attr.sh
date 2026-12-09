#!/usr/bin/env bash
# PP-Human 两套行人属性：PPLCNet_x1_0（轻量）和 PPHGNet_small（高精度）-> ncnn
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT/models/person_attr/intermediate"
PNNX="${PNNX:-pnnx}"
mkdir -p "$WORK"

download() {
    local url="$1" out="$2"
    if [[ -f "$out" ]]; then
        echo "已有 $out"
        return
    fi
    echo "下载 $out"
    curl -A "Mozilla/5.0" --max-time 300 -fL --retry 3 -o "$out" "$url"
}

download \
    "https://bj.bcebos.com/v1/paddledet/models/pipeline/PPLCNet_x1_0_person_attribute_945_infer.zip" \
    "$WORK/PPLCNet_x1_0_person_attribute_945_infer.zip"
download \
    "https://bj.bcebos.com/v1/paddledet/models/pipeline/PPHGNet_small_person_attribute_954_infer.zip" \
    "$WORK/PPHGNet_small_person_attribute_954_infer.zip"

unzip -o -q "$WORK/PPLCNet_x1_0_person_attribute_945_infer.zip" -d "$WORK"
unzip -o -q "$WORK/PPHGNet_small_person_attribute_954_infer.zip" -d "$WORK"

if [[ -z "${PADDLE_PYTHON:-}" ]]; then
    if [[ -x /tmp/alg_paddle2onnx_venv/bin/python ]]; then
        PADDLE_PYTHON=/tmp/alg_paddle2onnx_venv/bin/python
    else
        PY_BOOT="${PY_BOOT:-python3}"
        "$PY_BOOT" -m venv /tmp/alg_paddle2onnx_venv
        /tmp/alg_paddle2onnx_venv/bin/python -m pip install -U pip
        /tmp/alg_paddle2onnx_venv/bin/python -m pip install 'paddlepaddle==2.6.2' 'paddle2onnx==1.3.1'
        PADDLE_PYTHON=/tmp/alg_paddle2onnx_venv/bin/python
    fi
fi

convert_one() {
    local dir="$1" stem="$2" deploy="$3"
    echo "转换 $dir"
    "$(dirname "$PADDLE_PYTHON")/paddle2onnx" \
        --model_dir "$WORK/$dir" \
        --model_filename inference.pdmodel \
        --params_filename inference.pdiparams \
        --save_file "$WORK/${stem}.onnx" \
        --opset_version 11 \
        --enable_onnx_checker True
    (
        cd "$WORK"
        # 属性阈值在 0.3~0.6，保持 fp32
        "$PNNX" "${stem}.onnx" "inputshape=[1,3,256,192]" "fp16=0" "optlevel=2"
    )
    cp -f "$WORK/${stem}.ncnn.param" "$ROOT/models/person_attr/${deploy}.param"
    cp -f "$WORK/${stem}.ncnn.bin" "$ROOT/models/person_attr/${deploy}.bin"
}

convert_one PPLCNet_x1_0_person_attribute_945_infer pplcnet_person_attribute_945 pplcnet-person-attr-945-opt
convert_one PPHGNet_small_person_attribute_954_infer pphgnet_person_attribute_954 pphgnet-person-attr-954-opt

echo "部署文件:"
ls -lh "$ROOT/models/person_attr/pplcnet-person-attr-945-opt."* \
       "$ROOT/models/person_attr/pphgnet-person-attr-954-opt."*
echo "输入输出:"
grep -E "Input|InnerProduct" "$ROOT/models/person_attr/pplcnet-person-attr-945-opt.param" \
    "$ROOT/models/person_attr/pphgnet-person-attr-954-opt.param"
