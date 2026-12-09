#!/usr/bin/env bash
# OpenVINO age-gender-recognition-retail-0013 -> ncnn
# ailia 的 ONNX 输入是 NHWC，这里先去掉开头的 Transpose，改成 NCHW BGR。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT/models/face/intermediate/age_gender_retail"
PY="${PY:-python3}"
PNNX="${PNNX:-pnnx}"
mkdir -p "$WORK"

SRC="$WORK/age-gender-recognition-retail-0013.onnx"
NCHW="$WORK/age-gender-retail-0013-nchw.onnx"
if [[ ! -f "$SRC" ]]; then
    echo "下载 age-gender-recognition-retail-0013"
    curl -fL --retry 3 --connect-timeout 20 -o "$SRC" \
        "https://storage.googleapis.com/ailia-models/age-gender-recognition-retail/age-gender-recognition-retail-0013.onnx"
fi

"$PY" - <<PY
import onnx
src = "${SRC}"
dst = "${NCHW}"
m = onnx.load(src)
g = m.graph
trans = g.node[0]
assert trans.op_type == "Transpose", trans.op_type
produced = trans.output[0]
for node in g.node:
    for i, name in enumerate(node.input):
        if name == produced:
            node.input[i] = g.input[0].name
del g.node[0]
dims = g.input[0].type.tensor_type.shape.dim
for d, v in zip(dims, (1, 3, 62, 62)):
    d.dim_value = v
    d.dim_param = ""
g.output[0].name = "gender"
g.output[1].name = "age"
for node in g.node:
    for i, name in enumerate(node.output):
        if name == "tf.identity":
            node.output[i] = "gender"
        elif name == "tf.identity_1":
            node.output[i] = "age"
onnx.save(m, dst)
print("nchw", dst)
PY

(
    cd "$WORK"
    "$PNNX" "$(basename "$NCHW")" "inputshape=[1,3,62,62]" "fp16=0" "optlevel=2"
)

cp -f "$WORK/age_gender_retail_0013_nchw.ncnn.param" "$ROOT/models/face/age-gender-retail-0013-opt.param"
cp -f "$WORK/age_gender_retail_0013_nchw.ncnn.bin" "$ROOT/models/face/age-gender-retail-0013-opt.bin"
ls -lh "$ROOT/models/face/age-gender-retail-0013-opt."*
