#!/usr/bin/env bash
# FairFace ResNet34（18 维：7 人种 + 性别 + 9 个年龄段）-> ncnn
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT/models/face/intermediate/fairface"
PY="${PY:-python3}"
PNNX="${PNNX:-pnnx}"
mkdir -p "$WORK"

PT="$WORK/pytorch_model.pt"
if [[ ! -f "$PT" ]]; then
    echo "下载 FairFace ResNet34"
    curl -fL --retry 3 --max-time 300 -o "$PT" \
        "https://www.modelscope.cn/api/v1/models/iic/cv_resnet34_face-attribute-recognition_fairface/repo?Revision=master&FilePath=pytorch_model.pt"
fi

"$PY" - <<PY
import torch
import torch.nn as nn
from torchvision.models import resnet34
obj = torch.load("${PT}", map_location="cpu")
model = resnet34(weights=None)
model.fc = nn.Linear(512, 18)
model.load_state_dict(obj)
model.eval()
dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy, "${WORK}/fairface_resnet34.onnx",
                  input_names=["input"], output_names=["output"], opset_version=12, dynamo=False)
print("onnx ok")
PY

(
    cd "$WORK"
    "$PNNX" fairface_resnet34.onnx "inputshape=[1,3,224,224]" "fp16=0" "optlevel=2"
)

cp -f "$WORK/fairface_resnet34.ncnn.param" "$ROOT/models/face/fairface-resnet34-opt.param"
cp -f "$WORK/fairface_resnet34.ncnn.bin" "$ROOT/models/face/fairface-resnet34-opt.bin"
ls -lh "$ROOT/models/face/fairface-resnet34-opt."*
