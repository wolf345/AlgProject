#!/usr/bin/env bash
# rtmo-t-end2end.onnx -> MNN 手动执行版（与终端逐条敲命令等价）
#
# 用法:
#   bash scripts/rtmo/convert_rtmo_mnn_manual.sh
#
# 或复制下面命令到终端自行执行。

set -e

# 1. 进入 pnnx 环境
conda activate hand

# 2. 进入模型目录
cd /home/qz/project/7_mmpose/AlgProject/models/rtmo

# 3. onnxsim 简化 end2end
python - intermediate/rtmo-t-end2end.onnx intermediate/rtmo-t-end2end.sim.onnx <<'PY'
import onnx, onnxsim, sys
src, dst = sys.argv[1], sys.argv[2]
m, ok = onnxsim.simplify(onnx.load(src))
if not ok:
    raise SystemExit('onnxsim failed')
onnx.save(m, dst)
print('  ->', dst)
PY

# 4. pnnx 转 end2end（生成 sim_pnnx.py + sim.pnnx.bin）
cd intermediate
pnnx rtmo-t-end2end.sim.onnx inputshape=[1,3,416,416] fp16=0 optlevel=2
cd ..

# 5. 导出 backbone（含 deploy/rtmo-t-backbone.onnx）
python export_rtmo_backbone_ncnn.py \
    --sim-pnnx-py intermediate/rtmo_t_end2end.sim_pnnx.py \
    --pnnx-bin intermediate/rtmo_t_end2end.sim.pnnx.bin

# 6. 导出 DCC 后处理权重
python export_rtmo_dcc_weights.py \
    --pnnx-bin intermediate/rtmo_t_end2end.sim.pnnx.bin

# 7. ncnnoptimize（可选，fp32）
ncnnoptimize deploy/rtmo-t-backbone.ncnn.param deploy/rtmo-t-backbone.ncnn.bin \
             deploy/rtmo-t-backbone-opt.param deploy/rtmo-t-backbone-opt.bin 0

# 8. 修复 ONNX Resize，供 MNNConvert 使用
python fix_rtmo_onnx_for_mnn.py \
    --src deploy/rtmo-t-backbone.onnx \
    --dst intermediate/rtmo-t-backbone-mnn.onnx

# 9. ONNX -> MNN
/home/qz/project/7_mmpose/AlgProject/3rdparty/mnn_x86/build/MNNConvert -f ONNX \
    --modelFile intermediate/rtmo-t-backbone-mnn.onnx \
    --MNNModel deploy/rtmo-t-backbone.mnn \
    --bizCode biz --optimizeLevel 2

# 10. 查看产物
ls -lh deploy/rtmo-t-backbone.mnn deploy/rtmo_dcc_weights.bin

# 11. 可选：编译并测试
# cd /home/qz/project/7_mmpose/AlgProject
# bash scripts/build/build_person.sh
# bash scripts/rtmo/test_rtmo_mnn.sh demo.jpg out.jpg
