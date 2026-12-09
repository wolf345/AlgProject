# MobileSAM 脚本

| 脚本 | 说明 |
|------|------|
| `download_models.sh` | 下载 pt + 导出 ONNX + 转 MNN |
| `convert_mnn.sh` | 仅 ONNX → MNN（已有 ONNX 时） |
| `test_mobile_sam.sh` | PC demo 测试 |

环境变量 `PX`/`PY` 指定点击坐标。

在线推理为纯 C++ MNN，无需 `conda activate`。
