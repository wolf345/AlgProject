# rtmo — RTMO 单阶段姿态（ncnn / MNN）

当前 RTMO 模型转换与 PC demo 测试入口在本目录。
模型目录：`models/rtmo/`（`deploy/`、`intermediate/`）。

| 脚本                             | 说明                                     |
| -------------------------------- | ---------------------------------------- |
| `convert_rtmo_mnn.sh`          | **一键** end2end ONNX → MNN       |
| `convert_rtmo_end2end_pnnx.sh` | end2end ONNX → backbone ncnn + DCC 权重 |
| `convert_rtmo_backbone_mnn.sh` | backbone ONNX → MNN                     |
| `convert_rtmo_mnn_manual.sh`   | 手动逐步执行（与上面等价，可复制命令）   |
| `test_rtmo.sh`                 | PC ncnn demo 测试                        |
| `test_rtmo_mnn.sh`             | PC MNN demo 单图测试                     |

**完整 MNN 转换文档**：`docs/rtmo/README_mnn_convert.md`  
**设计思路（为何拆分、Python/ncnn/MNN 分工）**：`docs/rtmo/README_design.md`  
**历史/实验文件**：`models/rtmo/archive/`（可删，不影响本目录脚本）

```bash
# 准备: models/rtmo/intermediate/rtmo-t-end2end.onnx
# 首次需: bash scripts/build/build_mnn_x86.sh

scripts/rtmo/convert_rtmo_mnn.sh
scripts/rtmo/test_rtmo_mnn.sh demo.jpg out.jpg
```
