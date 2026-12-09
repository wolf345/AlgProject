# reid — 人体 ReID（NanoDet + yolo26 reid）

当前 ReID 模型转换与 PC demo 测试入口在本目录。  
模型目录：`models/reid/`（`yolo26m-reid` / `yolo26n-reid` ncnn）。

| 脚本 | 说明 |
|------|------|
| `convert_yolo26m_reid_pnnx.sh` | yolo26m-reid ONNX → ncnn |
| `verify_yolo26m_reid_onnx_ncnn.py` | ONNX / ncnn 输出一致性验证 |
| `fix_yolo26m_reid_param.py` | param 修复工具 |
| `test_reid.sh` | PC demo（双图 / 文件夹 jitter 对比） |

**完整文档**：`docs/reid/README.md`

```bash
conda activate hand

# 需先有 models/reid/yolo26m-reid.onnx
bash scripts/reid/convert_yolo26m_reid_pnnx.sh

cd build_person && make -j reid_main
REID_MODEL=n ./scripts/reid/test_reid.sh demo_dataset/face_dataset/ result_reid
```
