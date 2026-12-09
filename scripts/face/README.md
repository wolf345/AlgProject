# face — 人脸检测 / 关键点 / 识别

当前 buffalo_s 模型拷贝与 PC demo 测试入口在本目录。  
模型目录：`models/face/`（由 `convert_*_pnnx.sh` 从 `../face/models/buffalo_s` 拷贝）。

| 脚本 | 说明 |
|------|------|
| `convert_1k3d68_pnnx.sh` | 3D 68 关键点模型 → `models/face/` |
| `convert_2d106det_pnnx.sh` | 2D 106 关键点模型 |
| `convert_w600k_mbf_pnnx.sh` | 人脸识别 embedding 模型（buffalo_s / MobileFaceNet） |
| `convert_w600k_r50_pnnx.sh` | 人脸识别 embedding 模型（buffalo_m/l / ResNet50） |
| `download_minifasnet.sh` | 下载静默活体 ncnn 模型 |
| `convert_genderage_pnnx.sh` | 性别年龄模型 |
| `convert_face_attr_pnnx.sh` | 表情 EfficientNet-B0 + 眼镜/口罩 FaceAttribNet |
| `test_face_detect.sh` | SCRFD 人脸检测（单图 / 文件夹） |
| `test_face_landmark.sh` | 2D 106 关键点 |
| `test_face_landmark_3d68.sh` | 3D 68 关键点 |
| `test_face_recognize.sh` | 人脸比对 / 文件夹批量（`--model mbf\|r50`） |
| `convert_fairface.sh` | FairFace ResNet34 → `models/face/fairface-resnet34-opt` |
| `convert_fastface.sh` | FastFace 三套性别年龄 → `fastface-*-opt` |
| `convert_age_gender_retail.sh` | OpenVINO retail-0013 → `age-gender-retail-0013-opt` |
| `convert_mivolo.sh` | MiVOLO v2 → `mivolo-v2-d1-384-opt` |
| `test_face_genderage.sh` | 性别年龄 |
| `test_face_fairface.sh` | FairFace 人种、性别、年龄段 |
| `test_face_fastface.sh` | FastFace 性别年龄（`--model large\|small\|teacher`） |
| `test_face_age_gender_retail.sh` | retail-0013 性别年龄 |
| `test_face_mivolo.sh` | MiVOLO v2 性别年龄 |
| `test_face_liveness.sh` | 静默活体（MiniFASNetV2 + V1SE） |
| `test_face_attr.sh` | 表情 + 眼镜/口罩 |

**完整文档**：`docs/face/README.md`（每个开源权重的引入和来源见该文「开源模型引入与来源」）  
实际 pnnx 转换在 `../face/scripts/`，本目录脚本负责调用并拷贝到 AlgProject。

```bash
bash scripts/face/convert_1k3d68_pnnx.sh
bash scripts/face/test_face_detect.sh demo_dataset/face_dataset/ result_face
```
