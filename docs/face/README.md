# 人脸算法

SCRFD 系列人脸检测 + InsightFace buffalo 子模型（关键点、识别、属性）。

## 算法流程

### 总览

所有人脸下游任务共享同一检测前端，在检测框（及 5 点）基础上裁剪 ROI 再推理。

```mermaid
flowchart TD
    A[BGR 输入图] --> B[SCRFD det_500m]
    B --> C{任务类型}
    C -->|检测| D[输出框 + 5 关键点 + 可视化]
    C -->|106 点| E[仿射对齐 ROI]
    C -->|68 点 3D| F[仿射对齐 ROI]
    C -->|识别| G[对齐 ROI w600k_mbf 或 w600k_r50]
    C -->|性别年龄| H[对齐 ROI genderage]
    C -->|静默活体| Q[扩边 ROI MiniFASNet x2]
    C -->|表情| S[扩边 ROI emotion8]
    C -->|眼镜口罩| T[letterbox ROI face_attrib]
    E --> I[2d106det SimCC/回归]
    F --> J[1k3d68 3D 关键点 + PnP 姿态]
    G --> K[512 维特征 L2 归一化]
    H --> L[性别 M/F + 年龄]
    I --> M[绘制 106 点]
    J --> N[绘制 68 点 + pitch/yaw/roll]
    K --> O[余弦相似度比对]
    L --> P[标注可视化]
    Q --> R[打印 / 真人 / 翻拍]
    S --> U[8 类表情]
    T --> V[眼镜 / 墨镜 / 口罩]
```

### 1. 人脸检测（SCRFD）

| 步骤 | 说明 |
|------|------|
| 输入 | BGR，`models/face/det_500m-opt` |
| 预处理 | 缩放至网络输入（如 640），保持比例 pad |
| 推理 | ncnn 多尺度 anchor 检测 |
| 后处理 | NMS，输出 `xmin,ymin,xmax,ymax,score` + 5 个关键点 |
| 输出 | `FaceObject[]`，demo 绘制绿框与关键点 |

### 2. 106 点 2D 关键点

| 步骤 | 说明 |
|------|------|
| ROI | 以检测框为中心仿射裁剪对齐 |
| 模型 | `2d106det-opt` |
| 后处理 | 106 个 `(x,y,score)` 映射回原图 |
| 输出 | 叠加关键点可视化 jpg |

### 3. 68 点 3D 关键点

| 步骤 | 说明 |
|------|------|
| ROI | 同检测框仿射裁剪 |
| 模型 | `1k3d68-opt` |
| 后处理 | 68 点 3D + solvePnP 估计头部姿态 |
| 输出 | pitch / yaw / roll 与 3D 点可视化 |

### 4. 人脸识别

| 步骤 | 说明 |
|------|------|
| ROI | 最大人脸对齐裁剪 |
| 模型 | `w600k_mbf-opt`（默认）或 `w600k_r50-opt`（`--model r50`） |
| 后处理 | 512 维 embedding，L2 归一化 |
| 比对 | 余弦相似度，默认阈值 **0.4** 判 SAME。两套骨干的特征不能交叉比对 |
| Demo | 单图打印特征 / 双图 1:1 / 文件夹两两 `pairs.csv` |

### 5. 静默活体（MiniFASNet）

| 步骤 | 说明 |
|------|------|
| ROI | 检测框按 2.7 与 4.0 两档扩边，各缩放到 80×80，BGR 0~255 |
| 模型 | `minifasnetv2`（scale 2.7）+ `minifasnetv1se`（scale 4.0） |
| 后处理 | 两路 3 类概率相加后取 argmax |
| 类别 | 0 打印攻击，1 真人，2 屏幕翻拍 |
| Demo | 图上标注类别和真人概率 |

### 6. 表情、眼镜、口罩

| 步骤 | 说明 |
|------|------|
| 表情 ROI | 检测框各边外扩 10%，拉到 224×224 RGB，外部 ImageNet 均值方差 |
| 表情模型 | `emotion8-opt`（HSEmotion EfficientNet-B0，AffectNet 8 类） |
| 表情类别 | 生气、轻蔑、厌恶、恐惧、高兴、平静、悲伤、惊讶。图外 softmax 后取最大 |
| 属性 ROI | 检测框 letterbox 到 128×128，黑边居中，只做 /255 |
| 属性模型 | `face_attrib-opt`（Qualcomm FaceAttribNet） |
| 属性头 | 左眼睁开、右眼睁开、眼镜、口罩、墨镜，各自 sigmoid，阈值 0.5 |
| Demo | 控制台打印中文类别；图上用英文（OpenCV 不能画中文） |

### 7. 性别年龄

| 步骤 | 说明 |
|------|------|
| ROI | 检测框裁剪 |
| 模型 | `genderage-opt` |
| 输出 | 性别（M/F）+ 年龄标在图上 |

### 8. FastFace 性别年龄

| 步骤 | 说明 |
|------|------|
| ROI | SCRFD 5 点 ArcFace 对齐。对齐失败时退回检测框拉伸 |
| 模型 | `fastface-large-128-opt`（默认，128）、`fastface-small-112-opt`（112）、`fastface-teacher-v2s-128-opt`（128） |
| 预处理 | RGB，ImageNet 均值方差 |
| 输出 | 性别 logits，0 女、1 男。年龄是 0–100 岁分布的期望 |

### 9. retail-0013 性别年龄

| 步骤 | 说明 |
|------|------|
| ROI | 检测框直接拉到 62×62，不补边 |
| 模型 | `age-gender-retail-0013-opt` |
| 预处理 | BGR，像素保持 0–255 |
| 输出 | softmax 性别，顺序女、男。年龄输出乘 100 得到岁数。训练范围大约 18–75 岁 |

### 10. MiVOLO v2 性别年龄

| 步骤 | 说明 |
|------|------|
| ROI | 检测框 letterbox 到 384，黑边居中 |
| 模型 | `mivolo-v2-d1-384-opt`，6 通道。前 3 通道是人脸，后 3 通道是人体 |
| 人体 | 这条人脸流程没有人体框，后 3 通道按官方缺失人体填成归一化空图 |
| 预处理 | RGB，ImageNet 均值方差 |
| 输出 | 前 2 维性别 logits，模型里 0 是男、1 是女，接口里改成 0 女、1 男。年龄 = raw × 122 + 61 |

### 11. FairFace（人种、性别、年龄段）

| 步骤 | 说明 |
|------|------|
| ROI | 检测框四周各外扩 0.25，拉到 224×224 RGB，ImageNet 均值方差 |
| 模型 | `fairface-resnet34-opt`，ResNet34，约 82MB |
| 输出 | 18 维 logits，分三段 softmax。人种 7 类、性别男/女、年龄 9 档：0-2、3-9、10-19、20-29、30-39、40-49、50-59、60-69、70+。同一张脸上再用 `1k3d68` 标 pitch / yaw / roll |

## 模型与文件

| 任务 | 模型路径 |
|------|----------|
| 检测 | `models/face/det_500m-opt.param/.bin` |
| 106 点 | `models/face/2d106det-opt.param/.bin` |
| 68 点 3D | `models/face/1k3d68-opt.param/.bin` |
| 识别 | `models/face/w600k_mbf-opt.param/.bin`，`models/face/w600k_r50-opt.param/.bin` |
| 性别年龄 | `models/face/genderage-opt.param/.bin` |
| FastFace | `models/face/fastface-large-128-opt`、`fastface-small-112-opt`、`fastface-teacher-v2s-128-opt` |
| retail-0013 | `models/face/age-gender-retail-0013-opt.param/.bin` |
| MiVOLO v2 | `models/face/mivolo-v2-d1-384-opt.param/.bin` |
| 静默活体 | `models/face/minifasnetv2.param/.bin`，`models/face/minifasnetv1se.param/.bin` |
| 表情 | `models/face/emotion8-opt.param/.bin` |
| 眼镜 / 口罩 | `models/face/face_attrib-opt.param/.bin` |
| FairFace | `models/face/fairface-resnet34-opt.param/.bin` |

## 开源模型引入与来源

人脸权重都来自公开仓库，转成 ncnn 后放在 `models/face/`。使用范围以各仓库和模型卡上的许可为准。

### InsightFace buffalo

检测、106 点、3D 68 点、性别年龄和两套识别特征来自 InsightFace 的 buffalo 包。`det_500m` 的框和 5 点是后面所有人脸任务的裁剪依据。两套识别模型都输出 512 维特征，`w600k_mbf` 和 `w600k_r50` 不能交叉比对。

- 仓库：[deepinsight/insightface](https://github.com/deepinsight/insightface)
- 模型包说明：[model_zoo/README.md](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md)
- 检测论文：SCRFD，[arXiv:2105.04714](https://arxiv.org/abs/2105.04714)

| 部署文件 | 所在包 | 引入 |
|----------|--------|------|
| `det_500m-opt` | buffalo_s | SCRFD-500MF，人脸框和 5 点 |
| `2d106det-opt` | buffalo_s | 2D 106 点 |
| `1k3d68-opt` | buffalo_s | 3D 68 点，再解 pitch / yaw / roll |
| `genderage-opt` | buffalo_s | 性别和年龄 |
| `w600k_mbf-opt` | buffalo_s | WebFace600K 上训练的 MobileFaceNet |
| `w600k_r50-opt` | buffalo_m、buffalo_l | WebFace600K 上训练的 ResNet50 |

仓库里已经带有转好的 ncnn 文件。`scripts/face/convert_*_pnnx.sh` 中，buffalo 系列会调用仓库外的 `../face` 工程，公开克隆不包含这个目录。需要自己重转时，按上表下载 ONNX，再用 pnnx 写到 `models/face/`。FairFace、FastFace、retail-0013、MiVOLO 和静默活体的脚本可以在本仓库里单独运行。

### MiniFASNet 静默活体

两路模型直接用官方 Android 工程里的 ncnn，没有再走 ONNX。`minifasnetv2` 对应 APK 的 `model_1`（MiniFASNetV2，扩边 2.7），`minifasnetv1se` 对应 `model_2`（MiniFASNetV1SE，扩边 4.0）。输入 80×80 BGR，softmax 在图内。类别是打印、真人、翻拍。

- 算法：[minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)
- 权重：[Silent-Face-Anti-Spoofing-APK](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing-APK) 的 `engine/src/main/assets/live/model_1`、`model_2`
- 下载：`scripts/face/download_minifasnet.sh`

### 表情 HSEmotion

`emotion8-opt` 是 AffectNet 8 类表情，骨干 EfficientNet-B0，原文件名 `enet_b0_8_best_afew`。输入 224×224 RGB，ImageNet 均值方差在 C++ 里做。类别顺序：生气、轻蔑、厌恶、恐惧、高兴、平静、悲伤、惊讶。

- ONNX：[sb-ai-lab/EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib) 的 `models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx`
- 原实现：[av-savchenko/hsemotion](https://github.com/av-savchenko/hsemotion)
- 转换：`scripts/face/convert_face_attr_pnnx.sh`

### 眼镜、口罩、墨镜 FaceAttribNet

`face_attrib-opt` 来自 Qualcomm FaceAttribNet。五个头各自二分类：左眼睁开、右眼睁开、眼镜、口罩、墨镜，阈值 0.5。输入 128×128 letterbox，像素除以 255，均值方差在网络里。

- 原模型卡：[Qualcomm AI Hub / FaceAttribNet](https://aihub.qualcomm.com/models/face_attrib_net)
- 本仓库使用的 ONNX：[yakhyo/face-attribute](https://github.com/yakhyo/face-attribute) 的 release `face_attrib_net.onnx`
- 转换：`scripts/face/convert_face_attr_pnnx.sh`

### FairFace

`fairface-resnet34-opt` 是 FairFace 的 ResNet34。18 维输出按官方 `predict.py` 切开：前 7 维人种（白人、黑人、拉丁裔、东亚、东南亚、印度裔、中东），接着男女，再是 9 个年龄段。检测框外扩 0.25 后缩到 224×224。权重来自 ModelScope 上的同一结构检查点。

- 论文：[FairFace, WACV 2021](https://openaccess.thecvf.com/content/WACV2021/papers/Karkkainen_FairFace_Face_Attribute_Dataset_for_Balanced_Race_Gender_and_Age_WACV_2021_paper.pdf)
- 代码与标签：[dchen236/FairFace](https://github.com/dchen236/FairFace)
- 权重：[ModelScope FairFace](https://www.modelscope.cn/models/iic/cv_resnet34_face-attribute-recognition_fairface)
- 转换：`scripts/face/convert_fairface.sh`

### FastFace

三套权重都输出性别和具体年龄。`fastface-large-128` 是 MobileNetV3-Large，`fastface-small-112` 是 MobileNetV3-Small，`fastface-teacher-v2s-128` 是 EfficientNetV2-S。输入分别是 128、112、128，5 点对齐后做 ImageNet 归一化。性别 0 是女、1 是男。年龄是 101 个整岁 logits 的期望。

- 仓库：[iFurySt/fastface](https://github.com/iFurySt/fastface)，Apache-2.0
- 权重：[Hugging Face iFurySt/fastface](https://huggingface.co/iFurySt/fastface)
- 转换：`scripts/face/convert_fastface.sh`

### age-gender-recognition-retail-0013

Open Model Zoo 的全卷积性别年龄网络。输入 62×62 BGR，不做额外归一化。性别 softmax 顺序是女、男。年龄头的数值乘 100 是岁数，官方说明覆盖大约 18–75 岁。

- 说明：[age-gender-recognition-retail-0013](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/age-gender-recognition-retail-0013/README.md)
- 本仓库用的 ONNX 来自 [ailia-models](https://github.com/ailia-ai/ailia-models/tree/master/face_recognition/age-gender-recognition-retail)，转换前去掉了 NHWC 到 NCHW 的 Transpose
- 转换：`scripts/face/convert_age_gender_retail.sh`

### MiVOLO v2

`mivolo_d1_384` 同时看人脸和人体，输入 384，6 通道。性别 logits 在模型里是 0 男、1 女。年龄回归按 `raw * 122 + 61` 还原。当前 demo 没有人体检测，人体三通道使用官方的缺失人体空图。

- 仓库：[WildChlamydia/MiVOLO](https://github.com/WildChlamydia/MiVOLO)，Apache-2.0
- 权重：[iitolstykh/mivolo_v2](https://huggingface.co/iitolstykh/mivolo_v2)
- 转换：`scripts/face/convert_mivolo.sh`

## API 与 Demo

| 组件 | 路径 |
|------|------|
| 动态库 | `libface_detect_api.so` |
| Demo | `workspace/face/face_*_main.cpp` |
| 脚本 | `scripts/face/test_face_*.sh` |
| 模型转换 | `scripts/face/convert_*_pnnx.sh` |

## 编译与运行

```bash
cd build_person && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j face_detect_main
./scripts/face/test_face_detect.sh demo_dataset/face_dataset/
./bin/face/face_recognize_main img_a.jpg img_b.jpg
```

详细 demo 参数见 [workspace/README.md](../../workspace/README.md#face--人脸相关)。
