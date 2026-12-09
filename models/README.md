# models 目录说明

编译时 CMake 注入 `ALG_MODELS_DIR` 指向本目录。各业务模块按子目录存放，C++ demo 与 Android JNI 使用 `models/<模块>/...` 路径加载。

## 目录结构

```
models/
├── face/                 # 检测 / 关键点 / 识别 / 属性；原始 ONNX 在 intermediate/
├── pose/                 # person-det-nano + person-pose-t/s
├── rtmo/deploy/          # backbone ncnn/mnn + rtmo_dcc_weights.bin
├── yolo11_pose/deploy/   # yolo11n-pose.ncnn.*
├── yolo26_pose/deploy/   # yolo26n-pose.ncnn.*
├── yolo_world/base/      # yolov8s-worldv2.pt，运行时缓存不入库
├── mobile_sam/deploy/    # encoder / decoder
├── people_counting/      # nanodet / yolofast
├── person_attr/          # crossroad-0230 / PP-Human
├── hand/                 # 手部检测 + RTMPose 21 点
├── reid/                 # yolo26n/m-reid
├── mediapipe/            # gesture_recognizer.task
└── tools/                # onnx2ncnn、optimize
```

仓库里放的是原始 ONNX 和上面这些推理文件。`pnnx`、`sim`、`cache`、`archive` 这类中间转换文件没有入库。MiVOLO 的 `mivolo-v2-d1-384-opt.bin` 和原始 onnx 用 Git LFS 存放，克隆时先执行 `git lfs install`。

## 各模块部署文件

| 模块           | 路径                    | 示例                                                                                                                        |
| -------------- | ----------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| 人脸           | `face/`               | `det_500m-opt.*`，`w600k_mbf-opt.*`，`fastface-large-128-opt.*`，`age-gender-retail-0013-opt.*`，`mivolo-v2-d1-384-opt.*` |
| 人体姿态       | `pose/`               | `person-det-nano.*`，`person-pose-t.*`                                                                                  |
| RTMO           | `rtmo/deploy/`        | `rtmo-t-backbone.mnn`，`rtmo-t-backbone-opt.param/.bin`，`rtmo_dcc_weights.bin`                                       |
| YOLO11-Pose    | `yolo11_pose/deploy/` | `yolo11n-pose.ncnn.param/.bin`                                                                                            |
| YOLO26-Pose    | `yolo26_pose/deploy/` | `yolo26n-pose.ncnn.param/.bin`                                                                                            |
| YOLO-World     | `yolo_world/`         | `base/yolov8s-worldv2.pt`，`cache/<hash>/model.ncnn.*`                                                                  |
| MobileSAM      | `mobile_sam/deploy/`  | `mobile_sam_encoder.mnn`，`mobile_sam_decoder.mnn`                                                                      |
| 人流量         | `people_counting/`    | `nanodet-plus-*-op.*`，`person_counting_fastest_coco.*`                                                                 |
| 手部           | `hand/`               | `hand_detect_opt_0630.*`，`hand-pose-m-opt.*`                                                                           |
| 行人 ReID      | `reid/`               | `yolo26n-reid-opt.*`，`yolo26m-reid-opt.*`                                                                              |
| 行人属性       | `person_attr/`        | `person-attr-crossroad-0230-opt.*`，`pplcnet-person-attr-945-opt.*`，`pphgnet-person-attr-954-opt.*`                    |
| MediaPipe 手势 | `mediapipe/`          | `gesture_recognizer.task`                                                                                                 |

## 开源模型引入与来源

下表只记本仓库实际加载的开源模型：它在工程里做什么，以及权重从哪来。文件名带日期的检测权重是在对应开源结构上导出的本仓库文件，不是上游发布的原包。许可以各链接里的说明为准。人脸各项的裁剪和预处理见 [docs/face/README.md](../docs/face/README.md#开源模型引入与来源)。

| 部署文件                                           | 引入                                                           | 来源                                                                                                                                                                                                      |
| -------------------------------------------------- | -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `face/det_500m-opt`                              | SCRFD-500MF 人脸检测，框和 5 点，后续人脸任务都从这里裁        | [InsightFace buffalo_s](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md)，论文 [SCRFD](https://arxiv.org/abs/2105.04714)                                                         |
| `face/2d106det-opt`                              | 2D 106 点                                                      | InsightFace buffalo_s                                                                                                                                                                                     |
| `face/1k3d68-opt`                                | 3D 68 点，再解头部姿态                                         | InsightFace buffalo_s                                                                                                                                                                                     |
| `face/genderage-opt`                             | 性别和具体岁数                                                 | InsightFace buffalo_s                                                                                                                                                                                     |
| `face/fastface-large-128-opt`、`fastface-small-112-opt`、`fastface-teacher-v2s-128-opt` | 性别和具体岁数。large/small 是 MobileNetV3，teacher 是 EfficientNetV2-S | [FastFace](https://github.com/iFurySt/fastface)，权重 [Hugging Face](https://huggingface.co/iFurySt/fastface) |
| `face/age-gender-retail-0013-opt` | 性别和具体岁数，62×62，约 18–75 岁 | [OpenVINO age-gender-recognition-retail-0013](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/age-gender-recognition-retail-0013/README.md) |
| `face/mivolo-v2-d1-384-opt` | 性别和具体岁数。6 通道里人体通道按缺失人体填空 | [MiVOLO v2](https://github.com/WildChlamydia/MiVOLO)，权重 [iitolstykh/mivolo_v2](https://huggingface.co/iitolstykh/mivolo_v2) |
| `face/fairface-resnet34-opt`                     | FairFace 人种 7 类、性别、9 档年龄                            | [FairFace](https://github.com/dchen236/FairFace) ResNet34，权重为 [ModelScope FairFace](https://www.modelscope.cn/models/iic/cv_resnet34_face-attribute-recognition_fairface) |
| `face/w600k_mbf-opt`                             | WebFace600K MobileFaceNet，512 维识别特征                      | InsightFace buffalo_s                                                                                                                                                                                     |
| `face/w600k_r50-opt`                             | WebFace600K ResNet50，512 维。不能和 mbf 交叉比对              | InsightFace buffalo_m / buffalo_l                                                                                                                                                                         |
| `face/minifasnetv2`、`minifasnetv1se`          | 静默活体。V2 扩边 2.7，V1SE 扩边 4.0，类别为打印 / 真人 / 翻拍 | [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)，ncnn 权重在 [APK 资源](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing-APK) 的 `model_1`、`model_2` |
| `face/emotion8-opt`                              | AffectNet 8 类表情，EfficientNet-B0                            | [EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib) 的 `enet_b0_8_best_afew.onnx`，原实现 [hsemotion](https://github.com/av-savchenko/hsemotion)                                                      |
| `face/face_attrib-opt`                           | 眼镜、口罩、墨镜，以及左右眼睁开，五个独立二分类               | 原模型 [Qualcomm FaceAttribNet](https://aihub.qualcomm.com/models/face_attrib_net)，ONNX 来自 [yakhyo/face-attribute](https://github.com/yakhyo/face-attribute)                                             |
| `pose/person-det-nano`                           | RTMDet-nano 行人检测                                           | [MMDetection](https://github.com/open-mmlab/mmdetection) / [MMPose](https://github.com/open-mmlab/mmpose) 的 RTMDet                                                                                         |
| `pose/person-pose-t`                             | RTMPose-t，COCO 17 点                                          | [MMPose RTMPose](https://github.com/open-mmlab/mmpose)                                                                                                                                                     |
| `rtmo/deploy/rtmo-t-backbone`                    | RTMO-t 单阶段姿态，backbone 推理，DCC 在 C++                   | [MMPose RTMO](https://github.com/open-mmlab/mmpose)                                                                                                                                                        |
| `yolo11_pose/deploy/yolo11n-pose`                | YOLO11n 人体框 + 17 点                                         | [Ultralytics](https://github.com/ultralytics/ultralytics) 官方 `yolo11n-pose.pt`                                                                                                                         |
| `yolo26_pose/deploy/yolo26n-pose`                | YOLO26n 人体框 + 17 点                                         | [Ultralytics](https://github.com/ultralytics/ultralytics) 官方 `yolo26n-pose.pt`                                                                                                                         |
| `yolo_world/base/yolov8s-worldv2.pt`             | 开放词汇检测，换类别时重新融合导出 ncnn                        | [Ultralytics YOLO-World](https://github.com/ultralytics/ultralytics)                                                                                                                                       |
| `mobile_sam/deploy/mobile_sam_{encoder,decoder}` | 点提示分割，encoder / decoder 拆开，prompt 在 C++              | [MobileSAM](https://github.com/ChaoningZhang/MobileSAM)，权重经 Ultralytics `mobile_sam.pt` 导出                                                                                                         |
| `people_counting/nanodet-plus-*-op`              | NanoDet-Plus 结构的行人检测。文件名里的日期是本仓库导出批次    | 结构来自 [NanoDet](https://github.com/RangiLyu/nanodet)                                                                                                                                                    |
| `people_counting/person_counting_fastest_coco`   | YOLO-Fastest 结构，COCO 人体检测                               | 结构来自 [Yolo-Fastest](https://github.com/dog-qiuqiu/Yolo-Fastest)                                                                                                                                        |
| `hand/hand_detect_opt_0630`                      | YOLO-Fastest 变体，手部框                                      | 结构来自 [Yolo-Fastest](https://github.com/dog-qiuqiu/Yolo-Fastest)                                                                                                                                        |
| `hand/hand-pose-m-opt`                           | RTMPose-m，手部 21 点                                          | [MMPose Hand5 官方 ONNX](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip)                                         |
| `reid/yolo26n-reid-opt`、`yolo26m-reid-opt`    | YOLO26 ReID，MSMT17，512 维特征。检测框复用上面的 NanoDet      | [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO26 导出                                                                                                                                      |
| `person_attr/person-attr-crossroad-0230-opt`     | 行人八属性（性别、包、帽子、袖长、裤长、头发、外套）和上下衣取色点 | [Open Model Zoo person-attributes-recognition-crossroad-0230](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-attributes-recognition-crossroad-0230/README.md) |
| `person_attr/pplcnet-person-attr-945-opt`        | PP-Human 轻量行人属性，26 类 | [PPLCNet_x1_0_person_attribute_945](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.9/deploy/pipeline/docs/tutorials/pphuman_attribute.md) |
| `person_attr/pphgnet-person-attr-954-opt`        | PP-Human 高精度行人属性，26 类，和上面同一套标签 | [PPHGNet_small_person_attribute_954](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.9/deploy/pipeline/docs/tutorials/pphuman_attribute.md) |
| `mediapipe/gesture_recognizer.task`              | 官方手势识别，掌检测、21 点和手势分类都在这一个文件里          | [MediaPipe](https://github.com/google-ai-edge/mediapipe)，[Gesture Recognizer](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer)                                                    |

## YOLO11-Pose 官方导出流程

完整步骤见 [docs/yolo11_pose/README_official_convert.md](../docs/yolo11_pose/README_official_convert.md)

```bash
conda activate hand && pip install -U ultralytics pnnx ncnn
bash scripts/yolo11_pose/download_models.sh   # = convert_official.sh
bash scripts/yolo11_pose/test_yolo11_pose.sh <image> [out.jpg]
```

中间产物在 `yolo11_pose/intermediate/step01~06/`，manifest 在 `yolo11_pose/manifest/`。

## RTMO 导出流程

完整步骤见 [docs/rtmo/README_mnn_convert.md](../docs/rtmo/README_mnn_convert.md)

```bash
scripts/rtmo/convert_rtmo_mnn.sh          # 一键：end2end -> MNN
scripts/rtmo/test_rtmo_mnn.sh <image> [out.jpg]
```

导出脚本默认写入 `rtmo/deploy/`（部署）与 `rtmo/intermediate/`（中间文件），详见 `rtmo/*.py` 与 `scripts/rtmo/`。

## tools/

| 文件             | 说明          |
| ---------------- | ------------- |
| `onnx2ncnn.sh` | ONNX → ncnn  |
| `optimize.sh`  | ncnn 模型优化 |
