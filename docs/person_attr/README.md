# 行人属性

人体框用现有 NanoDet，属性头只吃人体 ROI。这里有两套实现：OpenVINO 路口模型，以及 PP-Human 的两套 26 属性模型。

## PP-Human（PP-LCNet / PP-HGNet）

[PP-Human 快速开始](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.9/deploy/pipeline/docs/tutorials/PPHuman_QUICK_STARTED.md) 里的两套行人属性，都是 26 维多标签，输入输出一致，只是骨干不同。

| 部署文件 | 骨干 | 官方 mA |
|----------|------|---------|
| `pplcnet-person-attr-945-opt` | PP-LCNet_x1_0 | 94.5，轻量，约 6.5MB |
| `pphgnet-person-attr-954-opt` | PP-HGNet_small | 95.4，高精度，约 86MB |

```mermaid
flowchart TD
    A[BGR 原图] --> B[NanoDet 行人框]
    B --> C[裁剪 ROI]
    C --> D["resize 192x256，BGR 转 RGB"]
    D --> E["(像素/255 - mean) / std"]
    E --> F[ncnn 属性网络]
    F --> G[26 个 sigmoid 概率]
```

| 步骤 | 说明 |
|------|------|
| 检测 | `nanodet-plus-260529-op`，默认阈值 0.4 |
| 预处理 | ROI 拉到 **宽 192、高 256**，不保持比例。RGB，先除 255，再减 ImageNet 均值 `[0.485, 0.456, 0.406]`、除标准差 `[0.229, 0.224, 0.225]` |
| 输出 | `out0` 26 维，网络里已经做过 sigmoid。顺序跟模型包 `infer_cfg.yml` 的 `label_list` 一致 |
| 阈值 | 默认 **0.5**。眼镜 **0.3**，正面持物 **0.6**。年龄、朝向在组内取最大。袖长比短袖和长袖两个分数，取高的那个 |

26 个通道：

| 下标 | 属性 | 怎么读 |
|------|------|--------|
| 0 | 帽子 | ≥ 0.5 |
| 1 | 眼镜 | ≥ 0.3 |
| 2、3 | 短袖、长袖 | 分高的一边 |
| 4–7 | 上衣条纹、logo、格子、拼接 | 最高分 ≥ 0.5 才标，否则不标 |
| 8–13 | 下装条纹、图案、长外套、长裤、短裤、裙子 | 超过 0.5 的都标；一个都没有就取最高分 |
| 14 | 靴子 | ≥ 0.5 |
| 15–17 | 手提包、单肩包、双肩包 | 最高分 ≥ 0.5，否则无包 |
| 18 | 正面持物 | ≥ 0.6 |
| 19–21 | 60 岁以上、18–60、18 岁以下 | 三选一 |
| 22 | 女 | ≥ 0.5 为女，否则为男 |
| 23–25 | 正面、侧面、背面 | 三选一 |

年龄顺序以随权重发布的 `infer_cfg.yml` 和[属性标注说明](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.9/docs/advanced_tutorials/customization/pphuman_attribute.md)为准：19 是 60 岁以上，21 是 18 岁以下。官方 `attr_infer.py` 把这两端写反了，这里没有跟着写反。

fp32 下 ncnn 和 Paddle Inference 的最大误差约 5e-5。

```bash
cd build_person && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j paddle_person_attr_main
./scripts/person_attr/test_paddle_person_attr.sh <图片或文件夹> [输出目录] [lcnet|hgnet]
```

默认 `lcnet`。图上 OpenCV 写英文摘要，控制台打中文摘要和 26 个概率。

权重来自 [PPLCNet_x1_0_person_attribute_945_infer](https://bj.bcebos.com/v1/paddledet/models/pipeline/PPLCNet_x1_0_person_attribute_945_infer.zip) 和 [PPHGNet_small_person_attribute_954_infer](https://bj.bcebos.com/v1/paddledet/models/pipeline/PPHGNet_small_person_attribute_954_infer.zip)，Apache-2.0。转换脚本：`scripts/person_attr/convert_paddle_person_attr.sh`。

## OpenVINO crossroad-0230

路口行人属性模型，转成 ncnn。八个属性和上下衣取色点，和上面的 26 类不是同一套标签。

## 算法流程

```mermaid
flowchart TD
    A[BGR 原图] --> B[NanoDet 行人框]
    B --> C[裁剪 ROI]
    C --> D[resize 80x160 BGR 0~255]
    D --> E[ncnn 属性网络]
    E --> F[8 个 sigmoid 概率]
    E --> G[上衣点 / 下衣点]
    G --> H[点周围 k-means 主色]
```

| 步骤 | 说明 |
|------|------|
| 检测 | `nanodet-plus-260529-op`，默认阈值 0.4 |
| 预处理 | ROI 拉到 **宽 80、高 160**，BGR，像素 0~255。均值 128 在网络里减，C++ 不再做归一化 |
| 属性 | `out0` 8 维，顺序：男、手提包、背包、帽子、长袖、长裤、长发、外套。**大于 0.5** 算有 |
| 取色点 | `out1` 上衣、`out2` 下衣，两个值是相对 ROI 的 x、y（0~1） |
| 主色 | 以点为中心取一块区域（宽约 1/3、高约 1/4），k-means 5 类取最多的颜色。图上黄点是上衣，蓝点是下衣 |

官方卡上 `has_longsleeves` 的 F1 只有 0.21，长袖这项不要单独当硬条件。

## 来源

- 模型卡：[person-attributes-recognition-crossroad-0230](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-attributes-recognition-crossroad-0230/README.md)
- 权重：Open Model Zoo 2023.0 FP32 IR
- 取色区域和属性顺序对齐 [Crossroad Camera demo](https://github.com/openvinotoolkit/open_model_zoo/blob/master/demos/crossroad_camera_demo/cpp/detection_person_attr.hpp)
- 许可：Apache-2.0

IR 只有 Conv / Add / Mul / ReLU / Concat / MaxPool / ReduceMax / Sigmoid。pnnx 会丢掉 ReduceMax 的轴，转换脚本把它改成 ncnn `Reduction`（对高和宽做 max，keepdims）。fp32 下和 ONNX 最大误差约 1e-6。

## 文件

| 路径 | 作用 |
|------|------|
| `models/person_attr/pplcnet-person-attr-945-opt.param/.bin` | PP-LCNet 部署模型 |
| `models/person_attr/pphgnet-person-attr-954-opt.param/.bin` | PP-HGNet 部署模型 |
| `models/person_attr/person-attr-crossroad-0230-opt.param/.bin` | crossroad-0230 部署模型 |
| `include/person_attr/paddle_person_attr.h` | `PaddlePersonAttr` |
| `include/person_attr/person_attr.h` | `PersonAttr` |
| `workspace/person_attr/paddle_person_attr_main.cpp` | 检测 + PP-Human 属性 demo |
| `workspace/person_attr/person_attr_main.cpp` | 检测 + crossroad 属性 demo |
| `scripts/person_attr/convert_paddle_person_attr.sh` | 下载两套 Paddle 模型并转到 ncnn |
| `scripts/person_attr/test_paddle_person_attr.sh` | PP-Human demo |
| `scripts/person_attr/convert_person_attr.sh` | 下载 IR 并转到 ncnn |
| `scripts/person_attr/test_person_attr.sh` | crossroad demo |

## 编译与运行

```bash
cd build_person && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j person_attr_main
./scripts/person_attr/test_person_attr.sh <图片或文件夹> [输出目录]
```

图上 OpenCV 只能写英文。控制台打中文类别和 8 个概率，旁边两个色块是上衣、下衣主色。
