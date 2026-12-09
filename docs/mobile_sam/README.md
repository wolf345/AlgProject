# MobileSAM 点提示分割

基于 Ultralytics `mobile_sam.pt`，拆分为 **encoder + decoder** 两个 MNN 模型，prompt 编码在 C++ 完成。

## 快速开始

```bash
# 1) 编译 MNN（只需一次）
scripts/build/build_mnn_x86.sh

# 2) 导出 ONNX 并转 MNN（需 conda hand + ultralytics，仅离线转换）
bash scripts/mobile_sam/download_models.sh

# 3) 编译 demo
cd build_person && cmake --build . --target mobile_sam_main

# 4) 单张 / 文件夹
./bin/mobile_sam/mobile_sam_main ../demo_dataset/face_dataset/xxx.jpg
./bin/mobile_sam/mobile_sam_main ../demo_dataset/face_dataset/

# 自定义点击点
PX=500 PY=375 ./bin/mobile_sam/mobile_sam_main bus.jpg
```

## API

```cpp
MobileSamAPI api;
api.load();  // 默认 deploy/mobile_sam_{encoder,decoder}.mnn
api.set_image(bgr);  // MNN encoder，可复用
std::vector<MobileSamPoint> points = {{500.f, 375.f, 1}};  // 原图坐标，1=前景
MobileSamResult result;
api.predict(points, result);
api.draw(bgr, result);
```

## 模型文件

| 文件 | 说明 |
|------|------|
| `deploy/mobile_sam_encoder.mnn` | 图像编码器 1024×1024 |
| `deploy/mobile_sam_decoder.mnn` | mask decoder |
| `deploy/mobile_sam_prompt_weights.bin` | C++ prompt 编码权重 |

## 来源

结构来自 [ChaoningZhang/MobileSAM](https://github.com/ChaoningZhang/MobileSAM)。本仓库从 Ultralytics 的 `mobile_sam.pt` 拆成 encoder 和 decoder 两个 MNN，点击点的 prompt 编码放在 C++。下载和转换：`scripts/mobile_sam/download_models.sh`。

## 流程

```mermaid
flowchart LR
    A[原图 BGR] --> B[letterbox 1024 + ImageNet 归一化]
    B --> C[encoder MNN]
    C --> D[image embedding]
    E[点击点坐标] --> F[C++ prompt 编码]
    F --> G[sparse + dense]
    D --> H[decoder MNN]
    G --> H
    H --> I[mask 后处理]
```

## 说明

- **在线推理纯 C++**，不依赖 Python / NCNN
- Python 仅用于离线：`export_onnx.py` → `convert_mnn.sh`
- `set_image()` 跑 encoder；`predict()` 跑 decoder + C++ prompt
- 支持单张图片或文件夹批处理
- 依赖与 RTMO MNN 相同：`libMNN.so` + `libMNN_Express.so`

## 仅重新转 MNN

已有 ONNX 时：

```bash
bash scripts/mobile_sam/convert_mnn.sh
```
