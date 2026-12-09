# hand — 手部检测 + RTMPose 21 关键点

当前手部姿态模型转换与 PC demo 测试入口在本目录。  
模型目录：`models/hand/`（`hand_detect_opt_0630` + `hand-pose-m-opt` / `hand-pose-s-opt`）。

| 脚本 | 说明 |
|------|------|
| `convert_hand_pose_pnnx.sh` | MMPose hand ONNX → ncnn（`m` / `s`） |
| `export_hand_pose_onnx.sh` | 导出 hand-pose-s ONNX |
| `train_hand_pose_s.sh` | 训练 hand-pose-s（可选） |
| `init_hand_pose_s_checkpoint.py` | 初始化 s 版 checkpoint |
| `test_hand_pose.sh` | PC demo（单图 / 文件夹） |

**完整文档**：`docs/hand_pose/README.md`

```bash
conda activate hand

# m 版
./scripts/hand/convert_hand_pose_pnnx.sh m
./scripts/hand/test_hand_pose.sh demo_dataset/face_dataset/ result_hand_pose

# s 版
./scripts/hand/export_hand_pose_onnx.sh s
./scripts/hand/convert_hand_pose_pnnx.sh s
./scripts/hand/test_hand_pose.sh demo_dataset/face_dataset/ result_hand_pose s
```
