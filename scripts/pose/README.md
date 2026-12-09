# pose — 两阶段人体姿态（RTMDet + RTMPose）

当前 `pose_main` PC demo 测试入口在本目录。  
模型：`models/pose/`（检测 + 关键点 ncnn）。

| 脚本 | 说明 |
|------|------|
| `test_pose.sh` | 调用 `pose_main`（单图 / 视频 / 摄像头等多 mode） |

**完整文档**：`docs/pose/README.md`

```bash
# 编译
cd build_person && make -j pose_main

# 单图 demo（mode=1）
./scripts/pose/test_pose.sh 1 demo_dataset/pose/sample.jpg

# 摄像头（mode=10）
./scripts/pose/test_pose.sh 10 0
```

相关单阶段方案：`scripts/yolo11_pose/`、`scripts/rtmo/`。
