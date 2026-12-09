# scene — 场景变化 / 相似度 / 去重

当前场景分析 PC demo 测试入口在本目录。

| 脚本 | 说明 |
|------|------|
| `test_frame_diff.sh` | 帧差法（文件夹 / 双图 / 视频） |
| `test_scene_similarity.sh` | 场景相似度（双图 / 文件夹相邻帧分类） |

**完整文档**：`docs/scene/README.md`  
对应 demo：`frame_diff_main`、`scene_similarity_test`、`scene_dedup_main`、`scene_pairwise_main`（见 `workspace/scene/`）。

```bash
cd build_person && make -j frame_diff_main scene_similarity_test

./scripts/scene/test_frame_diff.sh demo_dataset/20260518-20260529/01012063
./scripts/scene/test_scene_similarity.sh

# 环境变量示例
IMG1=a.jpg IMG2=b.jpg THRESHOLD=0.7 FOLDER=demo_dataset/xxx ./scripts/scene/test_scene_similarity.sh
```
