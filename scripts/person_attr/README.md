# person_attr — 行人属性

人体框用 NanoDet，属性头只吃人体 ROI。算法说明在 [docs/person_attr/README.md](../../docs/person_attr/README.md)。

| 脚本 | 说明 |
|------|------|
| `test_person_attr.sh` | 路口模型 crossroad-0230，`person_attr_main` |
| `test_paddle_person_attr.sh` | PP-Human，`lcnet` 或 `hgnet`，`paddle_person_attr_main` |
| `convert_person_attr.sh` | 路口模型转到 ncnn |
| `convert_paddle_person_attr.sh` | PP-LCNet / PP-HGNet 转到 ncnn |

```bash
bash scripts/person_attr/test_person_attr.sh /path/to/image.jpg
bash scripts/person_attr/test_paddle_person_attr.sh /path/to/image.jpg result_paddle_person_attr hgnet
```
