# people_counting — 人体检测批量标注

当前 `people_counting_main` PC demo 测试入口在本目录。  
支持 NanoDet / YOLO-Fastest 后端，输出 VOC XML 预标注。


| 脚本                           | 说明                                |
| ---------------------------- | --------------------------------- |
| `test_people_counting.sh`    | 批量人体检测 + VOC XML（支持 `--resume`）   |
| `run_oss_batch_prelabel.sh` | OSS zip 批次：解压 → 检测 → 导出 with/without_person_export |


**完整文档**：`docs/people_counting/README.md`

```bash
cd build_person && make -j people_counting_main

./scripts/people_counting/test_people_counting.sh demo_dataset/20260518-20260529/01012063
./scripts/people_counting/test_people_counting.sh demo_dataset/ --resume result
./scripts/people_counting/test_people_counting.sh demo_dataset/ yolofast result

# OSS zip 批次（默认输入已写死为 20261019-20261026）
./scripts/people_counting/run_oss_batch_prelabel.sh
./scripts/people_counting/run_oss_batch_prelabel.sh --resume --skip-unzip --work-dir result/oss_batch_xxx
```

