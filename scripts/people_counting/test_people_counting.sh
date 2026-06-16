#!/usr/bin/env bash
# =============================================================================
# test_people_counting.sh — 人体检测批量标注 PC 端测试
#
# 功能：
#   调用 people_counting_main，批量检测人体并输出 VOC 格式 XML 预标注
#   支持 NanoDet（默认）和 YOLO-Fastest 后端，支持 --resume 断点续跑
#
# 用法：
#   ./scripts/people_counting/test_people_counting.sh <图片或文件夹> [--resume] [yolofast|nanodet] [输出根目录]
#
# 示例：
#   ./scripts/people_counting/test_people_counting.sh demo_dataset/20260518-20260529/01012063
#   ./scripts/people_counting/test_people_counting.sh demo_dataset/ --resume result
#   ./scripts/people_counting/test_people_counting.sh demo_dataset/ yolofast result
#
# 输出：result/run_<时间戳>/（with_target/xml、without_target/xml、processed.txt）
#
# 编译：cd build_person && make -j people_counting_main
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/people_counting/people_counting_main"
INPUT="${1:-$ROOT/demo_dataset/20260518-20260529/01012063}"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j people_counting_main" >&2
    exit 1
fi

cd "$BUILD_DIR"
if [[ $# -ge 1 ]]; then
    "$BIN" "$@"
else
    "$BIN" "$INPUT"
fi
