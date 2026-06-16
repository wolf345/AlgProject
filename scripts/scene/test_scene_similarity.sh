#!/usr/bin/env bash
# =============================================================================
# test_scene_similarity.sh — 场景相似度（PeopleCounting::similarity）测试
#
# 功能：
#   1. 编译 scene_similarity_test
#   2. 双图相似度测试
#   3. 文件夹相邻帧 1v1 相似度测试，输出 similar/different 分类图
#
# 用法：
#   ./scripts/scene/test_scene_similarity.sh
#
# 环境变量（可选）：
#   IMG1       第一张测试图（默认自动从 demo_dataset 查找）
#   IMG2       第二张测试图（默认同 IMG1）
#   FOLDER     相邻帧测试文件夹（默认 demo_dataset/20260518-20260529/01012063）
#   THRESHOLD  相似度门控阈值，默认 0.7
#   OUT_DIR    输出目录，默认 build_person/scene_similarity_result
#   BUILD_DIR  构建目录，默认 build_person
#
# 示例：
#   IMG1=a.jpg IMG2=b.jpg THRESHOLD=0.8 ./scripts/scene/test_scene_similarity.sh
#   FOLDER=demo_dataset/xxx ./scripts/scene/test_scene_similarity.sh
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
TARGET="scene_similarity_test"
BIN="$BUILD_DIR/bin/scene/$TARGET"

echo "[1/3] 编译 $TARGET ..."
cmake -S "$ROOT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DBUILD_FOR_ANDROID=OFF >/dev/null
cmake --build "$BUILD_DIR" --target "$TARGET" -j"$(nproc)"

if [[ ! -x "$BIN" ]]; then
    echo "未找到可执行文件: $BIN" >&2
    exit 1
fi

echo "[2/3] 双图测试 ..."
IMG1="${IMG1:-}"
IMG2="${IMG2:-}"
if [[ -z "$IMG1" ]]; then
    IMG1="$(find "$ROOT/demo_dataset" -maxdepth 3 -type f \( -name '*.jpg' -o -name '*.png' \) -print -quit 2>/dev/null)"
fi
if [[ -z "$IMG1" || ! -f "$IMG1" ]]; then
    echo "未找到测试图片，请设置 IMG1/IMG2 环境变量" >&2
    exit 1
fi
if [[ -z "$IMG2" ]]; then
    IMG2="$IMG1"
fi

OUT_DIR="${OUT_DIR:-$BUILD_DIR/scene_similarity_result}"
THRESHOLD="${THRESHOLD:-0.7}"

cd "$BUILD_DIR"
"$BIN" "$IMG1" "$IMG2" "$THRESHOLD" "$OUT_DIR"

echo "[3/3] 文件夹相邻帧测试 ..."
FOLDER="${FOLDER:-$ROOT/demo_dataset/20260518-20260529/01012063}"
if [[ ! -d "$FOLDER" ]]; then
    FOLDER="$(find "$ROOT/demo_dataset" -mindepth 1 -maxdepth 2 -type d -print -quit 2>/dev/null)"
fi
if [[ -z "$FOLDER" || ! -d "$FOLDER" ]]; then
    echo "未找到测试文件夹，请设置 FOLDER 环境变量" >&2
    exit 1
fi

"$BIN" "$FOLDER" "$THRESHOLD" "$OUT_DIR"
echo "完成。结果目录: $OUT_DIR"
