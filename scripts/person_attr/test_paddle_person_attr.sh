#!/usr/bin/env bash
# NanoDet 人体检测 + PP-Human 行人属性（lcnet 轻量 / hgnet 高精度）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/person_attr/paddle_person_attr_main"

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j paddle_person_attr_main" >&2
    exit 1
fi

if [[ $# -lt 1 ]]; then
    echo "用法: $0 <图片|文件夹> [输出目录] [lcnet|hgnet]" >&2
    exit 1
fi

OUT="${2:-$ROOT/result_paddle_person_attr}"
MODEL="${3:-lcnet}"
"$BIN" "$1" "$OUT" "$MODEL"
