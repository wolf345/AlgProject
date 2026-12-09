#!/usr/bin/env bash
# =============================================================================
# run_oss_batch_prelabel.sh — OSS zip 批次人体预标注
#
# 流程：
#   1) 递归解压输入目录下各门店 zip（保持 门店ID/ 结构）
#   2) 调用 people_counting_main 批量检测
#   3) 导出两类结果：
#        with_person_export/     有人：images/ + annotations/
#        without_person_export/  无人：images/ + 空 VOC annotations/
#
# 用法：
#   ./scripts/people_counting/run_oss_batch_prelabel.sh [输入目录] [选项...]
#
# 选项：
#   --resume          断点续跑检测（跳过已处理图）
#   --skip-unzip      跳过解压（已解压过时）
#   --backend NAME    nanodet（默认）或 yolofast
#   --work-dir DIR    工作根目录（解压图 + 检测结果），默认 result/oss_batch_<时间戳>
#   --with-only       只导出有人结果（with_person_export，含 vis），不导出无人
#
# 示例：
#   ./scripts/people_counting/run_oss_batch_prelabel.sh
#   ./scripts/people_counting/run_oss_batch_prelabel.sh /path/to/dir --resume
#   ./scripts/people_counting/run_oss_batch_prelabel.sh /path/to/dir --skip-unzip --work-dir result/oss_batch_xxx
#
# 输出（work-dir 下）：
#   extracted/               解压后的图片
#   detect/run_*/            people_counting_main 中间输出
#   with_person_export/      有人 images/ + annotations/
#   without_person_export/   无人 images/ + annotations/
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_person}"
BIN="$BUILD_DIR/bin/people_counting/people_counting_main"

DEFAULT_INPUT="/home/qz/project/17_coze/unified_qa_gateway/migrated/get_oss_data/oss_sts_output/20261026134758/20261019-20261026"

INPUT=""
RESUME=0
SKIP_UNZIP=0
WITH_ONLY=0
BACKEND="nanodet"
WORK_DIR=""

usage() {
    sed -n '2,35p' "$0" | sed 's/^# \?//'
    exit "${1:-0}"
}

# 将 detect 的 xml 目录导出到 export_dir（images + annotations）
# 参数: xml_src_dir export_dir label
export_from_xml_dir() {
    local xml_dir="$1"
    local export_dir="$2"
    local label="$3"
    local exported=0

    mkdir -p "$export_dir/images" "$export_dir/annotations"
    if [[ ! -d "$xml_dir" ]]; then
        echo "  [$label] 无 xml 目录: $xml_dir"
        echo "$exported"
        return 0
    fi

    while IFS= read -r -d '' xml; do
        local rel_xml="${xml#"$xml_dir"/}"
        local stem="${rel_xml%.xml}"
        local src_img=""
        local ext cand
        for ext in jpg jpeg png bmp webp JPG JPEG PNG; do
            cand="$EXTRACTED/${stem}.${ext}"
            if [[ -f "$cand" ]]; then
                src_img="$cand"
                break
            fi
        done
        if [[ -z "$src_img" ]]; then
            src_img="$(find "$EXTRACTED/$(dirname "$stem")" -maxdepth 1 -type f -name "$(basename "$stem").*" \
                \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' -o -iname '*.webp' \) \
                -print -quit 2>/dev/null || true)"
        fi

        local dest_xml="$export_dir/annotations/${stem}.xml"
        mkdir -p "$(dirname "$dest_xml")"
        cp -f "$xml" "$dest_xml"

        if [[ -n "$src_img" && -f "$src_img" ]]; then
            local img_ext="${src_img##*.}"
            local dest_img="$export_dir/images/${stem}.${img_ext}"
            mkdir -p "$(dirname "$dest_img")"
            ln -f "$src_img" "$dest_img" 2>/dev/null || cp -f "$src_img" "$dest_img"
        else
            echo "  警告[$label]: 找不到原图对应 $stem" >&2
        fi
        exported=$((exported + 1))
    done < <(find "$xml_dir" -type f -name '*.xml' -print0 | sort -z)

    echo "$exported"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage 0 ;;
        --resume) RESUME=1; shift ;;
        --skip-unzip) SKIP_UNZIP=1; shift ;;
        --with-only) WITH_ONLY=1; shift ;;
        --backend)
            BACKEND="${2:?--backend 需要 nanodet|yolofast}"
            shift 2
            ;;
        --work-dir)
            WORK_DIR="${2:?--work-dir 需要路径}"
            shift 2
            ;;
        --keep-without)
            # 兼容旧参数：现已默认导出 without_person_export
            shift
            ;;
        -*)
            echo "未知选项: $1" >&2
            usage 1
            ;;
        *)
            if [[ -z "$INPUT" ]]; then
                INPUT="$1"
            else
                echo "多余参数: $1" >&2
                usage 1
            fi
            shift
            ;;
    esac
done

INPUT="${INPUT:-$DEFAULT_INPUT}"
BACKEND="${BACKEND,,}"
if [[ "$BACKEND" != "nanodet" && "$BACKEND" != "yolofast" ]]; then
    echo "backend 仅支持 nanodet|yolofast，当前: $BACKEND" >&2
    exit 1
fi

if [[ ! -d "$INPUT" ]]; then
    echo "输入目录不存在: $INPUT" >&2
    exit 1
fi

if [[ ! -x "$BIN" ]]; then
    echo "未找到 $BIN，请先编译:" >&2
    echo "  cd $BUILD_DIR && cmake -DBUILD_FOR_ANDROID=OFF .. && make -j people_counting_main" >&2
    exit 1
fi

ts="$(date +%Y%m%d_%H%M%S)"
if [[ -z "$WORK_DIR" ]]; then
    if [[ "$RESUME" -eq 1 ]]; then
        latest="$(ls -1dt "$ROOT"/result/oss_batch_* 2>/dev/null | head -1 || true)"
        if [[ -n "$latest" ]]; then
            WORK_DIR="$latest"
            echo "续跑复用工作目录: $WORK_DIR"
        fi
    fi
    WORK_DIR="${WORK_DIR:-$ROOT/result/oss_batch_$ts}"
fi

EXTRACTED="$WORK_DIR/extracted"
DETECT_ROOT="$WORK_DIR/detect"
WITH_EXPORT="$WORK_DIR/with_person_export"
WITHOUT_EXPORT="$WORK_DIR/without_person_export"
MARKER="$WORK_DIR/unzip_done.marker"

mkdir -p "$WORK_DIR" "$DETECT_ROOT" \
    "$WITH_EXPORT/images" "$WITH_EXPORT/annotations"
if [[ "$WITH_ONLY" -eq 0 ]]; then
    mkdir -p "$WITHOUT_EXPORT/images" "$WITHOUT_EXPORT/annotations"
fi
# 输入已是解压图目录时，extracted 用软链指向输入，避免再拷一份
if [[ ! -e "$EXTRACTED" ]]; then
    if [[ "$SKIP_UNZIP" -eq 1 ]] || [[ -z "$(find "$INPUT" -type f -name '*.zip' -print -quit 2>/dev/null)" ]]; then
        ln -sfn "$(realpath "$INPUT")" "$EXTRACTED"
    else
        mkdir -p "$EXTRACTED"
    fi
elif [[ ! -d "$EXTRACTED" && ! -L "$EXTRACTED" ]]; then
    mkdir -p "$EXTRACTED"
fi

echo "======== OSS 批次预标注 ========"
echo "输入:     $INPUT"
echo "工作目录: $WORK_DIR"
echo "后端:     $BACKEND"
echo "续跑:     $([[ $RESUME -eq 1 ]] && echo 是 || echo 否)"
echo "跳过解压: $([[ $SKIP_UNZIP -eq 1 ]] && echo 是 || echo 否)"
if [[ "$WITH_ONLY" -eq 1 ]]; then
    echo "导出:     with_person_export（仅有人 + vis）"
else
    echo "导出:     with_person_export / without_person_export"
fi
echo "==============================="

# ---------- 1) 解压 ----------
if [[ "$SKIP_UNZIP" -eq 1 ]]; then
    echo "[1/3] 跳过解压 (--skip-unzip)"
elif [[ -f "$MARKER" && "$RESUME" -eq 1 ]]; then
    echo "[1/3] 已有解压标记，跳过解压: $MARKER"
else
    echo "[1/3] 解压 zip ..."
    mapfile -t zips < <(find "$INPUT" -type f -name '*.zip' | sort)
    if [[ ${#zips[@]} -eq 0 ]]; then
        echo "未找到 zip，尝试直接使用目录内已有图片" >&2
    else
        n=0
        total=${#zips[@]}
        for z in "${zips[@]}"; do
            n=$((n + 1))
            rel="$(realpath --relative-to="$INPUT" "$(dirname "$z")")"
            out_dir="$EXTRACTED/$rel"
            mkdir -p "$out_dir"
            if [[ -n "$(find "$out_dir" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) -print -quit 2>/dev/null)" ]]; then
                echo "  [$n/$total] 已存在图片，跳过: $rel"
                continue
            fi
            echo "  [$n/$total] $rel <- $(basename "$z")"
            unzip -qo "$z" -d "$out_dir"
        done
    fi
    date -Iseconds > "$MARKER"
    echo "解压完成 -> $EXTRACTED"
fi

# -L：允许 extracted 为指向已有解压目录的软链
img_count="$(find -L "$EXTRACTED" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' -o -iname '*.webp' \) | wc -l)"
echo "解压图片数: $img_count"
if [[ "$img_count" -eq 0 ]]; then
    echo "没有可检测图片，退出" >&2
    exit 1
fi

# ---------- 2) 检测 ----------
echo "[2/3] 人体检测 ..."
cd "$BUILD_DIR"
detect_args=("$EXTRACTED" "$BACKEND" "$DETECT_ROOT")
if [[ "$RESUME" -eq 1 ]]; then
    detect_args=("$EXTRACTED" --resume "$BACKEND" "$DETECT_ROOT")
fi
"$BIN" "${detect_args[@]}"

RUN_DIR=""
if [[ -L "$DETECT_ROOT/run_active" || -e "$DETECT_ROOT/run_active" ]]; then
    RUN_DIR="$(readlink -f "$DETECT_ROOT/run_active")"
else
    RUN_DIR="$(ls -1dt "$DETECT_ROOT"/run_* 2>/dev/null | head -1 || true)"
fi
if [[ -z "$RUN_DIR" || ! -d "$RUN_DIR" ]]; then
    echo "未找到检测结果目录: $DETECT_ROOT/run_*" >&2
    exit 1
fi
echo "检测结果: $RUN_DIR"

# ---------- 3) 导出 ----------
if [[ "$WITH_ONLY" -eq 1 ]]; then
    echo "[3/3] 导出 with_person_export（仅有人）..."
else
    echo "[3/3] 导出 with_person_export / without_person_export ..."
fi

exported_with="$(export_from_xml_dir "$RUN_DIR/with_target/xml" "$WITH_EXPORT" "with")"
exported_without=0
if [[ "$WITH_ONLY" -eq 0 ]]; then
    exported_without="$(export_from_xml_dir "$RUN_DIR/without_target/xml" "$WITHOUT_EXPORT" "without")"
fi

if [[ -d "$RUN_DIR/with_target/vis" ]]; then
    mkdir -p "$WITH_EXPORT/vis"
    rsync -a --delete "$RUN_DIR/with_target/vis/" "$WITH_EXPORT/vis/" 2>/dev/null \
        || cp -a "$RUN_DIR/with_target/vis/." "$WITH_EXPORT/vis/"
fi

{
    echo "input=$INPUT"
    echo "work_dir=$WORK_DIR"
    echo "run_dir=$RUN_DIR"
    echo "backend=$BACKEND"
    echo "with_only=$WITH_ONLY"
    echo "exported_with_person=$exported_with"
    echo "exported_without_person=$exported_without"
    echo "with_person_export=$WITH_EXPORT"
    if [[ "$WITH_ONLY" -eq 0 ]]; then
        echo "without_person_export=$WITHOUT_EXPORT"
    fi
    date -Iseconds
} > "$WORK_DIR/export_summary.txt"
cp -f "$WORK_DIR/export_summary.txt" "$WITH_EXPORT/export_summary.txt"
if [[ "$WITH_ONLY" -eq 0 ]]; then
    cp -f "$WORK_DIR/export_summary.txt" "$WITHOUT_EXPORT/export_summary.txt"
fi

echo ""
echo "======== 完成 ========"
echo "有人导出: $exported_with -> $WITH_EXPORT"
echo "  images/  annotations/  [vis/]"
if [[ "$WITH_ONLY" -eq 0 ]]; then
    echo "无人导出: $exported_without -> $WITHOUT_EXPORT"
    echo "  images/  annotations/"
else
    echo "无人导出: 跳过 (--with-only)"
fi
echo "汇总: $WORK_DIR/export_summary.txt"
echo "完整检测输出: $RUN_DIR"
echo "续跑示例:"
echo "  $0 --resume --skip-unzip --with-only --work-dir $WORK_DIR"
echo "===================="
