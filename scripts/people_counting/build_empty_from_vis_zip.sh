#!/usr/bin/env bash
# =============================================================================
# build_empty_from_vis_zip.sh — 从挑选的 vis zip 找回原图，生成空标注 hard-neg 集
#
# 输入:  门店子目录下的 *_vis.jpg（误报可视化）
# 输出:  images/ + annotations/（flat，空 VOC，无 <object>）
#        与 result/train_from_vis_res_empty 同布局
#
# 用法:
#   ./scripts/people_counting/build_empty_from_vis_zip.sh \
#     result/vis_20261102_res.zip \
#     --src-images result/oss_batch_20261102_141124_thr04/with_person_export/images \
#     --out result/train_from_vis_20261102_res_empty
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ZIP=""
SRC_IMAGES=""
OUT=""
WORKDIR=""

usage() {
    sed -n '2,18p' "$0" | sed 's/^# \?//'
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage 0 ;;
        --src-images)
            SRC_IMAGES="${2:?}"
            shift 2
            ;;
        --out)
            OUT="${2:?}"
            shift 2
            ;;
        --work-dir)
            WORKDIR="${2:?}"
            shift 2
            ;;
        -*)
            echo "未知选项: $1" >&2
            usage 1
            ;;
        *)
            if [[ -z "$ZIP" ]]; then
                ZIP="$1"
            else
                echo "多余参数: $1" >&2
                usage 1
            fi
            shift
            ;;
    esac
done

[[ -n "$ZIP" ]] || { echo "需要 zip 路径" >&2; usage 1; }
[[ -f "$ZIP" ]] || { echo "zip 不存在: $ZIP" >&2; exit 1; }
ZIP="$(realpath "$ZIP")"

if [[ -z "$SRC_IMAGES" ]]; then
    SRC_IMAGES="$ROOT/result/oss_batch_20261102_141124_thr04/with_person_export/images"
fi
SRC_IMAGES="$(realpath "$SRC_IMAGES")"
[[ -d "$SRC_IMAGES" ]] || { echo "原图目录不存在: $SRC_IMAGES" >&2; exit 1; }

if [[ -z "$OUT" ]]; then
    base="$(basename "$ZIP" .zip)"
    OUT="$ROOT/result/train_from_${base}_empty"
fi
[[ "$OUT" = /* ]] || OUT="$ROOT/$OUT"
mkdir -p "$OUT/images" "$OUT/annotations"

WORKDIR="${WORKDIR:-$OUT/_vis_unpack}"
rm -rf "$WORKDIR"
mkdir -p "$WORKDIR"

echo "======== vis → 空标注 ========"
echo "zip:       $ZIP"
echo "原图目录:  $SRC_IMAGES"
echo "输出:      $OUT"
echo "============================="

echo "[1/3] 解压 vis zip ..."
unzip -qo "$ZIP" -d "$WORKDIR"

echo "[2/3] 匹配原图并写空 VOC ..."
python3 - "$WORKDIR" "$SRC_IMAGES" "$OUT" <<'PY'
import os
import sys
from pathlib import Path

vis_root = Path(sys.argv[1])
src_images = Path(sys.argv[2])
out_dir = Path(sys.argv[3])
img_out = out_dir / "images"
ann_out = out_dir / "annotations"

# 找所有 *_vis.jpg（兼容 zip 顶层多一层目录）
vis_files = sorted(vis_root.rglob("*_vis.jpg"))
if not vis_files:
    vis_files = sorted(vis_root.rglob("*_vis.JPG"))

ok = 0
missing = []
dup = 0
seen = set()

def image_size(path: Path):
    # 轻量读 JPEG/PNG 尺寸，避免强依赖 cv2
    try:
        import cv2
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if im is None:
            return None
        h, w = im.shape[:2]
        d = 1 if im.ndim == 2 else im.shape[2]
        return w, h, d
    except Exception:
        pass
    try:
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
            d = len(im.getbands())
            return w, h, d
    except Exception:
        return None

def write_empty_voc(xml_path: Path, filename: str, image_path: Path, w, h, d):
    xml_path.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<annotation>
  <folder>without_target</folder>
  <filename>{filename}</filename>
  <path>{image_path}</path>
  <source>
    <database>Unknown</database>
  </source>
  <size>
    <width>{w}</width>
    <height>{h}</height>
    <depth>{d}</depth>
  </size>
  <segmented>0</segmented>
</annotation>
""",
        encoding="utf-8",
    )

for vis in vis_files:
    name = vis.name
    if not name.lower().endswith("_vis.jpg"):
        continue
    stem = name[: -len("_vis.jpg")]  # e.g. 01010653_..._000291
    store = vis.parent.name
    # 若父目录就是 unpack 根或 zip 顶层名，再往上找门店号
    if store.startswith("vis_") or store.startswith("_vis") or store == vis_root.name:
        # 扁平时用文件名前缀当门店
        store = stem.split("_", 1)[0]

    if stem in seen:
        dup += 1
        continue
    seen.add(stem)

    src = src_images / store / f"{stem}.jpg"
    if not src.is_file():
        # 兜底：任意扩展名 / 不按门店
        cand = list(src_images.glob(f"**/{stem}.*"))
        src = next((c for c in cand if c.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}), None)
    if src is None or not Path(src).is_file():
        missing.append(f"{store}/{stem}")
        continue

    src = Path(src)
    ext = src.suffix.lower() or ".jpg"
    dest_name = f"{stem}{ext}"
    dest_img = img_out / dest_name
    try:
        os.link(src, dest_img)
    except OSError:
        import shutil
        shutil.copy2(src, dest_img)

    size = image_size(dest_img)
    if size is None:
        missing.append(f"{store}/{stem} (unreadable)")
        dest_img.unlink(missing_ok=True)
        continue
    w, h, d = size
    write_empty_voc(ann_out / f"{stem}.xml", dest_name, dest_img.resolve(), w, h, d)
    ok += 1

miss_path = out_dir / "missing.txt"
if missing:
    miss_path.write_text("\n".join(missing) + "\n", encoding="utf-8")
else:
    if miss_path.exists():
        miss_path.unlink()

summary = out_dir / "summary.txt"
summary.write_text(
    f"""images={img_out}
annotations={ann_out}
count_images={ok}
count_xml={ok}
count_vis_input={len(vis_files)}
count_missing={len(missing)}
count_dup_skipped={dup}
layout=flat (no store subdirs)
note=empty VOC (no object)
src_images={src_images}
vis_zip_unpacked={vis_root}
""",
    encoding="utf-8",
)

print(f"ok={ok} missing={len(missing)} dup_skipped={dup} vis_input={len(vis_files)}")
if missing:
    print(f"missing list: {miss_path}")
    for m in missing[:20]:
        print(f"  MISSING {m}")
    if len(missing) > 20:
        print(f"  ... and {len(missing) - 20} more")
PY

echo "[3/3] 清理临时解压 ..."
rm -rf "$WORKDIR"

echo ""
echo "======== 完成 ========"
cat "$OUT/summary.txt"
echo "输出目录: $OUT"
echo "===================="
