#!/usr/bin/env bash
# 下载多人场景测试图片到 demo_dataset/pose/multi_person/
#
# 用法:
#   bash scripts/yolo11_pose/download_multi_person_demo.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$ROOT/demo_dataset/pose/multi_person"
mkdir -p "$DEST"

download_one() {
    local url="$1" out="$2"
    if [[ -f "$out" ]] && [[ "$(stat -c%s "$out" 2>/dev/null || echo 0)" -gt 10000 ]]; then
        echo "  skip (exists): $(basename "$out")"
        return 0
    fi
    curl -fsSL --connect-timeout 20 --max-time 180 -o "$out" "$url"
    if file "$out" | grep -qiE 'JPEG|PNG'; then
        echo "  ok: $(basename "$out")"
        return 0
    fi
    rm -f "$out"
    echo "  fail: $(basename "$out")" >&2
    return 1
}

echo "[1/4] Ultralytics 官方样例 ..."
download_one "https://ultralytics.com/images/bus.jpg" "$DEST/ultralytics_bus.jpg"
download_one "https://ultralytics.com/images/zidane.jpg" "$DEST/ultralytics_zidane.jpg"
download_one "https://raw.githubusercontent.com/ultralytics/assets/main/im/airport.jpg" \
    "$DEST/ultralytics_airport.jpg"
download_one "https://raw.githubusercontent.com/ultralytics/assets/main/im/boats.jpg" \
    "$DEST/ultralytics_boats.jpg"

echo "[2/4] COCO val2017（公开测试集）..."
COCO_IDS=(
    000000000139 000000000285 000000000632 000000000776 000000000872
    000000013177
)
for id in "${COCO_IDS[@]}"; do
    download_one "http://images.cocodataset.org/val2017/${id}.jpg" \
        "$DEST/coco_val2017_${id}.jpg" || true
done

echo "[3/4] Pexels（免费可商用，多人/群体场景）..."
declare -A PEXELS=(
    [pexels_street_crowd]="https://images.pexels.com/photos/2387873/pexels-photo-2387873.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_office_group]="https://images.pexels.com/photos/3183199/pexels-photo-3183199.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_friends_group]="https://images.pexels.com/photos/3184418/pexels-photo-3184418.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_city_crosswalk]="https://images.pexels.com/photos/1486222/pexels-photo-1486222.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_basketball]="https://images.pexels.com/photos/1752757/pexels-photo-1752757.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_concert_crowd]="https://images.pexels.com/photos/1763075/pexels-photo-1763075.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_team_meeting]="https://images.pexels.com/photos/3184296/pexels-photo-3184296.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_stadium_fans]="https://images.pexels.com/photos/1884574/pexels-photo-1884574.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_dance_group]="https://images.pexels.com/photos/209948/pexels-photo-209948.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_graduation]="https://images.pexels.com/photos/267885/pexels-photo-267885.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_park_friends]="https://images.pexels.com/photos/933964/pexels-photo-933964.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_soccer_team]="https://images.pexels.com/photos/3621104/pexels-photo-3621104.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_street_walkers]="https://images.pexels.com/photos/3760263/pexels-photo-3760263.jpeg?auto=compress&cs=tinysrgb&w=1280"
    [pexels_yoga_group]="https://images.pexels.com/photos/3822906/pexels-photo-3822906.jpeg?auto=compress&cs=tinysrgb&w=1280"
)
for name in "${!PEXELS[@]}"; do
    download_one "${PEXELS[$name]}" "$DEST/${name}.jpg" || true
done

echo "[4/4] 写入来源说明 ..."
cat > "$DEST/SOURCES.md" <<'EOF'
# 多人场景测试图来源

| 前缀 | 来源 | 许可 |
|------|------|------|
| `ultralytics_*` | [Ultralytics 官方样例](https://ultralytics.com/images/) | Ultralytics 文档示例图 |
| `coco_val2017_*` | [COCO val2017](http://cocodataset.org/) | COCO 研究用途 |
| `pexels_*` | [Pexels](https://www.pexels.com/) | Pexels License（免费可商用） |

重新下载：`bash scripts/yolo11_pose/download_multi_person_demo.sh`

批量测试：

```bash
./bin/yolo11_pose/yolo11_pose_main demo_dataset/pose/multi_person/ result_yolo11_pose/
```
EOF

count="$(find "$DEST" -maxdepth 1 -name '*.jpg' | wc -l)"
echo
echo "完成: $count 张 -> $DEST"
ls -lh "$DEST"/*.jpg 2>/dev/null | awk '{print " ", $9, $5}'
