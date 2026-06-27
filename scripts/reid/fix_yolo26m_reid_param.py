#!/usr/bin/env python3
"""Post-process pnnx ncnn.param for YOLO26 reid (m/n/s...).

pnnx may emit layers unsupported by ncnn:
  - GlobalMaxPool  -> Pooling (max, global)
  - ReduceL2/Clip/Div/pnnx.Expression -> drop; L2 normalize in C++/Python instead

Usage:
  python3 fix_yolo26m_reid_param.py input.param [output.param]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

MAGIC = "7767517"


def parse_layer_line(line: str) -> tuple[str, str, list[str], str] | None:
    line = line.strip()
    if not line or line == MAGIC:
        return None
    parts = line.split()
    if len(parts) < 4:
        return None
    layer_type = parts[0]
    name = parts[1]
    in_count = int(parts[2])
    out_count = int(parts[3])
    blobs = parts[4 : 4 + in_count + out_count]
    tail = " ".join(parts[4 + in_count + out_count :])
    return layer_type, name, blobs, tail


def collect_blobs(layers: list[str]) -> set[str]:
    blobs: set[str] = set()
    for line in layers:
        parsed = parse_layer_line(line)
        if parsed is None:
            continue
        _, _, layer_blobs, _ = parsed
        blobs.update(layer_blobs)
    return blobs


def fix_param(text: str) -> str:
    lines = text.splitlines()
    if not lines or lines[0].strip() != MAGIC:
        raise ValueError("invalid ncnn param: missing magic header")

    layer_lines = lines[2:]
    last_ip_idx = -1
    for idx, line in enumerate(layer_lines):
        parsed = parse_layer_line(line)
        if parsed and parsed[0] == "InnerProduct":
            last_ip_idx = idx

    if last_ip_idx < 0:
        raise ValueError("InnerProduct head not found")

    out_layers: list[str] = []
    for idx, line in enumerate(layer_lines):
        if idx > last_ip_idx:
            continue

        parsed = parse_layer_line(line)
        if parsed is None:
            out_layers.append(line)
            continue

        layer_type, name, blobs, tail = parsed

        if layer_type == "GlobalMaxPool":
            in_blob, out_blob = blobs[0], blobs[1]
            out_layers.append(
                f"Pooling                  {name:<24} 1 1 {in_blob} {out_blob} 0=0 4=1"
            )
            continue

        if idx == last_ip_idx:
            in_blob = blobs[0]
            out_layers.append(
                f"InnerProduct             {name:<24} 1 1 {in_blob} out0 {tail}"
            )
            continue

        out_layers.append(line)

    blob_count = len(collect_blobs(out_layers))
    header = f"{MAGIC}\n{len(out_layers)} {blob_count}"
    return header + "\n" + "\n".join(out_layers) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_param", type=Path)
    parser.add_argument("output_param", type=Path, nargs="?")
    args = parser.parse_args()

    src = args.input_param.read_text(encoding="utf-8")
    dst_path = args.output_param or args.input_param

    fixed = fix_param(src)
    dst_path.write_text(fixed, encoding="utf-8")

    bad = re.findall(r"^(GlobalMaxPool|ReduceL2|pnnx\.Expression)", fixed, re.M)
    if bad:
        print("warning: unsupported layers remain:", bad, file=sys.stderr)
        return 1

    print(f"fixed param -> {dst_path}")
    print(fixed.splitlines()[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
