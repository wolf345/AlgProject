#!/usr/bin/env python3
"""pnnx 会丢掉 ReduceMax 的 axes。改成 ncnn Reduction：对 H、W 做 max，keepdims。"""

import sys
from pathlib import Path


def patch(path: Path) -> None:
    lines = []
    n = 0
    for line in path.read_text().splitlines(True):
        if not line.startswith("ReduceMax"):
            lines.append(line)
            continue
        parts = line.split()
        if len(parts) != 6:
            raise SystemExit("unexpected ReduceMax line: %s" % line)
        lines.append(
            "Reduction".ljust(24)
            + " %s %s %s %s %s 0=4 1=0 -23303=2,1,2 4=1 5=1\n"
            % (parts[1].ljust(24), parts[2], parts[3], parts[4], parts[5])
        )
        n += 1
    if n != 3:
        raise SystemExit("expected 3 ReduceMax, got %d" % n)
    path.write_text("".join(lines))
    print("patched", n, "Reduction in", path)


if __name__ == "__main__":
    patch(Path(sys.argv[1]))
