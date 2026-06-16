#!/usr/bin/env bash
# 兼容入口 → scripts/build/build_alg_android.sh
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/build/build_alg_android.sh" "$@"
