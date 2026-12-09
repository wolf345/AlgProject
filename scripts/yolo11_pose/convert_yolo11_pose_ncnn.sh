#!/usr/bin/env bash
# 兼容旧名：指向官方完整转换流程
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/convert_official.sh" "$@"
