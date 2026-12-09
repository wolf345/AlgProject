#!/usr/bin/env bash
# PC x86 算法库编译手动执行版（与终端逐条敲命令等价）
#
# 用法:
#   bash scripts/build/build_person.sh
#
# 或复制下面命令到终端自行执行。
# RTMO 依赖 MNN，首次编译前需先: bash scripts/build/build_mnn_x86.sh

set -e

# 1. 进入 AlgProject
cd "$(cd "$(dirname "$0")/../.." && pwd)"

# 2. cmake 配置
mkdir -p build_person
cmake -S . -B build_person \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DBUILD_FOR_ANDROID=OFF \
    -DALG_RTMO_MNN=ON

# 3. 编译全部算法库与 demo
cmake --build build_person -j"$(nproc)"

# 4. 查看 API 库
ls -lh build_person/lib/libpose_detector_api.so \
       build_person/lib/libpeople_counting_api.so \
       build_person/lib/libface_detect_api.so

# 5. 查看 demo 可执行文件
ls -lh build_person/bin/pose/ \
       build_person/bin/face/ \
       build_person/bin/people_counting/ \
       build_person/bin/scene/

# 6. 查看打包输出目录
ls -lh build_person/output_x86/ \
       build_person/output_people_counting_x86/ \
       build_person/output_face_detect_x86/
ls -lh build_person/output_rtmo_mnn_x86/ 2>/dev/null || true

# 7. 可选：运行 RTMO MNN demo
# export LD_LIBRARY_PATH=3rdparty/mnn_x86/build/source/backend/opencl:\
# 3rdparty/mnn_x86/build/express:\
# 3rdparty/mnn_x86/build:\
# build_person/lib:$LD_LIBRARY_PATH
# build_person/bin/pose/rtmo_mnn_main demo_dataset/face_dataset/ out.jpg
