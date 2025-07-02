cmake -DCMAKE_TOOLCHAIN_FILE="/home/qz/project/4_hand/code/hand_detect/3rdparty/android-ndk-r27c-linux/android-ndk-r27c/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI="arm64-v8a" -DANDROID_ARM_NEON=ON \
    -DANDROID_PLATFORM=android-21 -DNCNN_VULKAN=ON ..