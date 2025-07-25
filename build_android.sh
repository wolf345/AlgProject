cmake -DCMAKE_TOOLCHAIN_FILE="/home/qz/project/4_hand/code/hand_detect/3rdparty/android-ndk-r27c-linux/android-ndk-r27c/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI="arm64-v8a" -DANDROID_ARM_NEON=ON \
    -DANDROID_PLATFORM=android-21 -DNCNN_VULKAN=ON ..


cd <ncnn-root-dir>
mkdir -p build-android-armv7
cd build-android-armv7

cmake -DCMAKE_TOOLCHAIN_FILE="/home/qz/project/4_hand/code/hand_detect/3rdparty/android-ndk-r27c-linux/android-ndk-r27c/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI="armeabi-v7a" -DANDROID_ARM_NEON=ON \
    -DANDROID_PLATFORM=android-14 -DNCNN_VULKAN=ON ..

# If you use cmake >= 3.21 and ndk-r23
# you need to add -DANDROID_USE_LEGACY_TOOLCHAIN_FILE=False option for working optimization flags

make -j$(nproc)
make install


# 使用cmake 3.21及以上版本和ndk-r23及以上版本时，需要添加-DANDROID_USE_LEGACY_TOOLCHAIN_FILE=False选项
cmake -DCMAKE_TOOLCHAIN_FILE="/home/qz/project/7_mmpose/AlgProject/3rdparty/android-ndk-r27c-linux/android-ndk-r27c/build/cmake/android.toolchain.cmake"\
     -DANDROID_ABI="armeabi-v7a"\
     -DANDROID_ARM_NEON=ON\
     -DANDROID_PLATFORM=android-14\
     -DNCNN_VULKAN=ON\
     -DBUILD_FOR_ANDROID=ON\
     ..