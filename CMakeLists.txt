# 最低 CMake 版本要求
cmake_minimum_required(VERSION 3.4.1)

# 设置 C++ 标准为 C++17
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 项目名称
project(demo)

# 启用调试信息
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O3")

# # 查找 OpenMP（用于并行计算）
# find_package(OpenMP REQUIRED)
# if(OPENMP_FOUND)
#     message(STATUS "✅ OpenMP FOUND")
#     set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
#     set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
#     set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
# endif()

#set(OpenCV_DIR "../3rdparty/opencv/lib/cmake/opencv4")
set(OpenCV_DIR "./3rdparty/opencv-mobile-4.11.0-android/sdk/native/jni/armeabi-v7a")
find_package(OpenCV REQUIRED)

# set(Glslang_DIR "./3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib/cmake/glslang")
# find_package(Glslang REQUIRED)
# if(NOT TARGET Glslang)
#     message(WARNING "Glslang NOT FOUND!  Please set Glslang_DIR environment variable")
# else()
#     message("Glslang FOUND ")
# endif()

include_directories(
    ${CMAKE_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/include/glslang
    ${CMAKE_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/include/ncnn
)
link_directories(
    ${CMAKE_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib
)




#set(ncnn_DIR "../3rdparty/ncnn/lib/cmake/ncnn")
# set(ncnn_DIR "./3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib/cmake/ncnn")
# find_package(ncnn REQUIRED)
# if(NOT TARGET ncnn)
#     message(WARNING "ncnn NOT FOUND!  Please set ncnn_DIR environment variable")
# else()
#     message("ncnn FOUND ")
# endif()



#message(${CMAKE_CURRENT_SOURCE_DIR}/../3rdparty/ncnn/include/ncnn)
# 包含头文件目录
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    #${CMAKE_CURRENT_SOURCE_DIR}/../3rdparty/ncnn/include/ncnn
    # ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/include/ncnn
    # &{CMAKE_CURRENT_BINARY_DIR}/3rdpartyncnn-20250503-android-vulkan/armeabi-v7a/include/glslang
    ${OpenCV_INCLUDE_DIRS}
)

find_library(log-lib log)
find_library(android-lib android)

# 生成 hand_detector_api 动态库
add_library(hand_detector_api SHARED
    src/hand_detect.cpp
    src/hand_detector_api.cpp
    src/hand_detector_jni.cpp
)

target_link_libraries(hand_detector_api
    PRIVATE
    ${OpenCV_LIBRARIES}
    ncnn
    glslang
    ${android-lib}
    ${log-lib}
)


# 生成可以执行文件
# 添加可执行文件
add_executable(demo
    demo.cpp
    # src/hand_detect.cpp
    # src/hand_detector_api.cpp
)

# 链接库：OpenCV + OpenMP + 手动链接本地 libncnn.so
target_link_libraries(demo
    PRIVATE
    hand_detector_api
    ${OpenCV_LIBRARIES}
    ncnn
    # Threads::Threads
    # m
    # dl
)



add_executable(demo_api
    demo_api.cpp
    # src/hand_detect.cpp
    # src/hand_detector_api.cpp
)

# 链接库：OpenCV + OpenMP + 手动链接本地 libncnn.so
target_link_libraries(demo_api
    PRIVATE
    hand_detector_api
    ${OpenCV_LIBRARIES}
    ncnn
    # Threads::Threads
    # m
    # dl
)



# 设置输出目录
set(OUTPUT_DIR ${CMAKE_BINARY_DIR}/output)
file(MAKE_DIRECTORY ${OUTPUT_DIR})

# 拷贝 hand_detector_api.so
add_custom_command(TARGET hand_detector_api POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:hand_detector_api> ${OUTPUT_DIR}
)

# 拷贝 ncnn so
add_custom_command(TARGET hand_detector_api POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    #${CMAKE_CURRENT_SOURCE_DIR}/../3rdparty/ncnn/lib/libncnn.so
    ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib/*.a
    ${OUTPUT_DIR}
)

# 拷贝 OpenCV so（自动查找 OpenCV 所有依赖的 so 并拷贝）
add_custom_command(TARGET hand_detector_api POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    #${CMAKE_CURRENT_SOURCE_DIR}/../3rdparty/opencv/lib
    ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv-mobile-4.11.0-android/sdk/native/staticlibs/armeabi-v7a/*.a
    ${OUTPUT_DIR}
)
# 可选：拷贝 demo、demo_api 可执行文件
# add_custom_command(TARGET demo POST_BUILD
#     COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:demo> ${OUTPUT_DIR}
# )
# add_custom_command(TARGET demo_api POST_BUILD
#     COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:demo_api> ${OUTPUT_DIR}
# )
