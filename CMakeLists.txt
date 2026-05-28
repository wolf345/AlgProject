# 最低 CMake 版本要求
cmake_minimum_required(VERSION 3.4.1)

# 设置 C++ 标准为 C++17
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 项目名称
project(demo)

# 启用调试信息和异常处理
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O3 -fexceptions -frtti")

# # 查找 OpenMP（用于并行计算）
# find_package(OpenMP REQUIRED)
# if(OPENMP_FOUND)
#     message(STATUS "✅ OpenMP FOUND")
#     set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
#     set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
#     set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
# endif()

option(BUILD_FOR_ANDROID "Build for Android platform" OFF)

if(BUILD_FOR_ANDROID)
    message(STATUS "==> Build for Android")
    set(OpenCV_DIR "${CMAKE_SOURCE_DIR}/3rdparty/opencv-mobile-4.11.0-android/sdk/native/jni/armeabi-v7a")
    set(NCNN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/include/ncnn")
    set(NCNN_LIB_DIR "${CMAKE_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib")
else()
    message(STATUS "==> Build for x86/PC")
    set(OpenCV_DIR "${CMAKE_SOURCE_DIR}/3rdparty/opencv_x86/lib/cmake/opencv4")
    set(NCNN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/3rdparty/ncnn_x86/include/ncnn")
    set(NCNN_LIB_DIR "${CMAKE_SOURCE_DIR}/3rdparty/ncnn_x86/lib")
endif()

find_package(OpenCV REQUIRED)
message(${NCNN_LIB_DIR})

# set(Glslang_DIR "./3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib/cmake/glslang")
# find_package(Glslang REQUIRED)
# if(NOT TARGET Glslang)
#     message(WARNING "Glslang NOT FOUND!  Please set Glslang_DIR environment variable")
# else()
#     message("Glslang FOUND ")
# endif()

# include_directories(
#     ${CMAKE_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/include/glslang
#     ${CMAKE_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/include/ncnn
# )
# link_directories(
#     ${CMAKE_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib
# )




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
    ${CMAKE_CURRENT_SOURCE_DIR}/service/include
    ${CMAKE_CURRENT_SOURCE_DIR}/bytetrack/include
    ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/eigen-3.3.8
    ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/eigen-3.3.8/Eigen
    #${CMAKE_CURRENT_SOURCE_DIR}/../3rdparty/ncnn/include/ncnn
    # ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/include/ncnn
    # &{CMAKE_CURRENT_BINARY_DIR}/3rdpartyncnn-20250503-android-vulkan/armeabi-v7a/include/glslang
    ${OpenCV_INCLUDE_DIRS}
    ${NCNN_INCLUDE_DIR}
)

if(BUILD_FOR_ANDROID)
    find_library(log-lib log)
    find_library(android-lib android)
    find_library(jnigraphics-lib jnigraphics)
    set(EXTRA_LIBS glslang ncnn ${android-lib} ${log-lib} ${jnigraphics-lib})
else()
    set(EXTRA_LIBS ncnn)  # x86 下如果有 glslang 也可以加上
endif()

if(BUILD_FOR_ANDROID)
    add_definitions(-DANDROID_PLATFORM)
    add_definitions(-DNCNN_VULKAN)
endif()

# Eigen 兼容性设置
add_definitions(-DEIGEN_MPL2_ONLY)
add_definitions(-DEIGEN_NO_DEBUG)
add_definitions(-DEIGEN_DONT_PARALLELIZE)
add_definitions(-DEIGEN_DISABLE_UNALIGNED_ARRAY_ASSERT)
add_definitions(-DEIGEN_EXCEPTIONS)
add_definitions(-DEIGEN_HAS_CXX11_NOEXCEPT)

link_directories(${NCNN_LIB_DIR})

if(NOT BUILD_FOR_ANDROID)
    find_package(OpenMP REQUIRED)
    if(OpenMP_CXX_FOUND)
        message(STATUS "✅ OpenMP FOUND")
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
    endif()
endif()

if(BUILD_FOR_ANDROID)
    add_library(pose_detector_api SHARED
        #pose
        src/jitterfilter.cpp
        src/person_detetct_rtm.cpp
        src/person_pose_rtm.cpp
        src/pose_detect_api.cpp
        src/person_detect_yolofast.cpp
        src/person_detect_nanodet.cpp
        service/src/people_counting.cpp
        src/pose_detect_jni.cpp
        #bytetrack
        # bytetrack/src/BYTETracker.cpp
        # bytetrack/src/STrack.cpp
        # bytetrack/src/kalmanFilter.cpp
        # bytetrack/src/lapjv.cpp
        # bytetrack/src/utils.cpp
    )
    #人流量分析api
    add_library(people_counting_api SHARED
        src/person_detect_yolofast.cpp
        src/person_detect_nanodet.cpp
        service/src/people_counting.cpp
        service/src/people_counting_jni.cpp
    )
else()
    add_library(pose_detector_api SHARED
        #pose
        src/jitterfilter.cpp
        src/person_detetct_rtm.cpp
        src/person_pose_rtm.cpp
        src/pose_detect_api.cpp
        src/person_detect_yolofast.cpp
        src/person_detect_nanodet.cpp
        service/src/people_counting.cpp
        #不包含pose_detect_jni.cpp
        #bytetrack
        # bytetrack/src/BYTETracker.cpp
        # bytetrack/src/STrack.cpp
        # bytetrack/src/kalmanFilter.cpp
        # bytetrack/src/lapjv.cpp
        # bytetrack/src/utils.cpp
    )
    add_library(people_counting_api SHARED
        src/person_detect_yolofast.cpp
        src/person_detect_nanodet.cpp
        service/src/people_counting.cpp
    )
endif()

# target_link_libraries(pose_detector_api
#     PRIVATE
#     ${OpenCV_LIBRARIES}
#     ${EXTRA_LIBS}
# )
if(NOT BUILD_FOR_ANDROID)
    target_link_libraries(pose_detector_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
        OpenMP::OpenMP_CXX
    )
    #人流量分析api
    target_link_libraries(people_counting_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
        OpenMP::OpenMP_CXX
    )
else()
    target_link_libraries(pose_detector_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
    )
    #人流量分析api
    target_link_libraries(people_counting_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
    )
endif()

if(BUILD_FOR_ANDROID)
    # 只编译 hand_detector_api
    # add_library(hand_detector_api SHARED
    #     src/hand_detect.cpp
    #     src/hand_detector_api.cpp
    #     src/hand_detector_jni.cpp
    # )
    # target_link_libraries(hand_detector_api
    #     PRIVATE
    #     ${OpenCV_LIBRARIES}
    #     ${EXTRA_LIBS}
    # )
else()
    # 只编译姿态检测相关demo
    add_executable(pose_main
        workspace/pose_main.cpp
    )
    target_link_libraries(pose_main
        PRIVATE
        pose_detector_api
        ${OpenCV_LIBRARIES}
        ncnn
        # 其他PC需要的库
    )


    add_executable(people_counting_main
        workspace/people_counting_main.cpp
    )
    target_link_libraries(people_counting_main
        PRIVATE
        people_counting_api
        ${OpenCV_LIBRARIES}
        ncnn
    )

endif()


# 设置输出目录（子目录名区分平台，避免 x86 / Android 产物混放或覆盖）
if(BUILD_FOR_ANDROID)
    set(ALG_OUTPUT_SUFFIX "android_armeabi-v7a")
else()
    set(ALG_OUTPUT_SUFFIX "x86")
endif()
set(OUTPUT_DIR ${CMAKE_BINARY_DIR}/output_${ALG_OUTPUT_SUFFIX})
file(MAKE_DIRECTORY ${OUTPUT_DIR})

if(BUILD_FOR_ANDROID)
    # 拷贝 pose_detector_api.so
    add_custom_command(TARGET pose_detector_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:pose_detector_api> ${OUTPUT_DIR}
    )
    # 拷贝 ncnn 静态库
    add_custom_command(TARGET pose_detector_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib/*.a
        ${OUTPUT_DIR}
    )
    # 拷贝 OpenCV 静态库
    add_custom_command(TARGET pose_detector_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv-mobile-4.11.0-android/sdk/native/staticlibs/armeabi-v7a/*.a
        ${OUTPUT_DIR}
    )
else()
    # 拷贝 pose_detector_api.so
    add_custom_command(TARGET pose_detector_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:pose_detector_api> ${OUTPUT_DIR}
    )
    # 拷贝 ncnn x86 库（假设为 .so 或 .a，按实际情况修改）
    add_custom_command(TARGET pose_detector_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ncnn_x86/lib/*.a
        ${OUTPUT_DIR}
    )
    file(GLOB OPENCV_SO_FILES "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencvx86/lib/*.so*")
    if(OPENCV_SO_FILES)
        add_custom_command(TARGET pose_detector_api POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${OPENCV_SO_FILES}
            ${OUTPUT_DIR}
        )
    endif()
endif()


set(OUTPUT_DIR_PEOPLE_COUNTING ${CMAKE_BINARY_DIR}/output_people_counting_${ALG_OUTPUT_SUFFIX})
file(MAKE_DIRECTORY ${OUTPUT_DIR_PEOPLE_COUNTING})

add_custom_command(TARGET people_counting_api POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:people_counting_api> ${OUTPUT_DIR_PEOPLE_COUNTING}
)

if(BUILD_FOR_ANDROID)
    add_custom_command(TARGET people_counting_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib/*.a
        ${OUTPUT_DIR_PEOPLE_COUNTING}
    )
    add_custom_command(TARGET people_counting_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv-mobile-4.11.0-android/sdk/native/staticlibs/armeabi-v7a/*.a
        ${OUTPUT_DIR_PEOPLE_COUNTING}
    )
else()
    add_custom_command(TARGET people_counting_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ncnn_x86/lib/*.a
        ${OUTPUT_DIR_PEOPLE_COUNTING}
    )
endif()
# 可选：拷贝 demo、demo_api 可执行文件
# add_custom_command(TARGET demo POST_BUILD
#     COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:demo> ${OUTPUT_DIR}
# )
# add_custom_command(TARGET demo_api POST_BUILD
#     COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:demo_api> ${OUTPUT_DIR}
# )
