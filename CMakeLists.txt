# 最低 CMake 版本要求
cmake_minimum_required(VERSION 3.5)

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

option(BUILD_FOR_ANDROID "Build for Android platform" ON)
option(ALG_RTMO_MNN "Build RTMO MNN backend (rtmo_mnn_main)" ON)
option(ALG_MEDIAPIPE_OFFICIAL "Use official MediaPipe Tasks C API for gesture recognizer" ON)
if(BUILD_FOR_ANDROID)
    option(ALG_RTMO_MNN_GPU "Use MNN Vulkan GPU on Android" ON)
else()
    option(ALG_RTMO_MNN_GPU "Use MNN OpenCL GPU (PC only)" ON)
    option(ALG_NCNN_VULKAN "Use NCNN Vulkan GPU on PC (optional, needs ncnn_x86_vulkan)" OFF)
endif()

set(ALG_RTMO_MNN_READY OFF)
set(ALG_RTMO_MNN_SRC "")
set(ALG_RTMO_MNN_LINK_LIBS "")

# 统一产物目录：可执行文件 bin/<模块>/，动态库 lib/
set(ALG_BIN_ROOT ${CMAKE_BINARY_DIR}/bin)
set(ALG_LIB_DIR ${CMAKE_BINARY_DIR}/lib)
file(MAKE_DIRECTORY ${ALG_LIB_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${ALG_LIB_DIR})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${ALG_LIB_DIR})
list(APPEND CMAKE_BUILD_RPATH ${ALG_LIB_DIR})

function(alg_set_demo_bin target subdir)
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${ALG_BIN_ROOT}/${subdir}
        BUILD_RPATH "\$ORIGIN/../../lib"
        INSTALL_RPATH "\$ORIGIN/../../lib"
    )
    target_compile_definitions(${target} PRIVATE
        ALG_MODELS_DIR="${CMAKE_SOURCE_DIR}/models"
        ALG_DEMO_DATASET_DIR="${CMAKE_SOURCE_DIR}/demo_dataset"
    )
endfunction()

function(alg_set_lib_models target)
    target_compile_definitions(${target} PRIVATE
        ALG_MODELS_DIR="${CMAKE_SOURCE_DIR}/models"
    )
endfunction()

if(BUILD_FOR_ANDROID)
    set(ALG_MEDIAPIPE_LIB_SUBDIR "android_armeabi-v7a")
else()
    set(ALG_MEDIAPIPE_LIB_SUBDIR "x86")
endif()

set(ALG_MEDIAPIPE_READY OFF)
set(ALG_MEDIAPIPE_INC_DIR "${CMAKE_SOURCE_DIR}/3rdparty/mediapipe/include")
set(ALG_MEDIAPIPE_LIB_DIR "${CMAKE_SOURCE_DIR}/3rdparty/mediapipe/lib/${ALG_MEDIAPIPE_LIB_SUBDIR}")
set(ALG_MEDIAPIPE_SO "${ALG_MEDIAPIPE_LIB_DIR}/libgesture_recognizer.so")

if(ALG_MEDIAPIPE_OFFICIAL)
    if(EXISTS "${ALG_MEDIAPIPE_SO}")
        set(ALG_MEDIAPIPE_READY ON)
        message(STATUS "MediaPipe official: ${ALG_MEDIAPIPE_SO}")
    else()
        message(WARNING "MediaPipe official .so not found at ${ALG_MEDIAPIPE_SO}; run scripts/mediapipe/build_official_x86.sh")
    endif()
endif()

set(ALG_GESTURE_RECOGNIZER_SRC
    src/mediapipe/hand_types.cpp
    src/mediapipe/gesture_recognizer_api.cpp
    src/mediapipe/mp_result_converter.cpp
)

if(NOT BUILD_FOR_ANDROID)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(OPENCV4 QUIET opencv4)
    endif()
    if(OPENCV4_FOUND)
        message(STATUS "MediaPipe gesture: link system OpenCV ${OPENCV4_VERSION}")
    else()
        message(FATAL_ERROR "MediaPipe gesture (x86) requires pkg-config opencv4 (sudo apt install libopencv-dev)")
    endif()

    function(alg_gesture_use_system_opencv target)
        # BEFORE + non-SYSTEM: must precede global include_directories(3rdparty/opencv_x86).
        # Do not use PkgConfig::IMPORTED_TARGET here — it adds -isystem paths that lose to -I 3rdparty.
        target_include_directories(${target} BEFORE PRIVATE ${OPENCV4_INCLUDE_DIRS})
        target_compile_options(${target} PRIVATE ${OPENCV4_CFLAGS_OTHER})
        target_link_directories(${target} PRIVATE ${OPENCV4_LIBDIR})
        foreach(_opencv_lib IN LISTS OPENCV4_LIBRARIES)
            target_link_libraries(${target} PRIVATE ${OPENCV4_LIBDIR}/lib${_opencv_lib}.so)
        endforeach()
    endfunction()
endif()

if(BUILD_FOR_ANDROID)
    message(STATUS "==> Build for Android")
    set(OpenCV_DIR "${CMAKE_SOURCE_DIR}/3rdparty/opencv-mobile-4.11.0-android/sdk/native/jni/armeabi-v7a")
    set(NCNN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/include/ncnn")
    set(NCNN_LIB_DIR "${CMAKE_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib")
    if(ALG_RTMO_MNN)
        set(MNN_ANDROID_ABI "armeabi-v7a")
        set(MNN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/3rdparty/MNN/include")
        set(MNN_LIB_DIR "${CMAKE_SOURCE_DIR}/3rdparty/mnn_android/${MNN_ANDROID_ABI}")
        if(EXISTS "${MNN_LIB_DIR}/libMNN.so")
            set(ALG_RTMO_MNN_READY ON)
            list(APPEND ALG_RTMO_MNN_LINK_LIBS
                "${MNN_LIB_DIR}/libMNN.so"
                "${MNN_LIB_DIR}/libMNN_Express.so"
            )
            if(ALG_RTMO_MNN_GPU AND EXISTS "${MNN_LIB_DIR}/libMNN_Vulkan.so")
                list(APPEND ALG_RTMO_MNN_LINK_LIBS "${MNN_LIB_DIR}/libMNN_Vulkan.so")
                message(STATUS "RTMO MNN Android GPU: Vulkan")
            else()
                message(STATUS "RTMO MNN Android GPU: CPU (no libMNN_Vulkan.so or ALG_RTMO_MNN_GPU=OFF)")
            endif()
        else()
            message(WARNING "MNN Android not built at ${MNN_LIB_DIR}; run scripts/build/build_mnn_android.sh")
        endif()
    endif()
else()
    message(STATUS "==> Build for x86/PC")
    set(OpenCV_DIR "${CMAKE_SOURCE_DIR}/3rdparty/opencv_x86/lib/cmake/opencv4")

    set(NCNN_CPU_ROOT "${CMAKE_SOURCE_DIR}/3rdparty/ncnn_x86")
    set(NCNN_VULKAN_ROOT "${CMAKE_SOURCE_DIR}/3rdparty/ncnn_x86_vulkan")
    set(ALG_NCNN_VULKAN_READY OFF)
    if(ALG_NCNN_VULKAN AND EXISTS "${NCNN_VULKAN_ROOT}/lib/libncnn.a")
        set(NCNN_ROOT "${NCNN_VULKAN_ROOT}")
        set(ALG_NCNN_VULKAN_READY ON)
        message(STATUS "NCNN PC: Vulkan (${NCNN_ROOT})")
    else()
        set(NCNN_ROOT "${NCNN_CPU_ROOT}")
        if(ALG_NCNN_VULKAN)
            message(WARNING "ALG_NCNN_VULKAN=ON but ${NCNN_VULKAN_ROOT} missing; using CPU ncnn. Run scripts/build/build_ncnn_x86_vulkan.sh")
        else()
            message(STATUS "NCNN PC: CPU only (${NCNN_ROOT})")
        endif()
    endif()
    set(NCNN_INCLUDE_DIR "${NCNN_ROOT}/include/ncnn")
    set(NCNN_LIB_DIR "${NCNN_ROOT}/lib")
    if(ALG_RTMO_MNN)
        set(MNN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/3rdparty/MNN/include")
        set(MNN_LIB_DIR "${CMAKE_SOURCE_DIR}/3rdparty/mnn_x86/build")
        if(EXISTS "${MNN_LIB_DIR}/libMNN.so")
            set(ALG_RTMO_MNN_READY ON)
            set(MNN_EXPRESS_LIB "${MNN_LIB_DIR}/express/libMNN_Express.so")
            list(APPEND ALG_RTMO_MNN_LINK_LIBS
                "${MNN_LIB_DIR}/libMNN.so"
                "${MNN_EXPRESS_LIB}"
            )
            if(ALG_RTMO_MNN_GPU)
                find_package(OpenCL QUIET)
                if(OpenCL_FOUND)
                    list(APPEND ALG_RTMO_MNN_LINK_LIBS OpenCL::OpenCL)
                    message(STATUS "RTMO MNN GPU: OpenCL enabled")
                else()
                    message(WARNING "OpenCL not found; set -DALG_RTMO_MNN_GPU=OFF for CPU")
                endif()
            else()
                message(STATUS "RTMO MNN GPU: disabled (CPU)")
            endif()
        else()
            message(WARNING "MNN not built at ${MNN_LIB_DIR}; run scripts/build/build_mnn_x86.sh")
        endif()
    endif()
endif()

if(ALG_RTMO_MNN AND ALG_RTMO_MNN_READY AND NOT BUILD_FOR_ANDROID)
    set(ALG_RTMO_MNN_SRC src/rtmo/person_rtmo_mnn.cpp)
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
    ${CMAKE_CURRENT_SOURCE_DIR}/include/common
    ${CMAKE_CURRENT_SOURCE_DIR}/include/face
    ${CMAKE_CURRENT_SOURCE_DIR}/include/hand
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mediapipe
    ${CMAKE_CURRENT_SOURCE_DIR}/include/person_detect
    ${CMAKE_CURRENT_SOURCE_DIR}/include/common
    ${CMAKE_CURRENT_SOURCE_DIR}/include/pose
    ${CMAKE_CURRENT_SOURCE_DIR}/include/rtmo
    ${CMAKE_CURRENT_SOURCE_DIR}/include/yolo11_pose
    ${CMAKE_CURRENT_SOURCE_DIR}/include/yolo26_pose
    ${CMAKE_CURRENT_SOURCE_DIR}/include/yolo_world
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mobile_sam
    ${CMAKE_CURRENT_SOURCE_DIR}/include/reid
    ${CMAKE_CURRENT_SOURCE_DIR}/include/person_attr
    ${CMAKE_CURRENT_SOURCE_DIR}/include/scene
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

if(ALG_MEDIAPIPE_OFFICIAL)
    if(EXISTS "${ALG_MEDIAPIPE_INC_DIR}/mediapipe/tasks/c/vision/gesture_recognizer/gesture_recognizer.h")
        include_directories(${ALG_MEDIAPIPE_INC_DIR})
    endif()
endif()

if(BUILD_FOR_ANDROID)
    find_library(log-lib log)
    find_library(android-lib android)
    find_library(jnigraphics-lib jnigraphics)
    set(EXTRA_LIBS glslang ncnn ${android-lib} ${log-lib} ${jnigraphics-lib})
else()
    if(ALG_NCNN_VULKAN_READY)
        set(EXTRA_LIBS ncnn glslang SPIRV MachineIndependent OSDependent GenericCodeGen glslang-default-resource-limits)
        find_library(DL_LIB dl)
        if(DL_LIB)
            list(APPEND EXTRA_LIBS ${DL_LIB})
        endif()
    else()
        set(EXTRA_LIBS ncnn)
    endif()
endif()

if(BUILD_FOR_ANDROID)
    add_definitions(-DANDROID_PLATFORM)
    add_definitions(-DNCNN_VULKAN)
elseif(ALG_NCNN_VULKAN_READY)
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
        src/common/jitterfilter.cpp
        src/scene/frame_diff.cpp
        src/scene/robust_scene_change.cpp
        src/scene/scene_change_api.cpp
        src/pose/person_detetct_rtm.cpp
        src/pose/person_pose_rtm.cpp
        src/rtmo/person_rtmo.cpp
        src/rtmo/rtmo_postprocess.cpp
        ${ALG_RTMO_MNN_SRC}
        src/pose/pose_detect_api.cpp
        src/person_detect/person_detect_yolofast.cpp
        src/person_detect/person_detect_nanodet.cpp
        service/src/people_counting.cpp
        src/pose/pose_detect_jni.cpp
        #bytetrack
        # bytetrack/src/BYTETracker.cpp
        # bytetrack/src/STrack.cpp
        # bytetrack/src/kalmanFilter.cpp
        # bytetrack/src/lapjv.cpp
        # bytetrack/src/utils.cpp
    )
    #人流量分析api
    add_library(people_counting_api SHARED
        src/person_detect/person_detect_yolofast.cpp
        src/person_detect/person_detect_nanodet.cpp
        src/scene/robust_scene_change.cpp
        src/scene/scene_change_api.cpp
        service/src/people_counting.cpp
        service/src/people_counting_jni.cpp
    )
    add_library(face_detect_api SHARED
        src/face/face_detect_scrfd.cpp
        src/face/face_landmark_2d106.cpp
        src/face/face_landmark_3d68.cpp
        src/face/face_recognize_mbf.cpp
        src/face/face_genderage.cpp
        src/face/face_liveness.cpp
        src/face/face_emotion.cpp
        src/face/face_attrib.cpp
        src/face/face_fairface.cpp
        src/face/face_fastface.cpp
        src/face/face_age_gender_retail.cpp
        src/face/face_mivolo.cpp
    )
    add_library(reid_api SHARED
        src/reid/yolo26m_reid.cpp
        src/reid/reid_api.cpp
        src/reid/person_reid_api.cpp
        src/person_detect/person_detect_nanodet.cpp
    )
    alg_set_lib_models(reid_api)
    add_library(person_attr_api SHARED
        src/person_attr/person_attr.cpp
        src/person_attr/paddle_person_attr.cpp
        src/person_detect/person_detect_nanodet.cpp
    )
    alg_set_lib_models(person_attr_api)
    if(ALG_MEDIAPIPE_OFFICIAL AND ALG_MEDIAPIPE_READY)
        add_library(gesture_recognizer_api SHARED
            ${ALG_GESTURE_RECOGNIZER_SRC}
        )
        target_link_libraries(gesture_recognizer_api PRIVATE "${ALG_MEDIAPIPE_SO}")
        set_target_properties(gesture_recognizer_api PROPERTIES
            BUILD_RPATH "${ALG_MEDIAPIPE_LIB_DIR}"
            INSTALL_RPATH "${ALG_MEDIAPIPE_LIB_DIR}"
        )
        target_link_libraries(gesture_recognizer_api
            PRIVATE
            ${OpenCV_LIBRARIES}
            ${EXTRA_LIBS}
        )
    endif()
    if(ALG_RTMO_MNN AND ALG_RTMO_MNN_READY)
        add_library(rtmo_mnn_api SHARED
            src/rtmo/rtmo_mnn_api.cpp
            src/rtmo/rtmo_mnn_jni.cpp
            src/rtmo/person_rtmo_mnn.cpp
            src/rtmo/rtmo_postprocess.cpp
        )
        target_include_directories(rtmo_mnn_api PRIVATE ${MNN_INCLUDE_DIR})
        if(ALG_RTMO_MNN_GPU AND EXISTS "${MNN_LIB_DIR}/libMNN_Vulkan.so")
            target_compile_definitions(rtmo_mnn_api PRIVATE MNN_USE_VULKAN)
        endif()
        target_link_libraries(rtmo_mnn_api
            PRIVATE
            ${OpenCV_LIBRARIES}
            ${EXTRA_LIBS}
            ${ALG_RTMO_MNN_LINK_LIBS}
        )
        message(STATUS "RTMO MNN Android API: rtmo_mnn_api")
    endif()
    add_library(hand_pose_api SHARED
        src/hand/hand_detect.cpp
        src/hand/hand_pose_rtm.cpp
        src/hand/hand_pose_detect_api.cpp
        src/common/jitterfilter.cpp
    )
    alg_set_lib_models(hand_pose_api)
    target_link_libraries(hand_pose_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
    )
    add_library(yolo11_pose_api SHARED
        src/yolo11_pose/person_yolo11_pose.cpp
        src/yolo11_pose/yolo11_pose_api.cpp
    )
    alg_set_lib_models(yolo11_pose_api)
    target_link_libraries(yolo11_pose_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
    )
    add_library(yolo26_pose_api SHARED
        src/yolo26_pose/person_yolo26_pose.cpp
        src/yolo26_pose/yolo26_pose_api.cpp
    )
    alg_set_lib_models(yolo26_pose_api)
    target_link_libraries(yolo26_pose_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
    )
    add_library(yolo_world_api SHARED
        src/yolo_world/person_yolo_world.cpp
        src/yolo_world/yolo_world_api.cpp
    )
    alg_set_lib_models(yolo_world_api)
    target_link_libraries(yolo_world_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
    )
    add_library(mobile_sam_api SHARED
        src/mobile_sam/person_mobile_sam.cpp
        src/mobile_sam/mobile_sam_api.cpp
    )
    alg_set_lib_models(mobile_sam_api)
    target_link_libraries(mobile_sam_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
    )
    if(ALG_RTMO_MNN AND ALG_RTMO_MNN_READY)
        target_include_directories(mobile_sam_api PRIVATE ${MNN_INCLUDE_DIR})
        target_link_libraries(mobile_sam_api PRIVATE ${ALG_RTMO_MNN_LINK_LIBS})
        if(ALG_RTMO_MNN_GPU AND EXISTS "${MNN_LIB_DIR}/libMNN_Vulkan.so")
            target_compile_definitions(mobile_sam_api PRIVATE MNN_USE_VULKAN)
        endif()
    endif()
else()
    add_library(pose_detector_api SHARED
        #pose
        src/common/jitterfilter.cpp
        src/scene/frame_diff.cpp
        src/scene/robust_scene_change.cpp
        src/scene/scene_change_api.cpp
        src/pose/person_detetct_rtm.cpp
        src/pose/person_pose_rtm.cpp
        src/rtmo/person_rtmo.cpp
        src/rtmo/rtmo_postprocess.cpp
        ${ALG_RTMO_MNN_SRC}
        src/pose/pose_detect_api.cpp
        src/person_detect/person_detect_yolofast.cpp
        src/person_detect/person_detect_nanodet.cpp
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
        src/person_detect/person_detect_yolofast.cpp
        src/person_detect/person_detect_nanodet.cpp
        src/scene/robust_scene_change.cpp
        src/scene/scene_change_api.cpp
        service/src/people_counting.cpp
    )
    add_library(face_detect_api SHARED
        src/face/face_detect_scrfd.cpp
        src/face/face_landmark_2d106.cpp
        src/face/face_landmark_3d68.cpp
        src/face/face_recognize_mbf.cpp
        src/face/face_genderage.cpp
        src/face/face_liveness.cpp
        src/face/face_emotion.cpp
        src/face/face_attrib.cpp
        src/face/face_fairface.cpp
        src/face/face_fastface.cpp
        src/face/face_age_gender_retail.cpp
        src/face/face_mivolo.cpp
    )
    add_library(reid_api SHARED
        src/reid/yolo26m_reid.cpp
        src/reid/reid_api.cpp
        src/reid/person_reid_api.cpp
        src/person_detect/person_detect_nanodet.cpp
    )
    alg_set_lib_models(reid_api)
    add_library(person_attr_api SHARED
        src/person_attr/person_attr.cpp
        src/person_attr/paddle_person_attr.cpp
        src/person_detect/person_detect_nanodet.cpp
    )
    alg_set_lib_models(person_attr_api)
    if(ALG_MEDIAPIPE_OFFICIAL AND ALG_MEDIAPIPE_READY)
        add_library(gesture_recognizer_api SHARED
            ${ALG_GESTURE_RECOGNIZER_SRC}
        )
        target_link_libraries(gesture_recognizer_api PRIVATE "${ALG_MEDIAPIPE_SO}")
        set_target_properties(gesture_recognizer_api PROPERTIES
            BUILD_RPATH "${ALG_MEDIAPIPE_LIB_DIR}"
            INSTALL_RPATH "${ALG_MEDIAPIPE_LIB_DIR}"
        )
        target_link_libraries(gesture_recognizer_api PRIVATE OpenMP::OpenMP_CXX)
        alg_gesture_use_system_opencv(gesture_recognizer_api)
    endif()
    add_library(hand_pose_api SHARED
        src/hand/hand_detect.cpp
        src/hand/hand_pose_rtm.cpp
        src/hand/hand_pose_detect_api.cpp
        src/common/jitterfilter.cpp
    )
    alg_set_lib_models(hand_pose_api)
    target_link_libraries(hand_pose_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
        OpenMP::OpenMP_CXX
    )
    add_library(yolo11_pose_api SHARED
        src/yolo11_pose/person_yolo11_pose.cpp
        src/yolo11_pose/yolo11_pose_api.cpp
    )
    alg_set_lib_models(yolo11_pose_api)
    target_link_libraries(yolo11_pose_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
        OpenMP::OpenMP_CXX
    )
    add_library(yolo26_pose_api SHARED
        src/yolo26_pose/person_yolo26_pose.cpp
        src/yolo26_pose/yolo26_pose_api.cpp
    )
    alg_set_lib_models(yolo26_pose_api)
    target_link_libraries(yolo26_pose_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
        OpenMP::OpenMP_CXX
    )
    add_library(yolo_world_api SHARED
        src/yolo_world/person_yolo_world.cpp
        src/yolo_world/yolo_world_api.cpp
    )
    alg_set_lib_models(yolo_world_api)
    target_link_libraries(yolo_world_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
        OpenMP::OpenMP_CXX
    )
    add_library(mobile_sam_api SHARED
        src/mobile_sam/person_mobile_sam.cpp
        src/mobile_sam/mobile_sam_api.cpp
    )
    alg_set_lib_models(mobile_sam_api)
    target_link_libraries(mobile_sam_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
        OpenMP::OpenMP_CXX
    )
    if(ALG_RTMO_MNN AND ALG_RTMO_MNN_READY)
        target_include_directories(mobile_sam_api PRIVATE ${MNN_INCLUDE_DIR})
        target_link_libraries(mobile_sam_api PRIVATE ${ALG_RTMO_MNN_LINK_LIBS})
        if(ALG_RTMO_MNN_GPU)
            target_compile_definitions(mobile_sam_api PRIVATE MNN_USE_OPENCL)
        endif()
    else()
        message(FATAL_ERROR "mobile_sam_api requires MNN. Run scripts/build/build_mnn_x86.sh")
    endif()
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
    target_link_libraries(face_detect_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
        OpenMP::OpenMP_CXX
    )
    target_link_libraries(reid_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
        OpenMP::OpenMP_CXX
    )
    target_link_libraries(person_attr_api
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
    target_link_libraries(face_detect_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
    )
    target_link_libraries(reid_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
    )
    target_link_libraries(person_attr_api
        PRIVATE
        ${OpenCV_LIBRARIES}
        ${EXTRA_LIBS}
    )
endif()

if(BUILD_FOR_ANDROID)
    # 只编译 hand_detector_api
    # add_library(hand_detector_api SHARED
    #     src/hand/hand_detect.cpp
    #     src/hand/hand_detector_api.cpp
    #     src/hand/hand_detector_jni.cpp
    # )
    # target_link_libraries(hand_detector_api
    #     PRIVATE
    #     ${OpenCV_LIBRARIES}
    #     ${EXTRA_LIBS}
    # )
else()
    # 只编译姿态检测相关demo
    add_executable(pose_main
        workspace/pose/pose_main.cpp
    )
    alg_set_demo_bin(pose_main pose)
    target_link_libraries(pose_main
        PRIVATE
        pose_detector_api
        ${OpenCV_LIBRARIES}
        ncnn
        # 其他PC需要的库
    )

    add_executable(rtmo_main
        workspace/rtmo/rtmo_main.cpp
    )
    alg_set_demo_bin(rtmo_main rtmo)
    target_link_libraries(rtmo_main
        PRIVATE
        pose_detector_api
        ${OpenCV_LIBRARIES}
        ncnn
    )

    if(ALG_RTMO_MNN AND ALG_RTMO_MNN_READY)
        target_include_directories(pose_detector_api PRIVATE ${MNN_INCLUDE_DIR})
        target_link_libraries(pose_detector_api PRIVATE ${ALG_RTMO_MNN_LINK_LIBS})
        if(ALG_RTMO_MNN_GPU)
            target_compile_definitions(pose_detector_api PRIVATE MNN_USE_OPENCL)
        endif()
        add_executable(rtmo_mnn_main
            workspace/rtmo/rtmo_mnn_main.cpp
        )
        alg_set_demo_bin(rtmo_mnn_main rtmo)
        if(ALG_RTMO_MNN_GPU)
            target_compile_definitions(rtmo_mnn_main PRIVATE ALG_RTMO_MNN_USE_GPU=1)
        endif()
        target_link_libraries(rtmo_mnn_main
            PRIVATE
            pose_detector_api
            ${OpenCV_LIBRARIES}
            ${ALG_RTMO_MNN_LINK_LIBS}
        )
        message(STATUS "RTMO MNN demo: rtmo_mnn_main")
    endif()

    add_executable(yolo11_pose_main
        workspace/yolo11_pose/yolo11_pose_main.cpp
    )
    alg_set_demo_bin(yolo11_pose_main yolo11_pose)
    target_link_libraries(yolo11_pose_main
        PRIVATE
        yolo11_pose_api
        ${OpenCV_LIBRARIES}
        ncnn
    )

    add_executable(yolo26_pose_main
        workspace/yolo26_pose/yolo26_pose_main.cpp
    )
    alg_set_demo_bin(yolo26_pose_main yolo26_pose)
    target_link_libraries(yolo26_pose_main
        PRIVATE
        yolo26_pose_api
        ${OpenCV_LIBRARIES}
        ncnn
    )

    add_executable(yolo_world_main
        workspace/yolo_world/yolo_world_main.cpp
    )
    alg_set_demo_bin(yolo_world_main yolo_world)
    target_link_libraries(yolo_world_main
        PRIVATE
        yolo_world_api
        ${OpenCV_LIBRARIES}
        ncnn
    )

    add_executable(mobile_sam_main
        workspace/mobile_sam/mobile_sam_main.cpp
    )
    alg_set_demo_bin(mobile_sam_main mobile_sam)
    target_link_libraries(mobile_sam_main
        PRIVATE
        mobile_sam_api
        ${OpenCV_LIBRARIES}
    )
    if(ALG_RTMO_MNN AND ALG_RTMO_MNN_READY)
        target_link_libraries(mobile_sam_main PRIVATE ${ALG_RTMO_MNN_LINK_LIBS})
    endif()

    add_executable(people_counting_main
        workspace/people_counting/people_counting_main.cpp
    )
    alg_set_demo_bin(people_counting_main people_counting)
    target_link_libraries(people_counting_main
        PRIVATE
        people_counting_api
        ${OpenCV_LIBRARIES}
        ncnn
    )

    add_executable(frame_diff_main
        workspace/scene/frame_diff_main.cpp
    )
    alg_set_demo_bin(frame_diff_main scene)
    target_link_libraries(frame_diff_main
        PRIVATE
        pose_detector_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    # add_executable(robust_scene_change_main
    #     workspace/scene/robust_scene_change_main.cpp
    # )
    # alg_set_demo_bin(robust_scene_change_main scene)
    # target_link_libraries(robust_scene_change_main
    #     PRIVATE
    #     pose_detector_api
    #     ${OpenCV_LIBRARIES}
    #     ncnn
    #     OpenMP::OpenMP_CXX
    # )

    add_executable(scene_similarity_test
        workspace/scene/scene_similarity_test.cpp
    )
    alg_set_demo_bin(scene_similarity_test scene)
    target_link_libraries(scene_similarity_test
        PRIVATE
        people_counting_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(scene_dedup_main
        workspace/scene/scene_dedup_main.cpp
    )
    alg_set_demo_bin(scene_dedup_main scene)
    target_link_libraries(scene_dedup_main
        PRIVATE
        pose_detector_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(scene_pairwise_main
        workspace/scene/scene_pairwise_main.cpp
    )
    alg_set_demo_bin(scene_pairwise_main scene)
    target_link_libraries(scene_pairwise_main
        PRIVATE
        pose_detector_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(face_detect_main
        workspace/face/face_detect_main.cpp
    )
    alg_set_demo_bin(face_detect_main face)
    target_link_libraries(face_detect_main
        PRIVATE
        face_detect_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(face_landmark_main
        workspace/face/face_landmark_main.cpp
    )
    alg_set_demo_bin(face_landmark_main face)
    target_link_libraries(face_landmark_main
        PRIVATE
        face_detect_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(face_landmark_3d68_main
        workspace/face/face_landmark_3d68_main.cpp
    )
    alg_set_demo_bin(face_landmark_3d68_main face)
    target_link_libraries(face_landmark_3d68_main
        PRIVATE
        face_detect_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(face_recognize_main
        workspace/face/face_recognize_main.cpp
    )
    alg_set_demo_bin(face_recognize_main face)
    target_link_libraries(face_recognize_main
        PRIVATE
        face_detect_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(face_genderage_main
        workspace/face/face_genderage_main.cpp
    )
    alg_set_demo_bin(face_genderage_main face)
    target_link_libraries(face_genderage_main
        PRIVATE
        face_detect_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(face_fairface_main
        workspace/face/face_fairface_main.cpp
    )
    alg_set_demo_bin(face_fairface_main face)
    target_link_libraries(face_fairface_main
        PRIVATE
        face_detect_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(face_fastface_main
        workspace/face/face_fastface_main.cpp
    )
    alg_set_demo_bin(face_fastface_main face)
    target_link_libraries(face_fastface_main
        PRIVATE
        face_detect_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(face_age_gender_retail_main
        workspace/face/face_age_gender_retail_main.cpp
    )
    alg_set_demo_bin(face_age_gender_retail_main face)
    target_link_libraries(face_age_gender_retail_main
        PRIVATE
        face_detect_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(face_mivolo_main
        workspace/face/face_mivolo_main.cpp
    )
    alg_set_demo_bin(face_mivolo_main face)
    target_link_libraries(face_mivolo_main
        PRIVATE
        face_detect_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(face_liveness_main
        workspace/face/face_liveness_main.cpp
    )
    alg_set_demo_bin(face_liveness_main face)
    target_link_libraries(face_liveness_main
        PRIVATE
        face_detect_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(face_attr_main
        workspace/face/face_attr_main.cpp
    )
    alg_set_demo_bin(face_attr_main face)
    target_link_libraries(face_attr_main
        PRIVATE
        face_detect_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    if(ALG_MEDIAPIPE_OFFICIAL AND ALG_MEDIAPIPE_READY)
        add_executable(gesture_recognizer_main
            workspace/mediapipe/gesture_recognizer_main.cpp
        )
        alg_set_demo_bin(gesture_recognizer_main mediapipe)
        set_target_properties(gesture_recognizer_main PROPERTIES
            BUILD_RPATH "${ALG_MEDIAPIPE_LIB_DIR};\$ORIGIN/../../lib"
            INSTALL_RPATH "${ALG_MEDIAPIPE_LIB_DIR};\$ORIGIN/../../lib"
        )
        target_link_libraries(gesture_recognizer_main
            PRIVATE
            gesture_recognizer_api
            OpenMP::OpenMP_CXX
        )
        alg_gesture_use_system_opencv(gesture_recognizer_main)
    endif()

    add_executable(hand_pose_main
        workspace/hand/hand_pose_main.cpp
    )
    alg_set_demo_bin(hand_pose_main hand)
    target_link_libraries(hand_pose_main
        PRIVATE
        hand_pose_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(reid_main
        workspace/reid/reid_main.cpp
    )
    alg_set_demo_bin(reid_main reid)
    target_link_libraries(reid_main
        PRIVATE
        reid_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(person_attr_main
        workspace/person_attr/person_attr_main.cpp
    )
    alg_set_demo_bin(person_attr_main person_attr)
    target_link_libraries(person_attr_main
        PRIVATE
        person_attr_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
    )

    add_executable(paddle_person_attr_main
        workspace/person_attr/paddle_person_attr_main.cpp
    )
    alg_set_demo_bin(paddle_person_attr_main person_attr)
    target_link_libraries(paddle_person_attr_main
        PRIVATE
        person_attr_api
        ${OpenCV_LIBRARIES}
        ncnn
        OpenMP::OpenMP_CXX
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
        ${NCNN_ROOT}/lib/*.a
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
        ${NCNN_ROOT}/lib/*.a
        ${OUTPUT_DIR_PEOPLE_COUNTING}
    )
endif()

set(OUTPUT_DIR_FACE_DETECT ${CMAKE_BINARY_DIR}/output_face_detect_${ALG_OUTPUT_SUFFIX})
file(MAKE_DIRECTORY ${OUTPUT_DIR_FACE_DETECT})

add_custom_command(TARGET face_detect_api POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:face_detect_api> ${OUTPUT_DIR_FACE_DETECT}
)

if(BUILD_FOR_ANDROID)
    add_custom_command(TARGET face_detect_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib/*.a
        ${OUTPUT_DIR_FACE_DETECT}
    )
    add_custom_command(TARGET face_detect_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv-mobile-4.11.0-android/sdk/native/staticlibs/armeabi-v7a/*.a
        ${OUTPUT_DIR_FACE_DETECT}
    )
else()
    add_custom_command(TARGET face_detect_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${NCNN_ROOT}/lib/*.a
        ${OUTPUT_DIR_FACE_DETECT}
    )
endif()

set(OUTPUT_DIR_GESTURE_RECOGNIZER ${CMAKE_BINARY_DIR}/output_gesture_recognizer_${ALG_OUTPUT_SUFFIX})
file(MAKE_DIRECTORY ${OUTPUT_DIR_GESTURE_RECOGNIZER})

if(ALG_MEDIAPIPE_OFFICIAL AND ALG_MEDIAPIPE_READY)
    add_custom_command(TARGET gesture_recognizer_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:gesture_recognizer_api> ${OUTPUT_DIR_GESTURE_RECOGNIZER}
    )
    add_custom_command(TARGET gesture_recognizer_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${ALG_MEDIAPIPE_SO}
        ${OUTPUT_DIR_GESTURE_RECOGNIZER}
    )
endif()

set(OUTPUT_DIR_HAND_POSE ${CMAKE_BINARY_DIR}/output_hand_pose_${ALG_OUTPUT_SUFFIX})
file(MAKE_DIRECTORY ${OUTPUT_DIR_HAND_POSE})

set(OUTPUT_DIR_REID ${CMAKE_BINARY_DIR}/output_reid_${ALG_OUTPUT_SUFFIX})
file(MAKE_DIRECTORY ${OUTPUT_DIR_REID})

add_custom_command(TARGET reid_api POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:reid_api> ${OUTPUT_DIR_REID}
)

if(BUILD_FOR_ANDROID)
    add_custom_command(TARGET reid_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib/*.a
        ${OUTPUT_DIR_REID}
    )
    add_custom_command(TARGET reid_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv-mobile-4.11.0-android/sdk/native/staticlibs/armeabi-v7a/*.a
        ${OUTPUT_DIR_REID}
    )
else()
    add_custom_command(TARGET reid_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${NCNN_ROOT}/lib/*.a
        ${OUTPUT_DIR_REID}
    )
endif()

add_custom_command(TARGET hand_pose_api POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:hand_pose_api> ${OUTPUT_DIR_HAND_POSE}
)

if(BUILD_FOR_ANDROID)
    add_custom_command(TARGET hand_pose_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/ncnn-20250503-android-vulkan/armeabi-v7a/lib/*.a
        ${OUTPUT_DIR_HAND_POSE}
    )
    add_custom_command(TARGET hand_pose_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv-mobile-4.11.0-android/sdk/native/staticlibs/armeabi-v7a/*.a
        ${OUTPUT_DIR_HAND_POSE}
    )
else()
    add_custom_command(TARGET hand_pose_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${NCNN_ROOT}/lib/*.a
        ${OUTPUT_DIR_HAND_POSE}
    )
endif()

set(OUTPUT_DIR_RTMO_MNN ${CMAKE_BINARY_DIR}/output_rtmo_mnn_${ALG_OUTPUT_SUFFIX})
file(MAKE_DIRECTORY ${OUTPUT_DIR_RTMO_MNN})

if(BUILD_FOR_ANDROID AND ALG_RTMO_MNN AND ALG_RTMO_MNN_READY)
    add_custom_command(TARGET rtmo_mnn_api POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:rtmo_mnn_api> ${OUTPUT_DIR_RTMO_MNN}
    )
    foreach(_mnn_lib IN LISTS ALG_RTMO_MNN_LINK_LIBS)
        if(_mnn_lib MATCHES "\\.so$")
            add_custom_command(TARGET rtmo_mnn_api POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_mnn_lib} ${OUTPUT_DIR_RTMO_MNN}
            )
        endif()
    endforeach()
endif()
# 可选：拷贝 demo、demo_api 可执行文件
# add_custom_command(TARGET demo POST_BUILD
#     COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:demo> ${OUTPUT_DIR}
# )
# add_custom_command(TARGET demo_api POST_BUILD
#     COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:demo_api> ${OUTPUT_DIR}
# )
