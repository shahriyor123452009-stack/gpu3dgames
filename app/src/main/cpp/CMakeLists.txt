cmake_minimum_required(VERSION 3.22.1)
project(wgpuapp C CXX)

if(NOT ANDROID_ABI STREQUAL "arm64-v8a")
    message(FATAL_ERROR "Faqat arm64-v8a qo'llanadi: ${ANDROID_ABI}")
endif()

# wgpu-native (.so va headerlar) rasmiy releasedan yuklanadi
set(WGPU_VERSION v29.0.1.1)
set(WGPU_DIR ${CMAKE_CURRENT_BINARY_DIR}/wgpu)
if(NOT EXISTS ${WGPU_DIR}/lib/libwgpu_native.so)
    file(DOWNLOAD
        https://github.com/gfx-rs/wgpu-native/releases/download/${WGPU_VERSION}/wgpu-android-aarch64-release.zip
        ${CMAKE_CURRENT_BINARY_DIR}/wgpu.zip
        EXPECTED_HASH SHA256=721741f1b05a20c1738166bedf7a5efb2ba4b382da689526d3fc33de22bdd573
        TLS_VERIFY ON)
    file(ARCHIVE_EXTRACT INPUT ${CMAKE_CURRENT_BINARY_DIR}/wgpu.zip DESTINATION ${WGPU_DIR})
endif()

add_library(wgpu_native SHARED IMPORTED)
set_target_properties(wgpu_native PROPERTIES
    IMPORTED_LOCATION ${WGPU_DIR}/lib/libwgpu_native.so
    INTERFACE_INCLUDE_DIRECTORIES ${WGPU_DIR}/include
    IMPORTED_NO_SONAME TRUE)

set(GLUE ${ANDROID_NDK}/sources/android/native_app_glue)
add_library(app_glue STATIC ${GLUE}/android_native_app_glue.c)
target_include_directories(app_glue PUBLIC ${GLUE})

add_library(wgpuapp SHARED main.cpp)
target_compile_features(wgpuapp PRIVATE cxx_std_17)
target_link_libraries(wgpuapp PRIVATE app_glue wgpu_native android log)
target_link_options(wgpuapp PRIVATE -u ANativeActivity_onCreate -Wl,-z,max-page-size=16384)
