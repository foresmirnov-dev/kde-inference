# SPDX-FileCopyrightText: 2026 kde-inference contributors
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.22)
project(kde-inference VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)

find_package(Qt6 REQUIRED COMPONENTS Core DBus)
find_package(PkgConfig QUIET)

set(KDE_INFERENCE_PLUGIN_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/kde-inference/plugins")

# 1. Core vendor-neutral shared library (links ONLY Qt6 + libdl — zero ML vendor lock-in!)
add_library(kde-inference SHARED
    include/kde_inference/types.h
    include/kde_inference/backend_plugin.h
    include/kde_inference/plugin_c_abi.h
    include/kde_inference/engine.h
    src/engine.cpp
    src/broker_lease.cpp
)
add_library(KdeInference::KdeInference ALIAS kde-inference)

set_target_properties(kde-inference PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    EXPORT_NAME KdeInference
)
target_include_directories(kde-inference PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_definitions(kde-inference PRIVATE
    KDE_INFERENCE_INSTALL_PLUGIN_DIR="${CMAKE_INSTALL_FULL_LIBDIR}/kde-inference/plugins"
)
target_link_libraries(kde-inference PUBLIC Qt6::Core Qt6::DBus PRIVATE ${CMAKE_DL_LIBS})
target_compile_options(kde-inference PRIVATE -Wall -Wextra -Wpedantic)

# 2. Optional dynamic backend plugin: OpenVINO (Intel NPU / Intel Arc GPU / CPU)
find_package(OpenVINO QUIET COMPONENTS Runtime)
if(OpenVINO_FOUND)
    message(STATUS "kde-inference: building OpenVINO backend plugin (Intel NPU/GPU/CPU)")
    add_library(kde_inference_openvino MODULE plugins/openvino/openvino_backend.cpp)
    set_target_properties(kde_inference_openvino PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/plugins"
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    target_include_directories(kde_inference_openvino PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(kde_inference_openvino PRIVATE openvino::runtime)
    target_compile_options(kde_inference_openvino PRIVATE -Wall -Wextra -Wpedantic)
    install(TARGETS kde_inference_openvino LIBRARY DESTINATION ${KDE_INFERENCE_PLUGIN_INSTALL_DIR})
endif()

# 3. Optional dynamic backend plugin: ONNX Runtime (CUDA / ROCm-MIGraphX / WebGPU-Vulkan / OpenVINO EP / XNNPACK / CPU)
set(KDE_INFERENCE_HAS_ORT FALSE)
if(PkgConfig_FOUND)
    pkg_check_modules(ONNXRUNTIME QUIET IMPORTED_TARGET libonnxruntime)
    if(ONNXRUNTIME_FOUND)
        # Official Microsoft ORT tarballs ship a .pc file with hardcoded prefix=/usr/local;
        # validate that every reported include directory actually exists before trusting PkgConfig.
        set(_ort_pc_valid TRUE)
        foreach(_inc IN LISTS ONNXRUNTIME_INCLUDE_DIRS)
            if(NOT EXISTS "${_inc}")
                set(_ort_pc_valid FALSE)
            endif()
        endforeach()
        if(_ort_pc_valid)
            set(KDE_INFERENCE_HAS_ORT TRUE)
            set(KDE_INFERENCE_ORT_TARGET PkgConfig::ONNXRUNTIME)
        endif()
    endif()
endif()
if(NOT KDE_INFERENCE_HAS_ORT)
    find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime onnxruntime/core/session)
    find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime)
    if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
        add_library(KdeInference_ORT_Imported UNKNOWN IMPORTED)
        set_target_properties(KdeInference_ORT_Imported PROPERTIES
            IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}"
        )
        set(KDE_INFERENCE_HAS_ORT TRUE)
        set(KDE_INFERENCE_ORT_TARGET KdeInference_ORT_Imported)
    endif()
endif()
if(KDE_INFERENCE_HAS_ORT)
    message(STATUS "kde-inference: building ONNX Runtime backend plugin (cross-vendor CUDA/ROCm/WebGPU-Vulkan/XNNPACK/CPU)")
    add_library(kde_inference_ort MODULE plugins/onnxruntime/ort_backend.cpp)
    set_target_properties(kde_inference_ort PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/plugins"
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    target_include_directories(kde_inference_ort PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(kde_inference_ort PRIVATE ${KDE_INFERENCE_ORT_TARGET})
    target_compile_options(kde_inference_ort PRIVATE -Wall -Wextra -Wpedantic)
    install(TARGETS kde_inference_ort LIBRARY DESTINATION ${KDE_INFERENCE_PLUGIN_INSTALL_DIR})
endif()

if(NOT OpenVINO_FOUND AND NOT KDE_INFERENCE_HAS_ORT)
    message(WARNING "kde-inference: neither OpenVINO nor ONNX Runtime was found — building core library with 0 backend plugins! Install openvino or onnxruntime development packages.")
endif()

# 4. CLI diagnostics and cross-backend benchmark tool
add_executable(kde-inferctl tools/kde_inferctl.cpp)
set_target_properties(kde-inferctl PROPERTIES INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
target_link_libraries(kde-inferctl PRIVATE kde-inference)
target_compile_options(kde-inferctl PRIVATE -Wall -Wextra -Wpedantic)

install(TARGETS kde-inference EXPORT KdeInferenceTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(TARGETS kde-inferctl RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/kde_inference DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

configure_package_config_file(
    cmake/KdeInferenceConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/KdeInferenceConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/KdeInference
)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/KdeInferenceConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(EXPORT KdeInferenceTargets
    FILE KdeInferenceTargets.cmake
    NAMESPACE KdeInference::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/KdeInference
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/KdeInferenceConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/KdeInferenceConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/KdeInference
)

if(BUILD_TESTING)
    find_package(Qt6 REQUIRED COMPONENTS Test)
    add_executable(test_kde_inference tests/test_kde_inference.cpp)
    target_link_libraries(test_kde_inference PRIVATE kde-inference Qt6::Test)
    target_compile_options(test_kde_inference PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_kde_inference COMMAND test_kde_inference)
    set_tests_properties(test_kde_inference PROPERTIES
        ENVIRONMENT "KDE_INFERENCE_PLUGIN_DIR=${CMAKE_CURRENT_BINARY_DIR}/plugins"
    )

    # Pure C11 ABI contract test (compiled strictly as C11 with zero C++/Qt headers)
    add_executable(test_c_abi tests/test_c_abi.c)
    set_target_properties(test_c_abi PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
        AUTOMOC OFF
    )
    target_include_directories(test_c_abi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_c_abi PRIVATE ${CMAKE_DL_LIBS})
    target_compile_options(test_c_abi PRIVATE -Wall -Wextra -Werror -Wpedantic)
    add_test(NAME test_c_abi COMMAND test_c_abi "${CMAKE_CURRENT_BINARY_DIR}/plugins")
endif()
