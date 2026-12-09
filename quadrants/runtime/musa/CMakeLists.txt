# ./quadrants/runtime/musa/CMakeLists.txt

add_library(musa_runtime)
target_sources(musa_runtime
  PRIVATE
    graph_manager.cpp
    musa_utils.cpp
    jit_musa.cpp
    kernel_launcher.cpp
    binary_cache.cpp
)

target_link_libraries(musa_runtime PUBLIC musa_rhi)

target_include_directories(musa_runtime
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/external/eigen
    ${PROJECT_SOURCE_DIR}/external/PicoSHA2
    ${PROJECT_SOURCE_DIR}/external/spdlog/include
    ${LLVM_INCLUDE_DIRS}
)
