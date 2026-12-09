# ./quadrants/codegen/musa/CMakeLists.txt

add_library(musa_codegen)
target_sources(musa_codegen
  PRIVATE
    codegen_musa.cpp
)

target_include_directories(musa_codegen
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/external/eigen
    ${LLVM_INCLUDE_DIRS}
)

target_link_libraries(musa_codegen PRIVATE quadrants_util)
target_link_libraries(musa_codegen PRIVATE musa_runtime)
