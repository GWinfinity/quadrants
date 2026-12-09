# ./quadrants/rhi/musa/CMakeLists.txt

add_library(musa_rhi)
target_sources(musa_rhi
  PRIVATE
    musa_driver.cpp
    musa_context.cpp
    musa_device.cpp
)

target_include_directories(musa_rhi
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/external/spdlog/include
)

target_link_libraries(musa_rhi PUBLIC common_rhi)
