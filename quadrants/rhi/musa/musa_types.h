#pragma once

#include <cstdint>
#include <cstddef>

namespace quadrants::lang {

// MUSA driver type aliases. These mirror the CUDA driver ABI at the type level
// so that the Quadrants MUSA backend can reuse the same call patterns.

using MUresult = uint32_t;
using MUdevice = int;
using MUcontext = void *;
using MUmodule = void *;
using MUfunction = void *;
using MUstream = void *;
using MUevent = void *;
using MUdeviceptr = void *;

// Error codes
constexpr MUresult MU_SUCCESS = 0;

// Limits / attributes
constexpr uint32_t MU_LIMIT_STACK_SIZE = 0;
constexpr uint32_t MU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X = 2;
constexpr uint32_t MU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;
constexpr uint32_t MU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13;
constexpr uint32_t MU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97;
constexpr uint32_t MU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR = 106;
constexpr uint32_t MU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr uint32_t MU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;
constexpr uint32_t MU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED = 115;
constexpr uint32_t MU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS = 88;
constexpr uint32_t MU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 100;

// Stream flags
constexpr uint32_t MU_STREAM_DEFAULT = 0x0;
constexpr uint32_t MU_STREAM_NON_BLOCKING = 0x1;

// Pointer attribute
constexpr uint32_t MU_POINTER_ATTRIBUTE_MEMORY_TYPE = 2;
constexpr uint32_t MU_MEMORYTYPE_DEVICE = 2;

// JIT options
constexpr uint32_t MU_JIT_MAX_REGISTERS = 0;

}  // namespace quadrants::lang
