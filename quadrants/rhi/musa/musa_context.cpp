#define QD_RUNTIME_HOST
#include "quadrants/rhi/musa/musa_context.h"

#include <cmath>

#include <spdlog/fmt/fmt.h>

#include "quadrants/rhi/musa/musa_driver.h"

namespace quadrants::lang {

thread_local void *MUSAContext::stream_ = nullptr;

MUSAContext::MUSAContext() : profiler_(nullptr), driver_(MUSADriver::get_instance_without_context()) {
  dev_count_ = 0;
  driver_.init(0);
  driver_.device_get_count(&dev_count_);
  if (dev_count_ == 0) {
    QD_WARN("No MUSA device detected.");
    return;
  }

  driver_.device_get(&device_, 0);

  char name[128];
  driver_.device_get_name(name, 128, device_);
  QD_TRACE("Using MUSA device [id=0]: {}", name);

  int cc_major = 0, cc_minor = 0;
  driver_.device_get_attribute(&cc_major, MU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_);
  driver_.device_get_attribute(&cc_minor, MU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_);

  QD_TRACE("MUSA Device Compute Capability: {}.{}", cc_major, cc_minor);

  // TODO: verify whether MUSA supports primary-context retention.
  driver_.primary_context_retain(&context_, 0);
  driver_.context_set_current(context_);

  const auto GB = std::pow(1024.0, 3.0);
  QD_TRACE("Total memory {:.2f} GB; free memory {:.2f} GB", get_total_memory() / GB, get_free_memory() / GB);

  compute_capability_ = cc_major * 10 + cc_minor;
  driver_.device_get_attribute(&max_shared_memory_bytes_, MU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                               device_);

  int device_supports_pageable_memory_access = 0;
  driver_.device_get_attribute(&device_supports_pageable_memory_access, MU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
                               device_);
  supports_pageable_memory_access_ = device_supports_pageable_memory_access != 0;

  int device_uses_host_page_tables = 0;
  driver_.device_get_attribute(&device_uses_host_page_tables,
                               MU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES, device_);
  uses_host_page_tables_ = device_uses_host_page_tables != 0;

  // The skeleton reuses LLVM's NVPTX target to emit PTX, so the target CPU
  // string must be the CUDA sm_XX format even though the backend is MUSA.
  mcpu_ = fmt::format("sm_{}", compute_capability_);
  QD_TRACE("Emitting MUSA code for {}", mcpu_);
}

std::size_t MUSAContext::get_total_memory() {
  std::size_t ret = 0, _ = 0;
  driver_.mem_get_info(&_, &ret);
  return ret;
}

std::size_t MUSAContext::get_free_memory() {
  std::size_t ret = 0, _ = 0;
  driver_.mem_get_info(&ret, &_);
  return ret;
}

std::string MUSAContext::get_device_name() {
  constexpr uint32_t kMaxNameStringLength = 128;
  char name[kMaxNameStringLength];
  driver_.device_get_name(name, kMaxNameStringLength, device_);
  return std::string(name);
}

void MUSAContext::launch(void *func,
                         const std::string &task_name,
                         std::vector<void *> arg_pointers,
                         std::vector<int> arg_sizes,
                         unsigned grid_dim,
                         unsigned block_dim,
                         std::size_t dynamic_shared_mem_bytes) {
  KernelProfilerBase::TaskHandle task_handle;

  auto context_guard = MUSAContext::get_instance().get_guard();

  if (grid_dim > 0) {
    std::lock_guard<std::mutex> _(lock_);
    if (dynamic_shared_mem_bytes > 0) {
      if (static_cast<int>(dynamic_shared_mem_bytes) > max_shared_memory_bytes_) {
        QD_ERROR(
            "Requested dynamic shared memory size of {} bytes, but the device "
            "supports max capacity of {} bytes.",
            dynamic_shared_mem_bytes, max_shared_memory_bytes_);
      }
      // MUSA may not expose per-function dynamic shared-memory attribute; if it
      // does, the attribute enum value needs to be confirmed.
      // driver_.kernel_set_attribute(func, MU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
      //                              dynamic_shared_mem_bytes);
    }
    driver_.launch_kernel(func, grid_dim, 1, 1, block_dim, 1, 1, dynamic_shared_mem_bytes, stream_,
                          arg_pointers.data(), nullptr);
  }

  if (profiler_)
    profiler_->stop(task_handle);

  if (debug_) {
    driver_.stream_synchronize(stream_);
  }
}

MUSAContext::~MUSAContext() {
  for (auto *s : stream_pool_) {
    driver_.stream_destroy(s);
  }
  stream_pool_.clear();
}

MUSAContext &MUSAContext::get_instance() {
  static auto context = new MUSAContext();
  return *context;
}

}  // namespace quadrants::lang
