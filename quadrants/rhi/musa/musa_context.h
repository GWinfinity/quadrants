#pragma once

#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "quadrants/program/kernel_profiler.h"
#include "quadrants/rhi/musa/musa_driver.h"

namespace quadrants::lang {

class MUSAContext {
 private:
  void *device_{nullptr};
  void *context_{nullptr};
  int dev_count_{0};
  int compute_capability_{0};
  std::string mcpu_;
  std::mutex lock_;
  KernelProfilerBase *profiler_{nullptr};
  MUSADriver &driver_;
  int max_shared_memory_bytes_{0};
  bool debug_{false};
  bool supports_pageable_memory_access_{false};
  bool uses_host_page_tables_{false};
  static thread_local void *stream_;
  std::vector<void *> stream_pool_;

 public:
  MUSAContext();

  std::size_t get_total_memory();
  std::size_t get_free_memory();
  std::string get_device_name();

  bool detected() const {
    return dev_count_ != 0;
  }

  void launch(void *func,
              const std::string &task_name,
              std::vector<void *> arg_pointers,
              std::vector<int> arg_sizes,
              unsigned grid_dim,
              unsigned block_dim,
              std::size_t dynamic_shared_mem_bytes);

  void set_profiler(KernelProfilerBase *profiler) {
    profiler_ = profiler;
  }

  void set_debug(bool debug) {
    debug_ = debug;
  }

  std::string get_mcpu() const {
    return mcpu_;
  }

  void *get_context() {
    return context_;
  }

  void make_current() {
    driver_.context_set_current(context_);
  }

  int get_compute_capability() const {
    return compute_capability_;
  }

  int get_max_shared_memory_bytes() const {
    return max_shared_memory_bytes_;
  }

  bool supports_pageable_memory_access() const {
    return supports_pageable_memory_access_;
  }

  bool uses_host_page_tables() const {
    return uses_host_page_tables_;
  }

  ~MUSAContext();

  class ContextGuard {
   private:
    void *old_ctx_;
    void *new_ctx_;

   public:
    explicit ContextGuard(MUSAContext *new_ctx) : old_ctx_(nullptr), new_ctx_(new_ctx->context_) {
      MUSADriver::get_instance().context_get_current(&old_ctx_);
      if (old_ctx_ != new_ctx_)
        new_ctx->make_current();
    }

    ~ContextGuard() {
      if (old_ctx_ != new_ctx_) {
        MUSADriver::get_instance().context_set_current(old_ctx_);
      }
    }
  };

  ContextGuard get_guard() {
    return ContextGuard(this);
  }

  std::unique_lock<std::mutex> get_lock_guard() {
    return std::unique_lock<std::mutex>(lock_);
  }

  static MUSAContext &get_instance();

  void set_stream(void *stream) {
    stream_ = stream;
  }

  void *get_stream() const {
    return stream_;
  }

  void *acquire_stream() {
    std::lock_guard<std::mutex> _(lock_);
    if (!stream_pool_.empty()) {
      auto s = stream_pool_.back();
      stream_pool_.pop_back();
      return s;
    }
    void *s = nullptr;
    MUSADriver::get_instance().stream_create(&s, MU_STREAM_NON_BLOCKING);
    return s;
  }

  void release_stream(void *s) {
    std::lock_guard<std::mutex> _(lock_);
    stream_pool_.push_back(s);
  }
};

}  // namespace quadrants::lang
