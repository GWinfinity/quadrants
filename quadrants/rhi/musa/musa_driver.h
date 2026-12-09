#pragma once

#include <mutex>

#include "quadrants/common/dynamic_loader.h"
#include "quadrants/common/core.h"
#include "quadrants/rhi/musa/musa_types.h"

namespace quadrants::lang {

std::string get_musa_error_message(uint32 err);

template <typename... Args>
class MUSADriverFunction {
 public:
  MUSADriverFunction() {
    function_ = nullptr;
  }

  void set(void *func_ptr) {
    function_ = (func_type *)func_ptr;
  }

  uint32 call(Args... args) {
    QD_ASSERT(function_ != nullptr);
    QD_ASSERT(driver_lock_ != nullptr);
    std::lock_guard<std::mutex> _(*driver_lock_);
    return (uint32)function_(args...);
  }

  void set_names(const std::string &name, const std::string &symbol_name) {
    name_ = name;
    symbol_name_ = symbol_name;
  }

  void set_lock(std::mutex *lock) {
    driver_lock_ = lock;
  }

  std::string get_error_message(uint32 err) {
    return get_musa_error_message(err) + fmt::format(" while calling {} ({})", name_, symbol_name_);
  }

  uint32 call_with_warning(Args... args) {
    auto err = call(args...);
    QD_WARN_IF(err, "{}", get_error_message(err));
    return err;
  }

  void operator()(Args... args) {
    auto err = call(args...);
    QD_ERROR_IF(err, get_error_message(err));
  }

 private:
  using func_type = uint32_t(Args...);

  func_type *function_{nullptr};
  std::string name_, symbol_name_;
  std::mutex *driver_lock_{nullptr};
};

class MUSADriverBase {
 public:
  ~MUSADriverBase() = default;

 protected:
  std::unique_ptr<DynamicLoader> loader_;
  MUSADriverBase();

  bool load_lib(std::string lib_linux, std::string lib_windows);
  bool check_lib_loaded(std::string lib_linux, std::string lib_windows);
  bool try_load_lib_any_version(const std::string &lib_name,
                                const std::string &win_arch_name,
                                const std::vector<int> &versions_to_try);

  bool disabled_by_env_{false};
};

class MUSADriver : protected MUSADriverBase {
 public:
#define PER_MUSA_FUNCTION(name, symbol_name, ...) MUSADriverFunction<__VA_ARGS__> name;
#include "quadrants/rhi/musa/musa_driver_functions.inc.h"
#undef PER_MUSA_FUNCTION

  void (*get_error_name)(uint32, const char **);
  void (*get_error_string)(uint32, const char **);
  void (*driver_get_version)(int *);

  void malloc_async(void **ptr, size_t size, MUstream stream);
  void mem_free_async(void *ptr, MUstream stream);

  bool detected();

  static MUSADriver &get_instance();
  static MUSADriver &get_instance_without_context();

  int get_version_major() {
    return version_major_;
  }

  int get_version_minor() {
    return version_minor_;
  }

 private:
  MUSADriver();

  std::mutex lock_;

  bool musa_version_valid_{false};

  int version_major_{0};
  int version_minor_{0};
};

}  // namespace quadrants::lang
