#include "quadrants/rhi/musa/musa_driver.h"

#include "quadrants/common/dynamic_loader.h"
#include "quadrants/util/environ_config.h"

namespace quadrants::lang {

namespace {

std::string get_lib_name_linux(const std::string &lib_name, int version) {
  return "lib" + lib_name + ".so." + std::to_string(version);
}

std::string get_lib_name_windows(const std::string &lib_name, const std::string &win_arch_name, int version) {
  return lib_name + win_arch_name + std::to_string(version) + ".dll";
}

}  // namespace

std::string get_musa_error_message(uint32 err) {
  const char *err_name_ptr = nullptr;
  const char *err_string_ptr = nullptr;
  MUSADriver::get_instance_without_context().get_error_name(err, &err_name_ptr);
  MUSADriver::get_instance_without_context().get_error_string(err, &err_string_ptr);
  if (err_name_ptr == nullptr)
    err_name_ptr = "<unknown>";
  if (err_string_ptr == nullptr)
    err_string_ptr = "<unknown>";
  return fmt::format("MUSA Error {}: {}", err_name_ptr, err_string_ptr);
}

MUSADriverBase::MUSADriverBase() {
  disabled_by_env_ = (get_environ_config("QD_ENABLE_MUSA", 1) == 0);
  if (disabled_by_env_) {
    QD_TRACE("MUSA driver disabled by environment variable \"QD_ENABLE_MUSA\".");
  }
}

bool MUSADriverBase::load_lib(std::string lib_linux, std::string lib_windows) {
#if defined(QD_PLATFORM_LINUX)
  auto lib_name = lib_linux;
#elif defined(QD_PLATFORM_WINDOWS)
  auto lib_name = lib_windows;
#else
  static_assert(false, "Quadrants MUSA driver supports only Windows and Linux.");
#endif

  loader_ = std::make_unique<DynamicLoader>(lib_name);
  if (!loader_->loaded()) {
    QD_WARN("{} lib not found.", lib_name);
    return false;
  } else {
    QD_TRACE("{} loaded!", lib_name);
    return true;
  }
}

bool MUSADriverBase::check_lib_loaded(std::string lib_linux, std::string lib_windows) {
#if defined(QD_PLATFORM_LINUX)
  auto lib_name = lib_linux;
#elif defined(QD_PLATFORM_WINDOWS)
  auto lib_name = lib_windows;
#else
  static_assert(false, "Quadrants MUSA driver supports only Windows and Linux.");
#endif

  return DynamicLoader::check_lib_loaded(lib_name);
}

bool MUSADriverBase::try_load_lib_any_version(const std::string &lib_name,
                                              const std::string &win_arch_name,
                                              const std::vector<int> &versions_to_try) {
  // Prefer a library that is already loaded in the process.
  for (auto version : versions_to_try) {
    std::string lib_name_linux = get_lib_name_linux(lib_name, version);
    std::string lib_name_windows = get_lib_name_windows(lib_name, win_arch_name, version);
    if (check_lib_loaded(lib_name_linux, lib_name_windows)) {
      load_lib(lib_name_linux, lib_name_windows);
      return true;
    }
  }

  // Otherwise try to load any requested version.
#if defined(QD_PLATFORM_WINDOWS)
  for (auto version : versions_to_try) {
    loader_ = std::make_unique<DynamicLoader>(get_lib_name_windows(lib_name, win_arch_name, version));
    if (loader_->loaded()) {
      return true;
    }
  }
#else
  for (auto version : versions_to_try) {
    loader_ = std::make_unique<DynamicLoader>(get_lib_name_linux(lib_name, version));
    if (loader_->loaded()) {
      return true;
    }
  }
  loader_ = std::make_unique<DynamicLoader>("lib" + lib_name + ".so");
  if (loader_->loaded()) {
    return true;
  }
#endif
  return false;
}

bool MUSADriver::detected() {
  return !disabled_by_env_ && musa_version_valid_ && loader_->loaded();
}

MUSADriver::MUSADriver() {
  if (!load_lib("libmusa.so", "musa.dll"))
    return;

  loader_->load_function("muGetErrorName", get_error_name);
  loader_->load_function("muGetErrorString", get_error_string);
  loader_->load_function("muDriverGetVersion", driver_get_version);

  int version = 0;
  driver_get_version(&version);
  QD_TRACE("MUSA driver API (v{}.{}) loaded.", version / 1000, version % 1000 / 10);

  // MUSA versions should be >= 2.0 (arbitrary sanity floor; adjust as needed).
  if (version < 2000) {
    QD_WARN("The Quadrants MUSA backend requires at least MUSA 2.0, got v{}.{}", version / 1000,
            version % 1000 / 10);
    return;
  }

  musa_version_valid_ = true;
  version_major_ = version / 1000;
  version_minor_ = version % 1000 / 10;

#define PER_MUSA_FUNCTION(name, symbol_name, ...) \
  name.set(loader_->load_function(#symbol_name)); \
  name.set_lock(&lock_);                          \
  name.set_names(#name, #symbol_name);
#include "quadrants/rhi/musa/musa_driver_functions.inc.h"
#undef PER_MUSA_FUNCTION
}

MUSADriver &MUSADriver::get_instance_without_context() {
  static MUSADriver *instance = new MUSADriver();
  return *instance;
}

MUSADriver &MUSADriver::get_instance() {
  return get_instance_without_context();
}

void MUSADriver::malloc_async(void **dev_ptr, size_t size, MUstream stream) {
  // TODO: implement memory-pool detection analogous to CUDA once MUSA mempool
  // APIs are confirmed.
  malloc(dev_ptr, size);
}

void MUSADriver::mem_free_async(void *ptr, MUstream stream) {
  // TODO: implement async free once MUSA mempool APIs are confirmed.
  mem_free(ptr);
}

}  // namespace quadrants::lang
