// Cache for compiled MUSA kernels (PTX or native binary).
#pragma once

#include <ctime>
#include <optional>
#include <string>
#include <memory>
#include <unordered_map>

#include "quadrants/util/ir_keyed_cache.h"

namespace quadrants::lang {

enum MusaCacheMode { MusaMemCache, MusaMemAndDiskCache };

struct MusaBinaryMetadata {
  std::string cache_key;
  std::size_t size{0};
  std::time_t created_at{0};
  std::time_t last_used_at{0};
  MusaCacheMode cache_mode{MusaMemCache};

  QD_IO_DEF(cache_key, size, created_at, last_used_at);
};

struct WrappedMusaBinary {
  struct MusaBinaryMetadata metadata;
  std::optional<std::string> binary;

  QD_IO_DEF(metadata);
};

struct MusaBinaryCacheAllData {
  using Version = std::uint16_t[3];
  Version version{};
  std::size_t size{0};
  std::unordered_map<std::string, WrappedMusaBinary> dataWrapperByCacheKey;

  using DataWrapper = WrappedMusaBinary;

  QD_IO_DEF(version, size, dataWrapperByCacheKey);
};

class MusaBinaryCache final {
 public:
  static constexpr char kMetadataFilename[] = "musabinarycache.qdb";
  static constexpr char kCacheFilenameFormat[] = "{}.musa";
  static constexpr char kMetadataLockName[] = "musabinarycache.lock";

  struct Config {
    std::string offline_cache_path;
  };

  explicit MusaBinaryCache(const Config init_params, const CompileConfig &compile_config, int compute_capability);

  void dump();
  void clean_offline_cache(ir_keyed_cache::CleanCachePolicy policy, int max_bytes, double cleaning_factor) const;
  void store_binary(const std::string &cache_key, const std::string &binary);
  std::optional<std::string> load_binary(const std::string &cache_key);
  std::string make_cache_key(const std::string &llvm_ir, bool use_fast_math) const;

 private:
  std::string make_filename(const std::string &kernel_key) const;
  static MusaCacheMode get_cache_mode(const CompileConfig &compile_config);
  std::optional<std::string> try_load_cached(const std::string &cache_key, MusaCacheMode cache_mode);
  std::optional<std::string> load_data_from_disk(const std::string &cache_key);

  const Config config_;
  const CompileConfig &compile_config_;
  const int compute_capability_;

  std::unordered_map<std::string, WrappedMusaBinary> wrapped_by_key_;
  MusaBinaryCacheAllData cached_all_data_;
  std::vector<WrappedMusaBinary *> updated_data_;
  const std::string cache_dir_;
};

}  // namespace quadrants::lang
