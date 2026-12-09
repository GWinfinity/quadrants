#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "quadrants/codegen/llvm/compiled_kernel_data.h"
#include "quadrants/runtime/llvm/llvm_runtime_executor.h"

namespace quadrants::lang {
namespace musa {

// Stub graph manager for the MUSA backend. MUSA graph capture is not yet
// implemented; all graph launches fall back to the normal launch path.
class GraphManager {
 public:
  bool try_launch(int launch_id,
                  LaunchContextBuilder &ctx,
                  JITModule *musa_module,
                  const std::vector<std::pair<int, Callable::Parameter>> &parameters,
                  const std::vector<OffloadedTask> &offloaded_tasks,
                  LlvmRuntimeExecutor *executor) {
    return false;
  }

  void mark_not_used() {
    used_on_last_call_ = false;
  }

  std::size_t cache_size() const {
    return 0;
  }

  bool used_on_last_call() const {
    return false;
  }

  std::size_t num_nodes_on_last_call() const {
    return 0;
  }

  std::size_t total_builds() const {
    return 0;
  }

  std::size_t num_checkpoints_on_last_call() const {
    return 0;
  }

  int last_yield_cp_id_on_last_call() const {
    return -1;
  }

 private:
  bool used_on_last_call_{false};
};

}  // namespace musa
}  // namespace quadrants::lang
