// Fuses adjacent, compatible offloaded tasks of a kernel into single tasks.
//
// Runs in `compile_to_offloads` (after `offload` + `full_simplify`
// "simplify_III"), i.e. while every OffloadedStmt is still a sibling in the
// top-level block and before the LLVM codegen splits the block into per-task
// units - so the fusion is visible to all backends. Legality is decided by
// `irpass::analysis::can_fuse_offloaded_tasks` (see
// quadrants/analysis/fusion_legality.cpp); this file only performs the
// mechanical merge.

#include "quadrants/ir/ir.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/transforms.h"
#include "quadrants/ir/analysis.h"
#include "quadrants/analysis/fusion_legality.h"
#include "quadrants/program/compile_config.h"

namespace quadrants::lang {

namespace {

// Moves |b|'s body into |a| and fixes up everything that referenced |b|.
// Callers must have established legality via can_fuse_offloaded_tasks.
void merge_task_into(OffloadedStmt *a, OffloadedStmt *b) {
  // Retarget the loop indices of |b|'s body to |a|. Legal because the two
  // range_for tasks have identical constant bounds (checked by the legality
  // analysis); serial tasks have no loop indices.
  auto loop_indices = irpass::analysis::gather_statements(b->body.get(), [b](Stmt *s) {
    auto *idx = s->cast<LoopIndexStmt>();
    return idx != nullptr && idx->loop == b;
  });
  for (auto *s : loop_indices) {
    s->as<LoopIndexStmt>()->loop = a;
  }
  // Union the access flags that may already be set (block_local/mesh_local
  // come from flag_access, which runs before this pass). read_only is
  // computed later by detect_read_only, so it cannot exist yet.
  for (auto flag : {SNodeAccessFlag::block_local, SNodeAccessFlag::mesh_local}) {
    for (auto *snode : b->mem_access_opt.get_snodes_with_flag(flag)) {
      a->mem_access_opt.add_flag(snode, flag);
    }
  }
  for (auto &s : b->body->statements) {
    a->body->insert(std::move(s));
  }
  b->body->statements.clear();
  if (!b->loop_name.empty()) {
    a->loop_name = a->loop_name.empty() ? b->loop_name : a->loop_name + "_fused_" + b->loop_name;
  }
}

}  // namespace

namespace irpass {

void fuse_offloaded_kernels(IRNode *root, const CompileConfig &config) {
  auto *block = dynamic_cast<Block *>(root);
  if (block == nullptr) {
    return;
  }
  bool modified = false;
  // Greedily merge adjacent task pairs; after merging b into a, retry a with
  // the next sibling so chains of compatible tasks collapse into one.
  std::size_t i = 0;
  while (i + 1 < block->statements.size()) {
    auto *a = block->statements[i]->cast<OffloadedStmt>();
    auto *b = block->statements[i + 1]->cast<OffloadedStmt>();
    if (a != nullptr && b != nullptr && analysis::can_fuse_offloaded_tasks(a, b)) {
      merge_task_into(a, b);
      block->erase(b);
      modified = true;
    } else {
      i++;
    }
  }
  if (modified) {
    type_check(root, config);
  }
}

}  // namespace irpass

}  // namespace quadrants::lang
