// Legality analysis for fusing two adjacent offloaded tasks into one.
//
// See fusion_legality.h for the entry point. The analysis is intentionally
// conservative: whenever it cannot *prove* that a merged task behaves
// identically to the original task pair, it rejects the fusion.

#include "quadrants/analysis/fusion_legality.h"

#include <optional>
#include <utility>
#include <vector>

#include "quadrants/ir/analysis.h"
#include "quadrants/ir/snode.h"

namespace quadrants::lang {

namespace {

// Statements whose presence in a task body forbids fusion entirely:
//  - AD-stack statements: fusing across autodiff machinery is unsafe (the
//    stack push/pop interleaving would change).
//  - WhileControlStmt (continue) / ContinueStmt / ReturnStmt: fusing two
//    bodies would change which statements the control flow applies to.
//  - SNodeOpStmt / ClearListStmt: structural operations interact with the
//    listgen/gc task sequencing produced by the offload pass.
bool is_fusion_blocking_stmt(Stmt *stmt) {
  return stmt->is<AdStackAllocaStmt>() || stmt->is<AdStackLoadTopStmt>() ||
         stmt->is<AdStackLoadTopAdjStmt>() || stmt->is<AdStackPopStmt>() ||
         stmt->is<AdStackPushStmt>() || stmt->is<AdStackAccAdjointStmt>() ||
         stmt->is<WhileControlStmt>() || stmt->is<ContinueStmt>() ||
         stmt->is<ReturnStmt>() || stmt->is<SNodeOpStmt>() ||
         stmt->is<ClearListStmt>();
}

bool has_fusion_blocking_stmt(Block *body) {
  return !irpass::analysis::gather_statements(body, is_fusion_blocking_stmt).empty();
}

// If |expr| is provably an affine function of the loop index of |loop| with
// an exactly known coefficient and constant offset, returns (coeff, offset).
// Anything unrecognized (loads, non-affine arithmetic, other loops' indices,
// runtime values, ...) yields std::nullopt.
std::optional<std::pair<int, int>> affine_loop_index_offset(Stmt *expr, const Stmt *loop) {
  if (auto *idx = expr->cast<LoopIndexStmt>()) {
    if (idx->loop == loop && idx->index == 0) {
      return std::pair{1, 0};
    }
    return std::nullopt;
  }
  if (auto *c = expr->cast<ConstStmt>()) {
    if (c->val.dt->is_primitive(PrimitiveTypeID::i32)) {
      return std::pair{0, c->val.val_int32()};
    }
    return std::nullopt;
  }
  if (auto *bin = expr->cast<BinaryOpStmt>()) {
    auto l = affine_loop_index_offset(bin->lhs, loop);
    auto r = affine_loop_index_offset(bin->rhs, loop);
    if (!l || !r) {
      return std::nullopt;
    }
    switch (bin->op_type) {
      case BinaryOpType::add:
        return std::pair{l->first + r->first, l->second + r->second};
      case BinaryOpType::sub:
        return std::pair{l->first - r->first, l->second - r->second};
      case BinaryOpType::mul:
        if (l->first == 0) {
          return std::pair{r->first * l->second, r->second * l->second};
        }
        if (r->first == 0) {
          return std::pair{l->first * r->second, l->second * r->second};
        }
        return std::nullopt;
      default:
        return std::nullopt;
    }
  }
  // These two statements are value-preserving annotations over their input.
  if (auto *ra = expr->cast<RangeAssumptionStmt>()) {
    return affine_loop_index_offset(ra->base, loop);
  }
  if (auto *lu = expr->cast<LoopUniqueStmt>()) {
    return affine_loop_index_offset(lu->input, loop);
  }
  return std::nullopt;
}

enum class IndexRelation {
  // The two indices provably evaluate to the same value whenever both loops
  // are at the same iteration.
  same_iteration,
  // The two indices provably never evaluate to the same value.
  disjoint,
  // Anything else (including "same value at *different* iterations").
  unknown,
};

IndexRelation relate_indices(Stmt *ia, Stmt *ib, const Stmt *loop_a, const Stmt *loop_b) {
  if (ia == ib) {
    // The same index statement is loop-invariant (it would otherwise belong
    // to one of the two loops), i.e. a shared constant / hoisted value.
    return IndexRelation::same_iteration;
  }
  auto a = affine_loop_index_offset(ia, loop_a);
  auto b = affine_loop_index_offset(ib, loop_b);
  if (!a || !b) {
    return IndexRelation::unknown;
  }
  if (a->first == 0 && b->first == 0) {
    // Two different constants never alias. Two *equal* constants address the
    // same cell in every iteration; fusing would interleave cross-thread
    // accesses to that cell, so stay conservative.
    return a->second != b->second ? IndexRelation::disjoint : IndexRelation::unknown;
  }
  // Nonzero equal coefficient with equal offset: the addresses coincide iff
  // both loops are at the same iteration.
  if (a->first == b->first && a->second == b->second) {
    return IndexRelation::same_iteration;
  }
  return IndexRelation::unknown;
}

// Whether two memory accesses from two loops with identical constant bounds
// can be proven to either never alias, or to only ever touch the same
// address at the same loop iteration. Body-concatenation fusion preserves
// both cases (same-iteration accesses keep their per-thread program order).
bool access_pair_fusable(Stmt *pa, Stmt *pb, const OffloadedStmt *a, const OffloadedStmt *b) {
  if (irpass::analysis::alias_analysis(pa, pb) == AliasResult::different) {
    return true;
  }
  if (pa->is<GlobalTemporaryStmt>() && pb->is<GlobalTemporaryStmt>()) {
    // Same global-tmps offset: same address at the same iteration, and the
    // per-thread ordering of the fused body matches the original task order.
    // (A loop-varying value stored at one tmp address would be racy in the
    // unfused program already.)
    return true;
  }
  const std::vector<Stmt *> *indices_a = nullptr;
  const std::vector<Stmt *> *indices_b = nullptr;
  if (auto *ga = pa->cast<GlobalPtrStmt>()) {
    auto *gb = pb->cast<GlobalPtrStmt>();
    if (!gb || ga->snode != gb->snode) {
      return false;
    }
    indices_a = &ga->indices;
    indices_b = &gb->indices;
  } else if (auto *ea = pa->cast<ExternalPtrStmt>()) {
    auto *eb = pb->cast<ExternalPtrStmt>();
    if (!eb) {
      return false;
    }
    auto *base_a = ea->base_ptr->cast<ArgLoadStmt>();
    auto *base_b = eb->base_ptr->cast<ArgLoadStmt>();
    if (!base_a || !base_b || base_a->arg_id != base_b->arg_id || ea->is_grad != eb->is_grad) {
      return false;
    }
    indices_a = &ea->indices;
    indices_b = &eb->indices;
  } else {
    // Unknown pointer kind (GetChStmt-based bit-struct access, lowered
    // access, ...): cannot reason about it, reject.
    return false;
  }
  QD_ASSERT(indices_a->size() == indices_b->size());
  for (int d = 0; d < (int)indices_a->size(); d++) {
    if (relate_indices((*indices_a)[d], (*indices_b)[d], a, b) == IndexRelation::unknown) {
      return false;
    }
  }
  return true;
}

struct TaskAccesses {
  std::vector<Stmt *> load_ptrs;
  std::vector<Stmt *> store_ptrs;
  // A load/store/atomic through a pointer kind this analysis does not
  // understand (e.g. GetChStmt into a bit-struct SNode).
  bool has_unknown_access{false};
  // A GlobalPtrStmt that may activate a non-dense SNode: activation order
  // across tasks is observable (listgen/gc), so forbid fusion.
  bool has_activation{false};
};

TaskAccesses gather_task_accesses(Block *body) {
  TaskAccesses acc;
  auto stmts = irpass::analysis::gather_statements(body, [](Stmt *s) {
    return s->is<GlobalLoadStmt>() || s->is<GlobalStoreStmt>() || s->is<AtomicOpStmt>();
  });
  for (auto *s : stmts) {
    Stmt *ptr = nullptr;
    if (auto *load = s->cast<GlobalLoadStmt>()) {
      ptr = load->src;
      acc.load_ptrs.push_back(ptr);
    } else if (auto *store = s->cast<GlobalStoreStmt>()) {
      ptr = store->dest;
      acc.store_ptrs.push_back(ptr);
    } else {
      auto *atomic = s->as<AtomicOpStmt>();
      ptr = atomic->dest;
      acc.load_ptrs.push_back(ptr);  // atomics also read their destination
      acc.store_ptrs.push_back(ptr);
    }
    if (auto *gptr = ptr->cast<GlobalPtrStmt>()) {
      if (gptr->activate && !gptr->snode->is_path_all_dense) {
        acc.has_activation = true;
      }
    } else if (!ptr->is<ExternalPtrStmt>() && !ptr->is<GlobalTemporaryStmt>()) {
      acc.has_unknown_access = true;
    }
  }
  return acc;
}

// Checks all cross-task RAW/WAR/WAW pairs between |a| and |b|.
bool cross_task_dependencies_safe(const OffloadedStmt *a, const OffloadedStmt *b) {
  auto acc_a = gather_task_accesses(a->body.get());
  auto acc_b = gather_task_accesses(b->body.get());
  if (acc_a.has_unknown_access || acc_b.has_unknown_access || acc_a.has_activation || acc_b.has_activation) {
    return false;
  }
  for (auto *store : acc_a.store_ptrs) {
    for (auto *load : acc_b.load_ptrs) {
      if (!access_pair_fusable(store, load, a, b)) {
        return false;
      }
    }
  }
  for (auto *store : acc_b.store_ptrs) {
    for (auto *load : acc_a.load_ptrs) {
      if (!access_pair_fusable(store, load, a, b)) {
        return false;
      }
    }
  }
  for (auto *store_a : acc_a.store_ptrs) {
    for (auto *store_b : acc_b.store_ptrs) {
      if (!access_pair_fusable(store_a, store_b, a, b)) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace

namespace irpass::analysis {

bool can_fuse_offloaded_tasks(const OffloadedStmt *a, const OffloadedStmt *b) {
  if (a->task_type != b->task_type) {
    return false;
  }
  // Only serial and range_for tasks are fusable; struct_for/mesh_for interact
  // with listgen/gc sequencing, and listgen/gc have no body at all.
  if (a->task_type != OffloadedStmt::TaskType::serial && a->task_type != OffloadedStmt::TaskType::range_for) {
    return false;
  }
  if (a->kernel_ != b->kernel_ || a->device != b->device) {
    return false;
  }
  // Scheduling tags must match exactly: fusion must not cross graph_do_while
  // levels, stream-parallel groups, graph-parallel regions or checkpoints.
  if (a->graph_do_while_level_id != b->graph_do_while_level_id ||
      a->stream_parallel_group_id != b->stream_parallel_group_id ||
      a->graph_parallel_region_id != b->graph_parallel_region_id || a->checkpoint_id != b->checkpoint_id) {
    return false;
  }
  // Identical launch configuration.
  if (a->grid_dim != b->grid_dim || a->block_dim != b->block_dim || a->num_cpu_threads != b->num_cpu_threads ||
      a->reversed != b->reversed) {
    return false;
  }
  // This pass runs before TLS/BLS allocation; any already-populated prologue
  // or epilogue is out of scope for v1. (These blocks are nullptr until
  // created by later passes, so nullptr counts as empty.)
  auto side_blocks_empty = [](const OffloadedStmt *t) {
    auto empty_or_null = [](const std::unique_ptr<Block> &blk) {
      return blk == nullptr || blk->statements.empty();
    };
    return empty_or_null(t->tls_prologue) && empty_or_null(t->mesh_prologue) &&
           empty_or_null(t->bls_prologue) && empty_or_null(t->bls_epilogue) &&
           empty_or_null(t->tls_epilogue) && t->bls_size == 0;
  };
  if (!side_blocks_empty(a) || !side_blocks_empty(b)) {
    return false;
  }
  if (has_fusion_blocking_stmt(a->body.get()) || has_fusion_blocking_stmt(b->body.get())) {
    return false;
  }
  if (a->task_type == OffloadedStmt::TaskType::range_for) {
    // v1 fuses constant-bound loops only, sidestepping the dynamic-bound
    // global-tmps offset indirection.
    if (!a->const_begin || !a->const_end || !b->const_begin || !b->const_end) {
      return false;
    }
    if (a->begin_value != b->begin_value || a->end_value != b->end_value) {
      return false;
    }
    if (a->end_stmt != nullptr || b->end_stmt != nullptr) {
      return false;
    }
    if (a->index_offsets != b->index_offsets) {
      return false;
    }
    if (!cross_task_dependencies_safe(a, b)) {
      return false;
    }
  }
  return true;
}

}  // namespace irpass::analysis

}  // namespace quadrants::lang
