#pragma once

#include "quadrants/ir/ir.h"
#include "quadrants/ir/statements.h"

namespace quadrants::lang {

namespace irpass::analysis {

/**
 * Checks whether two adjacent top-level offloaded tasks |a| and |b| (|a|
 * immediately precedes |b| in the kernel's offloaded task list) can be merged
 * into a single offloaded task without changing program semantics.
 *
 * The rules are deliberately conservative; see fusion_legality.cpp for the
 * exact criteria. In short: same task type (serial or range_for only),
 * identical scheduling tags (graph_do_while / stream-parallel /
 * graph-parallel / checkpoint), identical launch configuration, identical
 * constant range bounds for range_for, no autodiff-stack or unstructured
 * control-flow statements, and no cross-task data dependency other than
 * accesses provably hitting the same address at the same loop iteration.
 */
bool can_fuse_offloaded_tasks(const OffloadedStmt *a, const OffloadedStmt *b);

}  // namespace irpass::analysis

}  // namespace quadrants::lang
