#include "quadrants/ir/ir.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/transforms.h"
#include "quadrants/ir/type.h"
#include "quadrants/ir/visitors.h"
#include "quadrants/system/profiler.h"

namespace quadrants::lang {

namespace {

// Lower `continue` statements inside RangeForStmt/StructForStmt bodies so that
// reverse-mode autodiff can handle them.  Each loop that contains a `continue`
// gets a per-iteration "skip" flag.  A `continue` becomes `skip = 1`, and every
// statement that follows a `continue` in control-flow order is wrapped in
// `if (skip == 0)`.  After this pass no `ContinueStmt` that belongs to a
// differentiable loop remains, so the downstream AD transform never sees it.
class LowerContinueForAutodiff : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

 private:
  bool modified_{false};

 public:
  void visit(RangeForStmt *stmt) override {
    // Transform inner loops first so that their `continue`s do not leak into the
    // current loop's transformation.
    stmt->body->accept(this);
    transform_loop_body(stmt->body.get());
  }

  void visit(StructForStmt *stmt) override {
    stmt->body->accept(this);
    transform_loop_body(stmt->body.get());
  }

  static bool run(IRNode *root) {
    LowerContinueForAutodiff pass;
    root->accept(&pass);
    return pass.modified_;
  }

 private:
  void transform_loop_body(Block *body) {
    if (!contains_continue(body)) {
      return;
    }
    modified_ = true;

    // Allocate a per-iteration skip flag at the top of the loop body.
    VecStatement prefix;
    auto *skip = prefix.push_back<AllocaStmt>(PrimitiveType::i32);
    auto *zero = prefix.push_back<ConstStmt>(TypedConstant((int32)0));
    prefix.push_back<LocalStoreStmt>(skip, zero);
    body->insert(std::move(prefix), 0);

    process_block(body, skip);
  }

  // Check whether a block still contains a `continue` that belongs to the loop
  // being processed.  Nested loops are ignored because they are handled
  // separately.
  bool contains_continue(Block *block) {
    if (block == nullptr) {
      // An `if` with a missing branch (e.g. an empty `false` block dropped by a
      // simplification pass) has a null branch pointer; there is nothing to scan.
      return false;
    }
    for (auto &stmt_ptr : block->statements) {
      Stmt *stmt = stmt_ptr.get();
      if (stmt->is<ContinueStmt>()) {
        return true;
      }
      if (auto *if_stmt = stmt->cast<IfStmt>()) {
        if (contains_continue(if_stmt->true_statements.get())) {
          return true;
        }
        if (if_stmt->false_statements && contains_continue(if_stmt->false_statements.get())) {
          return true;
        }
      }
    }
    return false;
  }

  // Recursively rewrite `continue` inside `block`.  Returns true if `block`
  // contains a continue for the loop being processed.
  bool process_block(Block *block, AllocaStmt *skip) {
    bool contains_continue = false;
    int i = 0;
    while (i < (int)block->size()) {
      Stmt *stmt = block->statements[i].get();
      bool stmt_has_continue = false;
      int stmt_length = 1;

      if (stmt->is<ContinueStmt>()) {
        // continue -> skip = 1
        VecStatement repl;
        auto *one = repl.push_back<ConstStmt>(TypedConstant((int32)1));
        repl.push_back<LocalStoreStmt>(skip, one);
        stmt_length = (int)repl.stmts.size();
        block->replace_with(stmt, std::move(repl));
        stmt_has_continue = true;
      } else if (auto *if_stmt = stmt->cast<IfStmt>()) {
        bool true_has = if_stmt->true_statements ? process_block(if_stmt->true_statements.get(), skip) : false;
        bool false_has = if_stmt->false_statements ? process_block(if_stmt->false_statements.get(), skip) : false;
        stmt_has_continue = true_has || false_has;
      } else if (stmt->is<RangeForStmt>() || stmt->is<StructForStmt>() || stmt->is<WhileStmt>()) {
        // Nested loops have already been transformed.  Their `continue`s do not
        // belong to the current loop.
      }

      if (stmt_has_continue) {
        contains_continue = true;
        guard_suffix(block, i + stmt_length, skip);
        return contains_continue;
      }
      i += stmt_length;
    }
    return contains_continue;
  }

  // Move statements [suffix_start, end) of `block` into a new block and replace
  // them with `if (skip == 0) { <moved statements> }`.
  void guard_suffix(Block *block, int suffix_start, AllocaStmt *skip) {
    if (suffix_start >= (int)block->size()) {
      return;
    }

    auto suffix_block = std::make_unique<Block>();
    suffix_block->set_parent_stmt(block->parent_stmt());
    while (block->size() > suffix_start) {
      auto extracted = block->extract(suffix_start);
      extracted->parent = suffix_block.get();
      suffix_block->statements.push_back(std::move(extracted));
    }

    // Any continues inside the suffix must be lowered as well, otherwise they
    // would survive inside the newly-created if-body.
    process_block(suffix_block.get(), skip);

    VecStatement cond_stmts;
    auto *load = cond_stmts.push_back<LocalLoadStmt>(skip);
    load->ret_type = skip->ret_type.ptr_removed();
    auto *zero = cond_stmts.push_back<ConstStmt>(TypedConstant((int32)0));
    auto *cond = cond_stmts.push_back<BinaryOpStmt>(BinaryOpType::cmp_eq, load, zero);

    auto new_if = Stmt::make<IfStmt>(cond);
    new_if->as<IfStmt>()->set_true_statements(std::move(suffix_block));

    int cond_count = (int)cond_stmts.stmts.size();
    block->insert(std::move(cond_stmts), suffix_start);
    block->insert(std::move(new_if), suffix_start + cond_count);
  }
};

}  // namespace

namespace irpass {

void lower_continue_for_autodiff(IRNode *root) {
  QD_AUTO_PROF;
  LowerContinueForAutodiff::run(root);
}

}  // namespace irpass

}  // namespace quadrants::lang
