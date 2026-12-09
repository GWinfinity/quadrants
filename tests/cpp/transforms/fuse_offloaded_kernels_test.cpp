#include <functional>
#include <memory>

#include "gtest/gtest.h"
#include "quadrants/analysis/fusion_legality.h"
#include "quadrants/ir/analysis.h"
#include "quadrants/ir/ir_builder.h"
#include "quadrants/ir/snode.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/transforms.h"
#include "quadrants/program/compile_config.h"
#include "tests/cpp/struct/fake_struct_compiler.h"

namespace quadrants::lang {
namespace {

class FuseOffloadedKernelsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    root_snode_ = std::make_unique<SNode>(/*depth=*/0, /*t=*/SNodeType::root);
    // root.dense(qd.i, kN) with two f32 place children x and y.
    dense_snode_ = &root_snode_->dense({Axis{0}}, kN);
    place_x_ = &dense_snode_->insert_children(SNodeType::place);
    place_x_->dt = PrimitiveType::f32;
    place_y_ = &dense_snode_->insert_children(SNodeType::place);
    place_y_->dt = PrimitiveType::f32;

    FakeStructCompiler sc;
    sc.run(*root_snode_);
  }

  static constexpr int kN = 128;

  using BodyFiller = std::function<void(IRBuilder *, OffloadedStmt *)>;

  // Builds a const-bound range_for task over [begin, end), whose body is
  // filled by |fill|.
  std::unique_ptr<OffloadedStmt> make_range_for(int begin, int end, const BodyFiller &fill) {
    auto task = Stmt::make_typed<OffloadedStmt>(OffloadedStmt::TaskType::range_for, Arch::x64, /*kernel=*/nullptr);
    task->const_begin = true;
    task->const_end = true;
    task->begin_value = begin;
    task->end_value = end;
    task->grid_dim = 1;
    task->block_dim = 32;
    task->num_cpu_threads = 1;
    IRBuilder builder;
    builder.set_insertion_point({task->body.get(), 0});
    fill(&builder, task.get());
    return task;
  }

  std::unique_ptr<OffloadedStmt> make_serial(const BodyFiller &fill) {
    auto task = Stmt::make_typed<OffloadedStmt>(OffloadedStmt::TaskType::serial, Arch::x64, /*kernel=*/nullptr);
    task->grid_dim = 1;
    task->block_dim = 1;
    IRBuilder builder;
    builder.set_insertion_point({task->body.get(), 0});
    fill(&builder, task.get());
    return task;
  }

  // y[i] = 1.0f
  void fill_producer(IRBuilder *builder, OffloadedStmt *task) {
    auto *i = builder->get_loop_index(task, /*index=*/0);
    auto *ptr = builder->create_global_ptr(place_y_, {i});
    builder->create_global_store(ptr, builder->get_float32(1.0f));
  }

  // x[i] = y[i + offset] * 2.0f
  void fill_consumer(IRBuilder *builder, OffloadedStmt *task, int offset = 0) {
    auto *i = builder->get_loop_index(task, /*index=*/0);
    Stmt *load_idx = i;
    if (offset != 0) {
      load_idx = builder->create_add(i, builder->get_int32(offset));
    }
    auto *py = builder->create_global_ptr(place_y_, {load_idx});
    auto *v = builder->create_global_load(py);
    auto *v2 = builder->create_mul(v, builder->get_float32(2.0f));
    auto *px = builder->create_global_ptr(place_x_, {i});
    builder->create_global_store(px, v2);
  }

  std::unique_ptr<SNode> root_snode_{nullptr};
  SNode *dense_snode_{nullptr};
  SNode *place_x_{nullptr};
  SNode *place_y_{nullptr};
};

TEST_F(FuseOffloadedKernelsTest, MergeElementwiseRangeFors) {
  // y[i] = 1; x[i] = y[i] * 2  -- same-iteration RAW dependency, fusable.
  auto a = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_producer(b, t); });
  auto b = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_consumer(b, t); });
  const auto body_size_a = a->body->size();
  const auto body_size_b = b->body->size();

  Block root;
  root.insert(std::move(a));
  root.insert(std::move(b));
  irpass::fuse_offloaded_kernels(&root, CompileConfig());

  ASSERT_EQ(root.size(), 1);
  auto *fused = root.statements[0]->as<OffloadedStmt>();
  EXPECT_EQ(fused->body->size(), body_size_a + body_size_b);
  // All loop indices must have been retargeted to the surviving task.
  auto stray = irpass::analysis::gather_statements(fused->body.get(), [fused](Stmt *s) {
    auto *idx = s->cast<LoopIndexStmt>();
    return idx != nullptr && idx->loop != fused;
  });
  EXPECT_TRUE(stray.empty());
}

TEST_F(FuseOffloadedKernelsTest, MergeChainOfThree) {
  Block root;
  for (int k = 0; k < 3; k++) {
    root.insert(make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_producer(b, t); }));
  }
  irpass::fuse_offloaded_kernels(&root, CompileConfig());
  EXPECT_EQ(root.size(), 1);
}

TEST_F(FuseOffloadedKernelsTest, NoMergeDifferentBounds) {
  auto a = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_producer(b, t); });
  auto b = make_range_for(0, kN / 2, [this](IRBuilder *b, OffloadedStmt *t) { fill_consumer(b, t); });

  Block root;
  root.insert(std::move(a));
  root.insert(std::move(b));
  irpass::fuse_offloaded_kernels(&root, CompileConfig());
  EXPECT_EQ(root.size(), 2);
}

TEST_F(FuseOffloadedKernelsTest, NoMergeStencilDependency) {
  // x[i] = y[i + 1] * 2 reads a *different* iteration's value: fusion would
  // break the cross-iteration dependency, so it must be rejected.
  auto a = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_producer(b, t); });
  auto b = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_consumer(b, t, /*offset=*/1); });

  Block root;
  root.insert(std::move(a));
  root.insert(std::move(b));
  irpass::fuse_offloaded_kernels(&root, CompileConfig());
  EXPECT_EQ(root.size(), 2);
}

TEST_F(FuseOffloadedKernelsTest, NoMergeDifferentBlockDim) {
  auto a = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_producer(b, t); });
  auto b = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_consumer(b, t); });
  b->block_dim = 64;

  Block root;
  root.insert(std::move(a));
  root.insert(std::move(b));
  irpass::fuse_offloaded_kernels(&root, CompileConfig());
  EXPECT_EQ(root.size(), 2);
}

TEST_F(FuseOffloadedKernelsTest, NoMergeAcrossCheckpoints) {
  auto a = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_producer(b, t); });
  auto b = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_consumer(b, t); });
  b->checkpoint_id = 3;

  Block root;
  root.insert(std::move(a));
  root.insert(std::move(b));
  irpass::fuse_offloaded_kernels(&root, CompileConfig());
  EXPECT_EQ(root.size(), 2);
}

TEST_F(FuseOffloadedKernelsTest, NoMergeAdStackBody) {
  auto a = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_producer(b, t); });
  auto b = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_consumer(b, t); });
  b->body->push_back<AdStackAllocaStmt>(PrimitiveType::f32, /*max_size=*/16);

  Block root;
  root.insert(std::move(a));
  root.insert(std::move(b));
  irpass::fuse_offloaded_kernels(&root, CompileConfig());
  EXPECT_EQ(root.size(), 2);
}

TEST_F(FuseOffloadedKernelsTest, NoMergeReturnStmt) {
  auto a = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_producer(b, t); });
  auto b = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_consumer(b, t); });
  b->body->push_back<ReturnStmt>(std::vector<Stmt *>{});

  Block root;
  root.insert(std::move(a));
  root.insert(std::move(b));
  irpass::fuse_offloaded_kernels(&root, CompileConfig());
  EXPECT_EQ(root.size(), 2);
}

TEST_F(FuseOffloadedKernelsTest, MergeSerialTasks) {
  auto fill_store_const = [this](SNode *place, float v) {
    return [this, place, v](IRBuilder *b, OffloadedStmt * /*t*/) {
      auto *ptr = b->create_global_ptr(place, {b->get_int32(0)});
      b->create_global_store(ptr, b->get_float32(v));
    };
  };
  auto a = make_serial(fill_store_const(place_x_, 1.0f));
  auto b = make_serial(fill_store_const(place_y_, 2.0f));

  Block root;
  root.insert(std::move(a));
  root.insert(std::move(b));
  irpass::fuse_offloaded_kernels(&root, CompileConfig());
  ASSERT_EQ(root.size(), 1);
  EXPECT_EQ(root.statements[0]->as<OffloadedStmt>()->task_type, OffloadedStmt::TaskType::serial);
}

TEST_F(FuseOffloadedKernelsTest, NoMergeNonAdjacentTasks) {
  // A struct_for (or any non-fusable task) sitting between two compatible
  // range_fors blocks the fusion of the outer pair.
  auto a = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_producer(b, t); });
  auto middle = Stmt::make_typed<OffloadedStmt>(OffloadedStmt::TaskType::struct_for, Arch::x64, nullptr);
  auto c = make_range_for(0, kN, [this](IRBuilder *b, OffloadedStmt *t) { fill_producer(b, t); });

  Block root;
  root.insert(std::move(a));
  root.insert(std::move(middle));
  root.insert(std::move(c));
  irpass::fuse_offloaded_kernels(&root, CompileConfig());
  EXPECT_EQ(root.size(), 3);
}

}  // namespace
}  // namespace quadrants::lang
