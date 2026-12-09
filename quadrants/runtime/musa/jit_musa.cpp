#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>

#include "quadrants/runtime/musa/jit_musa.h"
#include "quadrants/util/environ_config.h"
#include "quadrants/runtime/llvm/llvm_context.h"
#include "quadrants/codegen/ir_dump.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/Transforms/Scalar/LoopStrengthReduce.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/IndVarSimplify.h"
#include "llvm/Transforms/Utils.h"

namespace quadrants::lang {

#if defined(QD_WITH_MUSA)

bool module_has_runtime_initialize(const llvm::Module::FunctionListType &function_list) {
  for (auto &func : function_list) {
    if (func.getName() == "runtime_initialize") {
      return true;
    }
  }
  return false;
}

std::string moduleToDumpName(llvm::Module *const M) {
  const auto &function_list = M->getFunctionList();
  if (!function_list.empty() && !module_has_runtime_initialize(function_list)) {
    return function_list.front().getName().str();
  }
  return M->getName().str();
}

JITModuleMUSA::JITModuleMUSA(void *module) : module_(module) {
}

void *JITModuleMUSA::lookup_function(const std::string &name) {
  // TODO: figure out why using the guard leads to wrong tests results
  // auto context_guard = MUSAContext::get_instance().get_guard();
  MUSAContext::get_instance().make_current();
  void *func = nullptr;
  auto t = Time::get_time();
  auto err = MUSADriver::get_instance().module_get_function.call_with_warning(&func, module_, name.c_str());
  if (err) {
    QD_ERROR("Cannot look up function {}", name);
  }
  t = Time::get_time() - t;
  QD_TRACE("MUSA module_get_function {} costs {} ms", name, t * 1000);
  QD_ASSERT(func != nullptr);
  return func;
}

void JITModuleMUSA::call(const std::string &name,
                         const std::vector<void *> &arg_pointers,
                         const std::vector<int> &arg_sizes) {
  launch(name, 1, 1, 0, arg_pointers, arg_sizes);
}

void JITModuleMUSA::launch(const std::string &name,
                           std::size_t grid_dim,
                           std::size_t block_dim,
                           std::size_t dynamic_shared_mem_bytes,
                           const std::vector<void *> &arg_pointers,
                           const std::vector<int> &arg_sizes) {
  auto func = lookup_function(name);
  MUSAContext::get_instance().launch(func, name, arg_pointers, arg_sizes, grid_dim, block_dim,
                                     dynamic_shared_mem_bytes);
}

bool JITModuleMUSA::direct_dispatch() const {
  return false;
}

JITSessionMUSA::JITSessionMUSA(QuadrantsLLVMContext *tlctx,
                               const CompileConfig &config,
                               llvm::DataLayout data_layout,
                               ProgramImpl *program_impl)
    : JITSession(tlctx, config), data_layout(data_layout), program_impl_(program_impl), config_(config) {
  MusaBinaryCache::Config binary_cache_config;
  binary_cache_config.offline_cache_path = config.offline_cache_file_path;
  int compute_capability = MUSAContext::get_instance().get_compute_capability();
  binary_cache_ = std::make_unique<MusaBinaryCache>(binary_cache_config, config, compute_capability);

  finalizer_ = std::make_unique<Finalizer>(binary_cache_.get());
  program_impl_->register_needs_finalizing(finalizer_.get());
}

JITModule *JITSessionMUSA::add_module(std::unique_ptr<llvm::Module> M, int max_reg, bool /*cache*/) {
  const bool dump_ir = get_environ_config(DUMP_IR_ENV.data()) != 0;
  const bool load_binary_from_dump = get_environ_config("QUADRANTS_LOAD_MUSA_BINARY") != 0;

  // Capture the dump name before compile_module_to_binary renames functions via convert().
  std::string dump_name;
  if (dump_ir || load_binary_from_dump) {
    dump_name = moduleToDumpName(M.get());
  }

  if (dump_ir && !dump_name.empty()) {
    std::filesystem::path ir_dump_dir = config_.debug_dump_path;
    std::filesystem::create_directories(ir_dump_dir);
    std::filesystem::path filename = ir_dump_dir / (dump_name + "_before_binary.ll");
    std::error_code EC;
    llvm::raw_fd_ostream dest_file(filename.string(), EC);
    if (!EC) {
      M->print(dest_file, nullptr);
    } else {
      std::cout << "problem dumping file " << filename.string() << ": " << EC.message() << std::endl;
      QD_ERROR("Failed to dump LLVM IR to file: {}", filename.string());
    }
  }

  auto binary = compile_module_to_binary(M);
  if (this->config_.print_kernel_asm) {
    static FileSequenceWriter writer("quadrants_kernel_musa_binary_{:04d}.binary", "module MUSA binary");
    writer.write(binary);
  }

  if (dump_ir && !dump_name.empty()) {
    std::filesystem::path ir_dump_dir = config_.debug_dump_path;
    std::filesystem::create_directories(ir_dump_dir);
    std::filesystem::path binary_path = ir_dump_dir / (dump_name + ".binary");
    if (std::ofstream out_file(binary_path); out_file.is_open()) {
      out_file << binary << std::endl;
      std::cout << "MUSA binary dumped to: " << binary_path.string() << std::endl;
    }
  }

  if (load_binary_from_dump && !dump_name.empty()) {
    std::filesystem::path ir_dump_dir = config_.debug_dump_path;
    std::filesystem::path binary_path = ir_dump_dir / (dump_name + ".binary");
    std::ifstream in_file(binary_path);
    if (in_file.is_open()) {
      QD_INFO("Loading MUSA binary from file: {}", binary_path.string());
      std::ostringstream binary_stream;
      std::string line;
      while (std::getline(in_file, line)) {
        binary_stream.write(line.c_str(), line.size());
        binary_stream.write("\n", 1);
      }
      binary_stream.write("\0", 1);  // Null-terminate the stream
      binary = binary_stream.str();
      in_file.close();
    } else {
      QD_WARN("Failed to open MUSA binary file for loading: {}", binary_path.string());
    }
  }

  // TODO: figure out why using the guard leads to wrong tests results
  // auto context_guard = MUSAContext::get_instance().get_guard();
  MUSAContext::get_instance().make_current();
  // Create module for object
  void *musa_module;
  QD_TRACE("MUSA binary size: {:.2f}KB", binary.size() / 1024.0);
  auto t = Time::get_time();
  QD_TRACE("Loading module...");
  [[maybe_unused]] auto _ = MUSAContext::get_instance().get_lock_guard();

  constexpr int max_num_options = 8;
  int num_options = 0;
  uint32 options[max_num_options];
  void *option_values[max_num_options];

  // Insert options
  if (max_reg != 0) {
    options[num_options] = MU_JIT_MAX_REGISTERS;
    option_values[num_options] = &max_reg;
    num_options++;
  }

  QD_ASSERT(num_options <= max_num_options);

  MUSADriver::get_instance().module_load_data_ex(&musa_module, binary.c_str(), num_options, options, option_values);
  QD_TRACE("MUSA module load time : {}ms", (Time::get_time() - t) * 1000);
  // musaModules.push_back(musaModule);
  modules.push_back(std::make_unique<JITModuleMUSA>(musa_module));
  return modules.back().get();
}

llvm::DataLayout JITSessionMUSA::get_data_layout() {
  return data_layout;
}

std::string convert(std::string new_name) {
  // Evil C++ mangling on Windows will lead to "unsupported characters in
  // symbol" error in LLVM MUSA binary printer. Convert here.
  for (int i = 0; i < (int)new_name.size(); i++) {
    if (new_name[i] == '@') {
      new_name.replace(i, 1, "_at_");
    } else if (new_name[i] == '?') {
      new_name.replace(i, 1, "_qm_");
    } else if (new_name[i] == '$') {
      new_name.replace(i, 1, "_dl_");
    } else if (new_name[i] == '<') {
      new_name.replace(i, 1, "_lb_");
    } else if (new_name[i] == '>') {
      new_name.replace(i, 1, "_rb_");
    } else if (!std::isalpha(new_name[i]) && !std::isdigit(new_name[i]) && new_name[i] != '_' && new_name[i] != '.') {
      new_name.replace(i, 1, "_xx_");
    }
  }
  if (!new_name.empty())
    QD_ASSERT(isalpha(new_name[0]) || new_name[0] == '_' || new_name[0] == '.');
  return new_name;
}

namespace {

void append_compute_cache_bypass_nonce_if_disabled(std::string &binary, const CompileConfig &compile_config) {
  // MUSA cache-disable state is captured at driver init time so it cannot be toggled mid-process; appending a per-session
  // comment shifts the MUSA binary hash that the driver compute cache uses, forcing binaries to re-run cold. The nonce is
  // `static` so that within one process every call sees the same value: two kernels in the same run that produce
  // identical MUSA binaries still hit the driver cache and skip a second compilation invocation, while only cross-process reuse is
  // broken - the property needed for clean cold-cache measurements when offline_cache=false. We mix a high-resolution
  // timestamp with a random_device draw so back-to-back processes (CI matrix runs, `for i in {1..N}; do ./bench`)
  // cannot collide on the same wall-clock second the way std::time(nullptr) would.
  if (compile_config.offline_cache) {
    return;
  }
  static const std::string session_nonce = []() {
    auto now = std::chrono::system_clock::now().time_since_epoch().count();
    auto entropy = std::random_device{}();
    return fmt::format("\n// quadrants-session-nonce: {}-{:08x}\n", static_cast<int64_t>(now), entropy);
  }();
  binary.append(session_nonce);
}

}  // namespace

std::string JITSessionMUSA::compile_module_to_binary(std::unique_ptr<llvm::Module> &module) {
  QD_AUTO_PROF
  // Part of this function is borrowed from Halide::CodeGen_MUSA binary_Dev.cpp
  if (llvm::verifyModule(*module, &llvm::errs())) {
    module->print(llvm::errs(), nullptr);
    QD_ERROR("LLVM Module broken");
  }

  using namespace llvm;

  if (this->config_.print_kernel_llvm_ir) {
    static FileSequenceWriter writer("quadrants_kernel_musa_llvm_ir_{:04d}.ll", "unoptimized LLVM IR (MUSA)");
    writer.write(module.get());
  }

  std::string llvm_ir_str;
  llvm::raw_string_ostream llvm_ir_stream(llvm_ir_str);
  module->print(llvm_ir_stream, nullptr);
  llvm_ir_stream.flush();
  std::string binary_cache_key = binary_cache_->make_cache_key(llvm_ir_str, this->config_.fast_math);
  std::optional<std::string> maybe_binary = binary_cache_->load_binary(binary_cache_key);
  if (maybe_binary.has_value()) {
    QD_TRACE("Loaded MUSA binary from cache for module {}", module->getName().str());
    return maybe_binary.value();
  }

  for (auto &f : module->globals())
    f.setName(convert(f.getName().str()));
  for (auto &f : *module)
    f.setName(convert(f.getName().str()));

  llvm::Triple triple(module->getTargetTriple());

  // Allocate target machine

  std::string err_str;
  const llvm::Target *target = TargetRegistry::lookupTarget(triple.str(), err_str);
  QD_ERROR_UNLESS(target, err_str);

  TargetOptions options;
  if (this->config_.fast_math) {
    options.AllowFPOpFusion = FPOpFusion::Fast;
    // UnsafeFPMath was removed in LLVM 22; set the individual flags it implied
    options.NoInfsFPMath = 1;
    options.NoNaNsFPMath = 1;
    options.NoSignedZerosFPMath = 1;
    options.NoTrappingFPMath = 1;
  } else {
    options.AllowFPOpFusion = FPOpFusion::Strict;
    options.NoInfsFPMath = 0;
    options.NoNaNsFPMath = 0;
    options.NoSignedZerosFPMath = 0;
    options.NoTrappingFPMath = 0;
  }
  options.HonorSignDependentRoundingFPMathOption = 0;
  options.NoZerosInBSS = 0;
  options.GuaranteedTailCallOpt = 0;

  std::unique_ptr<TargetMachine> target_machine(
      target->createTargetMachine(triple, MUSAContext::get_instance().get_mcpu(), "", options, llvm::Reloc::PIC_,
                                  llvm::CodeModel::Small, CodeGenOptLevel::Aggressive));

  QD_ERROR_UNLESS(target_machine.get(), "Could not allocate target machine!");

  module->setDataLayout(target_machine->createDataLayout());

  QuadrantsLLVMContext::strip_nvvmir_version(module.get());

  // Set up passes
  llvm::SmallString<8> outstr;
  raw_svector_ostream ostream(outstr);
  ostream.SetUnbuffered();

  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;

  llvm::PassBuilder pb(target_machine.get());
  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);

  llvm::ModulePassManager mpm = pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);

  // NVidia's libdevice library uses a __nvvm_reflect to choose
  // how to handle denormalized numbers. (The pass replaces calls
  // to __nvvm_reflect with a constant via a map lookup. The inliner
  // pass then resolves these situations to fast code, often a single
  // instruction per decision point.)
  //
  // The default is (more) IEEE like handling. FTZ mode flushes them
  // to zero. (This may only apply to single-precision.)
  //
  // The libdevice documentation covers other options for math accuracy
  // such as replacing division with multiply by the reciprocal and
  // use of fused-multiply-add, but they do not seem to be controlled
  // by this __nvvvm_reflect mechanism and may be flags to earlier compiler
  // passes.
  const auto kFTZDenorms = 1;

  // Insert a module flag for the FTZ handling.
  module->addModuleFlag(llvm::Module::Override, "nvvm-reflect-ftz", kFTZDenorms);

  if (kFTZDenorms) {
    for (llvm::Function &fn : *module) {
      /* nvbinary-f32ftz was deprecated.
       *
       * https://github.com/llvm/llvm-project/commit/a4451d88ee456304c26d552749aea6a7f5154bde#diff-6fda74ef428299644e9f49a2b0994c0d850a760b89828f655030a114060d075a
       */
      fn.addFnAttr("denormal-fp-math-f32", "preserve-sign");

      // Use unsafe fp math for sqrt.approx instead of sqrt.rn
      fn.addFnAttr("unsafe-fp-math", "true");
    }
  }

  mpm.run(*module, mam);

  llvm::legacy::PassManager legacy_pm;
  legacy_pm.add(createTargetTransformInfoWrapperPass(target_machine->getTargetIRAnalysis()));

  // Override default to generate verbose assembly.
  target_machine->Options.MCOptions.AsmVerbose = true;

  legacy_pm.add(llvm::createLoopStrengthReducePass());
  legacy_pm.add(llvm::createSeparateConstOffsetFromGEPPass(false));
  legacy_pm.add(llvm::createEarlyCSEPass(true));

  // Ask the target to add backend passes as necessary.
  bool fail =
      target_machine->addPassesToEmitFile(legacy_pm, ostream, nullptr, llvm::CodeGenFileType::AssemblyFile, true);

  QD_ERROR_IF(fail, "Failed to set up passes to emit MUSA binary source\n");

  {
    QD_PROFILER("llvm_module_pass");
    legacy_pm.run(*module);
  }

  if (this->config_.print_kernel_llvm_ir_optimized) {
    static FileSequenceWriter writer("quadrants_kernel_musa_llvm_ir_optimized_{:04d}.ll", "optimized LLVM IR (MUSA)");
    writer.write(module.get());
  }

  std::string buffer(outstr.begin(), outstr.end());
  append_compute_cache_bypass_nonce_if_disabled(buffer, this->config_);

  // Null-terminate the binary source
  buffer.push_back(0);
  binary_cache_->store_binary(binary_cache_key, buffer);
  return buffer;
}


std::unique_ptr<JITSession> create_llvm_jit_session_musa(QuadrantsLLVMContext *tlctx,
                                                         const CompileConfig &config,
                                                         Arch arch,
                                                         ProgramImpl *program_impl) {
  QD_ASSERT(arch == Arch::musa);
  // https://docs.nvidia.com/cuda/nvvm-ir-spec/index.html#data-layout
  auto data_layout = QuadrantsLLVMContext::get_data_layout(arch);
  return std::make_unique<JITSessionMUSA>(tlctx, config, data_layout, program_impl);
}
#else
std::unique_ptr<JITSession> create_llvm_jit_session_musa(QuadrantsLLVMContext *tlctx,
                                                         const CompileConfig &config,
                                                         Arch arch,
                                                         ProgramImpl *program_impl) {
  QD_NOT_IMPLEMENTED
}
#endif

}  // namespace quadrants::lang
