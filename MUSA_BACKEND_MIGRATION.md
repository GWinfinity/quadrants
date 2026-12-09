# Quadrants MUSA Backend Migration Guide

> This document describes how to complete the MUSA (Moore Threads) backend when a real MUSA SDK and hardware are available. It builds on the code skeleton that has already been added to the repository.
>
> Baseline: AtomGit `main` (https://atomgit.com/allan_/quadrants), commit `b6f6cff0a` (2026-12-08).

## 1. Goal and scope

Enable Quadrants to compile and execute kernels on Moore Threads MUSA GPUs, with first-class support for `torch_musa` tensors:

- `qd.init(qd.musa)` selects the MUSA backend.
- `@qd.kernel` functions are compiled to MUSA device code and launched via the MUSA driver API.
- `torch.Tensor` objects on `device='musa'` can be passed directly into kernels without host staging.
- `field.to_torch(copy=False)` / `ndarray.to_torch(copy=False)` share memory via DLPack.

The current skeleton already registers `Arch::musa`, wires it through `LlvmProgramImpl`, and provides placeholder RHI/runtime/codegen modules. This guide explains how to turn that skeleton into a working backend once `MUSA-SDK` + compatible hardware are present.

## 2. Prerequisites

### 2.1 Hardware

- A Moore Threads GPU supported by MUSA SDK (e.g. MTT S80/S3000/S4000/S5000 series).
- A Linux host (the skeleton disables `QD_WITH_MUSA` on Windows/macOS until MUSA supports them).

### 2.2 Software

Install the official MUSA SDK and `torch_musa`:

```bash
# MUSA-SDK (driver, runtime, muDNN, MCCL, etc.)
# Default install prefix used by torch_musa is /usr/local/musa
export MUSA_HOME=/usr/local/musa
export PATH=$MUSA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$MUSA_HOME/lib:$LD_LIBRARY_PATH

# torch_musa (matches a PyTorch release)
pip install torch_musa  # or build from https://github.com/MooreThreads/torch_musa
```

Verify the environment:

```bash
musaInfo                         # should print device info
python -c "import torch; import torch_musa; print(torch.musa.is_available())"
```

### 2.3 Build tools

- LLVM 22 with the NVPTX target enabled (the skeleton links `llvm_musa_libs NVPTX` because MUSA is CUDA-compatible at the PTX level).
- Clang executable on `PATH` (the `QD_WITH_LLVM` path requires it).
- CMake >= 3.17, Ninja, Python 3.12-3.14 (the upstream requirement).

## 3. What the skeleton already provides

The following pieces are already in the tree and compile when `QD_WITH_MUSA=ON`:

| Layer | Files | Status |
|---|---|---|
| Arch enum / predicates | `quadrants/inc/archs.inc.h`, `quadrants/rhi/arch.{h,cpp}` | Done |
| CMake / build | `cmake/QuadrantsCore.cmake`, `CMakeLists.txt`, new `CMakeLists.txt` under `quadrants/{rhi,codegen,runtime}/musa/` | Done |
| Platform detection | `quadrants/platform/musa/detect_musa.{h,cpp}` | Stub returns `false` without SDK |
| RHI driver | `quadrants/rhi/musa/musa_driver.{h,cpp}`, `musa_types.h`, `musa_driver_functions.inc.h` | Loads `libmusa.so`; symbols are best-effort assumptions |
| RHI context | `quadrants/rhi/musa/musa_context.{h,cpp}` | Creates primary context, queries SM-like attributes |
| RHI device | `quadrants/rhi/musa/musa_device.{h,cpp}` | Mirrors `CudaDevice` allocation/readback/import |
| Codegen | `quadrants/codegen/musa/codegen_musa.{h,cpp}` | Copied from CUDA codegen; assumes PTX/NVVM compatibility |
| JIT | `quadrants/runtime/musa/jit_musa.{h,cpp}`, `binary_cache.{h,cpp}` | Compiles LLVM IR to PTX and caches it |
| Launcher | `quadrants/runtime/musa/kernel_launcher.{h,cpp}`, `musa_utils.{h,cpp}` | Mirrors CUDA launch path; graph manager is a stub |
| Python API | `python/quadrants/lang/misc.py`, `_func_base.py`, `quadrants/python/export_misc.cpp`, `quadrants/python/dlpack_funcs.cpp` | `qd.musa` exposed; `torch_musa` tensors accepted |
| Routing | `quadrants/codegen/codegen.cpp`, `quadrants/jit/jit_session.cpp`, `quadrants/runtime/program_impls/llvm/llvm_program.cpp`, `quadrants/runtime/llvm/llvm_runtime_executor.cpp` | Done |
| Runtime GPU paths | `quadrants/runtime/llvm/runtime_module/runtime.cpp` | `ARCH_musa` added to listgen / struct_for / range_for / linear_thread_idx |
| NVPTX context setup | `quadrants/runtime/llvm/llvm_context.cpp` | MUSA branch patches thread/block indices, barriers, and MUSA shuffle/ballot stubs |
| Device memory pool | `quadrants/rhi/llvm/device_memory_pool.cpp` | `Arch::musa` routing added |
| Shared-mem threshold | `quadrants/inc/constants.h` | `musa_dynamic_shared_array_threshold_bytes` defined |
| Custom library path | `quadrants/util/lang_util.{h,cpp}` | `get_custom_musa_library_path()` stub returns empty |

## 3.1 Verification status (2026-12-09, upstream `b6f6cff0a`)

Ported onto AtomGit upstream `main` at commit `b6f6cff0a`. Full MUSA execution still requires a Linux
host with the MUSA SDK and MUSA hardware; the checks below are what can be done without them.

Verified:

- All MUSA translation units under `quadrants/{rhi,runtime,codegen,platform}/musa/` pass
  `g++ -std=c++17 -fsyntax-only -DQD_WITH_MUSA -DQD_WITH_LLVM`.
- The locally touched upstream `.cpp` files (runtime, codegen, dispatch, and Python bindings) pass the
  same syntax check against the upstream headers.
- The device-side `quadrants/runtime/llvm/runtime_module/runtime.cpp` compiles to bitcode with
  `clang -emit-llvm -D ARCH_musa`.
- `python -m py_compile` passes for all modified Python files.
- `cmake` configure succeeds on Windows (where `cmake/QuadrantsCore.cmake` forces `QD_WITH_MUSA=OFF`),
  confirming that the default build path still parses.

Not yet verified:

- A full Linux build with `-DQD_WITH_MUSA=ON` against LLVM 22 with the NVPTX target.
- Kernel execution and `torch_musa` interop on real MUSA hardware.
Mechanical fixes applied during the 2026-07-17 review:

- Added missing standard-library includes across the MUSA sources (`<fstream>`, `<iostream>`, `<sstream>`, `<filesystem>`, `<optional>`, `<cctype>`, `<algorithm>`, `<cstdint>`, `<spdlog/fmt/fmt.h>`).
- Fixed `jit_session.cpp` forward declaration of `create_llvm_jit_session_musa` to accept `ProgramImpl *`.
- Fixed `binary_cache.{h,cpp}` field-name mismatch (`WrappedMusaBinary::binary` vs. previous `.musa`).
- Added `muStreamWaitEvent` to `musa_driver_functions.inc.h`.
- Extended `runtime.cpp` GPU branches so MUSA also uses `__assertfail`, `cuda_vprintf`, `asm("exit;")`, and skips the CPU assert-fallback.
- Linked `llvm_musa_libs` (NVPTX) into `llvm_runtime` when `QD_WITH_MUSA` is enabled.
- Removed duplicate `musa_context.h` include and corrected the half2-atomic comment in `codegen_musa.cpp`.

Known remaining risks (require a real MUSA SDK + LLVM to confirm):

- Driver symbol names in `musa_driver_functions.inc.h` are best-effort assumptions.
- Math-library call prefixes in `codegen_musa.cpp` are `__mu_*`; they may need to be `__nv_*` or MUSA-specific names.
- The JIT emits PTX via LLVM's NVPTX target; if MUSA's driver does not accept PTX, a native-binary path through `mcc` will be required.
- `MUdevice` / pointer-attribute enum values in `musa_types.h` are copied from CUDA and may differ.

## 4. Implementation steps with a real SDK

### Step 0: Configure and build the skeleton

```bash
cd /path/to/quadrants
python -m pip install -e . --config-settings=cmake.args=-DQD_WITH_MUSA=ON
```

Or with `build.py`:

```bash
python build.py --shell
# Inside the shell:
python setup.py build_ext --inplace -D_QD_WITH_MUSA=ON
```

Fix any compile errors first. Common issues at this stage:

- Missing MUSA driver headers: the skeleton does **not** include vendor headers; it uses locally-defined type aliases in `musa_types.h`. If the real `libmusa.so` symbol names differ, update `musa_driver_functions.inc.h`.
- Link errors for `musa_codegen`/`musa_runtime`: ensure the new `CMakeLists.txt` files are picked up by CMake.

### Step 1: Verify driver symbol names

Run a small C program or use `nm -D $MUSA_HOME/lib/libmusa.so` to confirm the exported symbols. Update `quadrants/rhi/musa/musa_driver_functions.inc.h` if the names are not exactly:

```text
muInit
muDeviceGetCount
muDeviceGet
muDeviceGetAttribute
muCtxCreate / muDevicePrimaryCtxRetain
muModuleLoadDataEx
muModuleGetFunction
muModuleLaunchKernel
muMemAlloc / muMemAllocAsync
muMemFree / muMemFreeAsync
muMemcpyHtoD / muMemcpyDtoH / muMemcpyDtoD
muStreamSynchronize
muPointerGetAttribute
```

If MUSA uses a different prefix (e.g. `muDrv*`), rename the entries in the `.inc.h` file and rebuild.

### Step 2: Fix `MUSADriver` initialization

In `quadrants/rhi/musa/musa_driver.cpp`:

1. Confirm the shared library name. The skeleton tries `libmusa.so` on Linux and `musa.dll` on Windows. Adjust if the SDK ships `libmusa_driver.so` or similar.
2. Confirm the version check floor. The skeleton requires `>= 2000` (2.0). Update to the actual minimum SDK version.
3. If MUSA does not provide `muGetErrorName` / `muGetErrorString`, implement `get_musa_error_message()` to return a static string or derive it from a local error table.

### Step 3: Fix context creation

In `quadrants/rhi/musa/musa_context.cpp`:

1. `muDevicePrimaryCtxRetain` may not exist in MUSA. If it does not, use `muCtxCreate` instead:

   ```cpp
   // Replace primary_context_retain with explicit context creation
   MUSADriver::get_instance().context_create(&context_, 0, device_);
   ```

2. Verify the attribute enum values in `musa_types.h` match the MUSA driver. The skeleton copied CUDA values. If MUSA uses different numeric values for `MU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`, `MU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X`, etc., update them.

3. Compute capability equivalent: MUSA may not use `major.minor` compute capability. If it exposes a different versioning scheme (e.g. `muDeviceGetAttribute(&arch, MU_DEVICE_ATTRIBUTE_ARCH, ...)`), adapt `compute_capability_` and `mcpu_` accordingly. The PTX target string in the JIT uses this value.

### Step 4: Decide the device-code format

MUSA can consume kernels in at least two ways:

#### Option A: PTX (preferred if supported)

If `muModuleLoadDataEx` accepts PTX strings, the existing `jit_musa.cpp` is almost correct. Verify:

- The LLVM target triple is `nvptx64-nvidia-cuda`.
- The `mcpu` string is `sm_XX` (e.g. `sm_80`). MUSA may report a CUDA-like compute capability.
- `muModuleLaunchKernel` accepts the same parameter layout as `cuLaunchKernel`.

If all of the above hold, only minor fixes in `jit_musa.cpp` are needed (error messages, file writer labels).

#### Option B: Native MUSA binary / `mcc`

If MUSA requires a native binary format:

1. Replace `compile_module_to_binary()` in `jit_musa.cpp`:
   - Emit LLVM IR to a temporary `.ll` file.
   - Invoke `mcc` (or the MUSA compiler) to produce a `.musa` / `.bin` / `.fatbin` file.
   - Read the binary and pass it to `muModuleLoadDataEx`.
2. Update `MusaBinaryCache` to store the binary object instead of PTX.
3. Update codegen:
   - If `mcc` cannot consume NVVM intrinsics, replace `Intrinsic::nvvm_read_ptx_sreg_*` with MUSA-specific intrinsics or inline assembly.
   - Replace `__nv_*` libdevice math calls with MUSA math library names.

### Step 5: Fill in the kernel launcher

The launcher (`quadrants/runtime/musa/kernel_launcher.cpp`) was copied from CUDA. Verify these call sites against the MUSA driver:

- `MUSADriver::get_instance().malloc_async(...)` and `mem_free_async(...)` — if MUSA has no mempool, the skeleton already falls back to sync alloc/free.
- `MUSADriver::get_instance().memcpy_*` — confirm directions and async variants exist.
- `MUSAContext::get_instance().launch(...)` — confirm `muModuleLaunchKernel` signature matches.

If MUSA does not support per-function dynamic shared-memory attributes, remove or no-op the `kernel_set_attribute` call in `musa_context.cpp`.

### Step 6: Graphs (optional)

The skeleton `GraphManager` returns `false` so all launches use the normal path. MUSA graph capture can be added later by mirroring `runtime/cuda/graph_manager.cpp`. Skip this for the initial bring-up.

### Step 7: `torch_musa` interop and DLPack

The Python side already accepts `device.type == "musa"` in `_func_base.py` and maps `Arch::musa` to `kDLExtDev` in `dlpack_funcs.cpp`.

With a real `torch_musa` installation:

1. Run `tests/python/test_musa_basics.py` (created by the skeleton).
2. Run `tests/python/test_to_torch_copy.py` with `qd.init(qd.musa)`.
3. If `torch.utils.dlpack.from_dlpack` does not understand `kDLExtDev`, either:
   - Patch the vendored `external/dlpack/include/dlpack/dlpack.h` to add `kDLMUSA = 17` (or next free code) and use it in `dlpack_funcs.cpp`, **or**
   - Coordinate with `torch_musa` to recognize `kDLExtDev` with a private device code.

### Step 8: Add MUSA runtime helpers to the LLVM runtime module

The CUDA backend links hand-written `.cu` files (e.g. `quadrants/runtime/llvm/runtime_module/cuda_runtime.cu`) into the LLVM runtime module. For MUSA, add equivalent `.cu`/`.musa` sources or reuse the CUDA ones if `mcc` accepts them.

At minimum the runtime module needs:

- `runtime_memory_allocate_aligned`
- `block_barrier`
- `gpu_parallel_range_for`
- Math/reduction helpers referenced by codegen (`reduce_add_f32`, `musa_shuffle_*`, etc.)

If MUSA accepts PTX, the existing CUDA runtime helpers may load unchanged. Otherwise translate them to MUSA.

## 5. Test plan

After the SDK is installed and the above steps are complete, run:

```bash
# Build
python -m pip install -e . --config-settings=cmake.args=-DQD_WITH_MUSA=ON -v

# Check availability
python -c "import quadrants as qd; print(qd.with_musa())"

# Smoke tests
python -m pytest tests/python/test_musa_basics.py -v

# Backend-agnostic tests on MUSA
python -m pytest tests/python/test_api.py tests/python/test_ndarray.py \
    tests/python/test_ad_basics.py tests/python/test_field.py \
    -v -k "musa or not arch"  # adjust filter as needed

# torch interop
python -m pytest tests/python/test_to_torch_copy.py -v
python -m pytest tests/python/test_torch_io.py -v

# Full suite (long)
python tests/run_tests.py --arch musa
```

Expected first-pass results:

- `test_musa_basics.py` should pass.
- Most `test_*.py` tests that pass on CUDA should pass on MUSA, modulo MUSA-specific limitations (graphs, certain intrinsics).

## 6. Known risks and mitigation

| Risk | How to detect | Mitigation |
|---|---|---|
| MUSA driver symbols differ from assumptions | `dlopen` fails or `nm -D` shows different names | Update `musa_driver_functions.inc.h` and `musa_types.h` |
| MUSA does not accept PTX | `muModuleLoadDataEx` returns an error | Switch JIT to native binary path via `mcc` |
| `muCtxCreate` instead of primary context | Crash in context creation | Replace `primary_context_retain` with `context_create` |
| Different compute-capability / arch versioning | Wrong `mcpu_`, kernel launch errors | Query MUSA-specific attributes and normalize to `sm_XX` |
| Missing mempool / async alloc APIs | `muMemAllocAsync` not found | Fall back to sync alloc/free (already stubbed) |
| `torch_musa` DLPack incompatibility | `from_dlpack` raises on `kDLExtDev` | Add `kDLMUSA` to vendored DLPack and update `dlpack_funcs.cpp` |
| libdevice / NVVM math mismatch | NaN or wrong results in kernels | Replace `__nv_*` with MUSA math names in codegen |

## 7. Suggested minimum viable bring-up order

1. Build with `QD_WITH_MUSA=ON` and fix compile errors.
2. Confirm `libmusa.so` loads and `muInit` / `muDeviceGetCount` work.
3. Get a trivial kernel (e.g. `a[i] = 1.0`) to compile and launch.
4. Pass a `torch_musa.Tensor` into a kernel.
5. Enable `to_torch(copy=False)` DLPack path.
6. Run the broader CUDA-equivalent test suite and fix failures.
7. (Later) Implement MUSA graph capture if needed.

## 8. Files most likely to need SDK-specific tuning

- `quadrants/rhi/musa/musa_types.h` — constants / enums
- `quadrants/rhi/musa/musa_driver_functions.inc.h` — symbol names
- `quadrants/rhi/musa/musa_driver.cpp` — library name, version check
- `quadrants/rhi/musa/musa_context.cpp` — context creation, attribute queries
- `quadrants/runtime/musa/jit_musa.cpp` — PTX vs native binary
- `quadrants/codegen/musa/codegen_musa.cpp` — intrinsics / math names
- `quadrants/runtime/llvm/runtime_module/` — MUSA runtime helpers

## 9. Appendix: assumed MUSA driver API surface

The skeleton assumes a CUDA-driver-compatible API surface. The following table maps CUDA names to the MUSA names used in the skeleton:

| CUDA | Skeleton MUSA name | Notes |
|---|---|---|
| `cuInit` | `muInit` | |
| `cuDeviceGetCount` | `muDeviceGetCount` | |
| `cuDeviceGetAttribute` | `muDeviceGetAttribute` | Verify enum values |
| `cuCtxCreate` / `cuDevicePrimaryCtxRetain` | `muCtxCreate` / `muDevicePrimaryCtxRetain` | Pick one that exists |
| `cuModuleLoadDataEx` | `muModuleLoadDataEx` | |
| `cuModuleGetFunction` | `muModuleGetFunction` | |
| `cuLaunchKernel` | `muModuleLaunchKernel` | Verify argument order |
| `cuMemAlloc` / `cuMemAllocAsync` | `muMemAlloc` / `muMemAllocAsync` | |
| `cuMemFree` / `cuMemFreeAsync` | `muMemFree` / `muMemFreeAsync` | |
| `cuMemcpyHtoD` / `cuMemcpyDtoH` / `cuMemcpyDtoD` | `muMemcpyHtoD` / `muMemcpyDtoH` / `muMemcpyDtoD` | |
| `cuStreamSynchronize` | `muStreamSynchronize` | |
| `cuPointerGetAttribute` | `muPointerGetAttribute` | Verify enum values |

If the real SDK differs, update the corresponding `.inc.h` file and rebuild.
