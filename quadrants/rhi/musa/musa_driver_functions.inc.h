// clang-format off

// Driver
PER_MUSA_FUNCTION(init, muInit, int);

// Device management
PER_MUSA_FUNCTION(device_get_count, muDeviceGetCount, int *);
PER_MUSA_FUNCTION(device_get, muDeviceGet, void *, void *);
PER_MUSA_FUNCTION(device_get_name, muDeviceGetName, char *, int, void *);
PER_MUSA_FUNCTION(device_get_attribute, muDeviceGetAttribute, int *, uint32, void *);
PER_MUSA_FUNCTION(device_get_default_mem_pool, muDeviceGetDefaultMemPool, void **, void *);

// Context management
PER_MUSA_FUNCTION(context_create, muCtxCreate, void **, uint32, void *);
PER_MUSA_FUNCTION(context_set_current, muCtxSetCurrent, void *);
PER_MUSA_FUNCTION(context_get_current, muCtxGetCurrent, void **);
PER_MUSA_FUNCTION(primary_context_retain, muDevicePrimaryCtxRetain, void **, int);
PER_MUSA_FUNCTION(context_set_limit, muCtxSetLimit, int, std::size_t);

// Stream management
PER_MUSA_FUNCTION(stream_create, muStreamCreate, void **, uint32);
PER_MUSA_FUNCTION(stream_destroy, muStreamDestroy, void *);

// Memory management
PER_MUSA_FUNCTION(memcpy_host_to_device, muMemcpyHtoD, void *, void *, std::size_t);
PER_MUSA_FUNCTION(memcpy_device_to_host, muMemcpyDtoH, void *, void *, std::size_t);
PER_MUSA_FUNCTION(memcpy_device_to_device, muMemcpyDtoD, void *, void *, std::size_t);
PER_MUSA_FUNCTION(memcpy_host_to_device_async, muMemcpyHtoDAsync, void *, void *, std::size_t, void *);
PER_MUSA_FUNCTION(memcpy_device_to_host_async, muMemcpyDtoHAsync, void *, void *, std::size_t, void *);
PER_MUSA_FUNCTION(malloc, muMemAlloc, void **, std::size_t);
PER_MUSA_FUNCTION(malloc_managed, muMemAllocManaged, void **, std::size_t, uint32);
PER_MUSA_FUNCTION(malloc_async_impl, muMemAllocAsync, void **, std::size_t, void *);
PER_MUSA_FUNCTION(memset, muMemsetD8, void *, uint8, std::size_t);
PER_MUSA_FUNCTION(memsetd32, muMemsetD32, void *, uint32, std::size_t);
PER_MUSA_FUNCTION(mem_free, muMemFree, void *);
PER_MUSA_FUNCTION(mem_free_async_impl, muMemFreeAsync, void *, void *);
PER_MUSA_FUNCTION(mem_alloc_host, muMemAllocHost, void **, std::size_t);
PER_MUSA_FUNCTION(mem_free_host, muMemFreeHost, void *);
PER_MUSA_FUNCTION(mem_get_info, muMemGetInfo, std::size_t *, std::size_t *);
PER_MUSA_FUNCTION(mem_get_attribute, muPointerGetAttribute, void *, uint32, void *);
PER_MUSA_FUNCTION(mem_pool_set_attribute, muMemPoolSetAttribute, void *, uint32, void *);
PER_MUSA_FUNCTION(mem_pool_trim_to, muMemPoolTrimTo, void *, std::size_t);

// Module and kernels
PER_MUSA_FUNCTION(module_get_function, muModuleGetFunction, void **, void *, const char *);
PER_MUSA_FUNCTION(module_load_data_ex, muModuleLoadDataEx, void **, const char *, uint32, uint32 *, void **);
PER_MUSA_FUNCTION(launch_kernel, muModuleLaunchKernel, void *, uint32, uint32, uint32, uint32, uint32, uint32, uint32, void *, void **, void **);
PER_MUSA_FUNCTION(kernel_get_attribute, muFuncGetAttribute, int *, uint32, void *);
PER_MUSA_FUNCTION(kernel_set_attribute, muFuncSetAttribute, void *, uint32, int);

// Context / stream synchronization
PER_MUSA_FUNCTION(context_synchronize, muCtxSynchronize);
PER_MUSA_FUNCTION(stream_synchronize, muStreamSynchronize, void *);

// Event management
PER_MUSA_FUNCTION(event_create, muEventCreate, void **, uint32);
PER_MUSA_FUNCTION(event_destroy, muEventDestroy, void *);
PER_MUSA_FUNCTION(event_record, muEventRecord, void *, void *);
PER_MUSA_FUNCTION(event_synchronize, muEventSynchronize, void *);
PER_MUSA_FUNCTION(stream_wait_event, muStreamWaitEvent, void *, void *, uint32);
PER_MUSA_FUNCTION(event_elapsed_time, muEventElapsedTime, float *, void *, void *);

// clang-format on
