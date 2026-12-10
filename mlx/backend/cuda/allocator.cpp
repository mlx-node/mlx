// Copyright © 2025-2026 Apple Inc.

#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/utils.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/device.h"
#include "mlx/memory.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "mlx/backend/cuda/wddm.h"
#endif

#include <cuda_runtime.h>
#include <fmt/format.h>

#include <algorithm>
#include <cassert>
#include <fstream>
#include <limits>
#include <new>
#include <string>

namespace mlx::core {

namespace cu {

constexpr int page_size = 16384;

// Any allocations smaller than this will try to use the small pool
constexpr int small_block_size = 8;

// The small pool size in bytes. This should be a multiple of the host page
// size and small_block_size.
constexpr int small_pool_size = 4 * page_size;

bool supports_managed_memory() {
  static bool managed_memory = []() {
    int device_count = gpu::device_count();
    for (int i = 0; i < device_count; ++i) {
      auto& d = cu::device(i);
      // Empirically on Windows (and WSL) if there is no concurrentManagedAccess
      // the managed memory also does not work.
      // The same has been observed on NVIDIA Tegra, typically on Jetson Orin
      // Nano boards.
      // NVIDIA documentation describes Windows, WSL, and Tegra as having a
      // specific unified memory paradigm called "Limited unified memory
      // support", which corresponds to concurrentManagedAccess = 0.
      // See:
      //   https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html#table-unified-memory-levels
      //   https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html#um-legacy-devices
      if (!d.concurrent_managed_access()) {
        return false;
      }
    }
    return true;
  }();
  return managed_memory;
}

inline cudaError_t
try_unified_malloc(size_t size, void*& data, const char*& op_name) {
  data = nullptr;
  if (supports_managed_memory()) {
    op_name = "cudaMallocManaged(&data, size)";
    return cudaMallocManaged(&data, size);
  } else {
    op_name = "cudaMallocHost(&data, size)";
    return cudaMallocHost(&data, size);
  }
}

inline void* unified_malloc(size_t size) {
  void* data = nullptr;
  const char* op_name = nullptr;
  cudaError_t err = try_unified_malloc(size, data, op_name);
  check_cuda_error(op_name, err);
  return data;
}

// Save and restore the caller's current CUDA device while keeping
// Device::make_current()'s thread-local cache synchronized with CUDA.
class ScopedCudaDeviceGuard {
 public:
  // Multi-device save/restore mode for scopes that switch across devices.
  ScopedCudaDeviceGuard() {
    int dev = -1;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 &&
        dev < gpu::device_count()) {
      prev_device_ = dev;
      restore_ = true;
      cu::sync_current_device_cache(prev_device_);
    } else {
      cudaGetLastError();
      cu::sync_current_device_cache(-1);
    }
  }

  // Targeted mode: if target_device >= 0, explicitly switch to target_device
  // when the actual CUDA runtime device differs (even if Device::make_current()'s
  // thread-local cache is stale) and restore prev_device_ on exit. Passing
  // target_device < 0 (e.g. -1 for host/unified memory) is a no-op.
  explicit ScopedCudaDeviceGuard(int target_device) {
    if (target_device < 0) {
      return;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 &&
        dev < gpu::device_count()) {
      prev_device_ = dev;
      cu::sync_current_device_cache(prev_device_);
      if (prev_device_ != target_device) {
        cu::set_current_device(target_device);
        restore_ = true;
      }
    } else {
      cudaGetLastError();
      cu::set_current_device(target_device);
    }
  }

  explicit ScopedCudaDeviceGuard(bool) = delete;

  ~ScopedCudaDeviceGuard() {
    if (restore_ && prev_device_ >= 0) {
      if (cu::try_set_current_device(prev_device_) != cudaSuccess) {
        cudaGetLastError();
      }
    }
  }
  ScopedCudaDeviceGuard(const ScopedCudaDeviceGuard&) = delete;
  ScopedCudaDeviceGuard& operator=(const ScopedCudaDeviceGuard&) = delete;

 private:
  int prev_device_{-1};
  bool restore_{false};
};

inline cudaError_t unified_free(void* data) {
  if (supports_managed_memory()) {
    return cudaFree(data);
  } else {
    return cudaFreeHost(data);
  }
}

#if CUDART_VERSION >= 13000
inline cudaMemLocation cuda_mem_loc(int i) {
  cudaMemLocation loc;
  loc.type = cudaMemLocationTypeDevice;
  loc.id = i;
  return loc;
}
#else
inline int cuda_mem_loc(int i) {
  return i;
}
#endif // CUDART_VERSION >= 13000

SmallSizePool::SmallSizePool() {
  auto num_blocks = small_pool_size / small_block_size;
  buffer_ = new Block[num_blocks];
  next_free_ = buffer_;

  data_ = unified_malloc(small_pool_size);
  if (supports_managed_memory()) {
    int device_count = gpu::device_count();
    for (int i = 0; i < device_count; ++i) {
      if (device(i).concurrent_managed_access()) {
        auto loc = cuda_mem_loc(i);
        CHECK_CUDA_ERROR(cudaMemAdvise(
            data_, small_pool_size, cudaMemAdviseSetAccessedBy, loc));
      }
    }
  }

  auto curr = next_free_;
  for (size_t i = 1; i < num_blocks; ++i) {
    curr->next = buffer_ + i;
    curr = curr->next;
  }
  curr->next = nullptr;
}

SmallSizePool::~SmallSizePool() {
  unified_free(data_);
  delete[] buffer_;
}

CudaBuffer* SmallSizePool::malloc() {
  if (next_free_ == nullptr) {
    return nullptr;
  }
  Block* b = next_free_;
  uint64_t i = next_free_ - buffer_;
  next_free_ = next_free_->next;
  b->buf.data = static_cast<char*>(data_) + i * small_block_size;
  b->buf.size = small_block_size;
  b->buf.device = -1;
  b->buf.alloc_event = nullptr;
  b->buf.next_deferred = nullptr;
  return &b->buf;
}

void SmallSizePool::free(CudaBuffer* buf) {
  auto b = reinterpret_cast<Block*>(buf);
  b->next = next_free_;
  next_free_ = b;
}

bool SmallSizePool::in_pool(CudaBuffer* buf) {
  constexpr int num_blocks = (small_pool_size / small_block_size);
  auto b = reinterpret_cast<Block*>(buf);
  int64_t block_num = b - buffer_;
  return block_num >= 0 && block_num < num_blocks;
}

CudaAllocator::CudaAllocator()
    : buffer_cache_(
          page_size,
          [](CudaBuffer* buf) { return buf->size; },
          [this](CudaBuffer* buf) { free_cuda_buffer(buf); }
#ifdef _WIN32
          ,
          size_t(64ULL << 20)
#endif
          ),
      host_buffer_cache_(
          page_size,
          [](CudaBuffer* buf) { return buf->size; },
          [this](CudaBuffer* buf) { free_cuda_buffer(buf); }) {
  size_t free;
  CHECK_CUDA_ERROR(cudaMemGetInfo(&free, &total_memory_));
#ifdef _WIN32
  // On Windows WDDM unified-memory integrated GPUs (e.g. RTX Spark N1X),
  // cudaMemGetInfo may report only the small carved-out local segment (e.g.
  // 8 GiB) rather than the full unified physical RAM accessible via
  // cudaMallocAsync, causing premature buffer-cache eviction on large models.
  {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.integrated) {
      MEMORYSTATUSEX ms{};
      ms.dwLength = sizeof(ms);
      if (GlobalMemoryStatusEx(&ms) &&
          static_cast<size_t>(ms.ullTotalPhys) > total_memory_) {
        total_memory_ = static_cast<size_t>(ms.ullTotalPhys);
      }
    }
  }
#endif
  memory_limit_ = total_memory_ * 0.95;
  free_limit_ = total_memory_ - memory_limit_;
  max_pool_size_ = memory_limit_;
#ifdef _WIN32
  // Bound the freed-buffer cache on Windows WDDM so large unified-memory
  // machines retain prefill working buffers without hoarding idle RAM.
  max_pool_size_ = std::min(max_pool_size_, size_t(8ULL << 30));
#endif

  int device_count = gpu::device_count();
  free_streams_.resize(device_count);
  mem_pools_.resize(device_count);
  alloc_event_pool_.resize(device_count);
  {
    ScopedCudaDeviceGuard device_guard;
    for (int i = 0; i < device_count; ++i) {
      auto& d = device(i);
      if (d.memory_pools()) {
        free_streams_[i] = CudaStream(d);
        CHECK_CUDA_ERROR(cudaDeviceGetDefaultMemPool(&mem_pools_[i], i));
        alloc_event_pool_[i].reserve(kMaxPooledEvents);
      }
    }
  }
}

Buffer
CudaAllocator::malloc_async(size_t size, int device, cudaStream_t stream) {
  if (size == 0) {
    return Buffer{new CudaBuffer{nullptr, 0, -1, nullptr, nullptr}};
  }

  if (size <= small_block_size) {
    size = 8;
  } else if (size < page_size) {
    size = next_power_of_2(size);
  } else {
    size = page_size * ((size + page_size - 1) / page_size);
  }

  if (size <= small_block_size || stream == nullptr) {
    device = -1;
  }

  // Find available buffer from cache. On platforms without concurrent managed
  // access (e.g. Windows WDDM), keep pinned host buffers (device == -1)
  // separate from device-pool buffers (device >= 0) so GPU ops never silently
  // reuse host pinned memory and fresh host allocs never trigger stale D2H.
  const bool separate_host_cache = !supports_managed_memory();
  auto& active_cache = (separate_host_cache && device == -1)
      ? host_buffer_cache_
      : buffer_cache_;
  std::unique_lock lock(mutex_);
  CudaBuffer* buf = active_cache.reuse_from_cache(size);
  const bool reused = (buf != nullptr);
  cudaEvent_t stale_event = nullptr;
  if (reused) {
    if (buf->alloc_event && cudaEventQuery(buf->alloc_event) == cudaSuccess) {
      auto& pool = alloc_event_pool_[buf->device];
      if (pool.size() < kMaxPooledEvents) {
        pool.push_back(buf->alloc_event);
      } else {
        stale_event = buf->alloc_event;
      }
      buf->alloc_event = nullptr;
    }
  } else {
    const uint64_t frees_before_evict = free_completions_;
    // If we have a lot of memory pressure try to reclaim deferred frees and
    // cached buffers.
    auto saturating_add = [](size_t a, size_t b) {
      return a > std::numeric_limits<size_t>::max() - b
          ? std::numeric_limits<size_t>::max()
          : a + b;
    };
    auto compute_mem_required = [&]() {
      size_t total = saturating_add(active_memory_, cache_memory_locked());
      total = saturating_add(total, deferred_free_bytes_);
      return saturating_add(total, size);
    };

    auto limit = memory_limit_locked();
    size_t mem_required = compute_mem_required();
    if (deferred_frees_head_ != nullptr &&
        (mem_required > limit || deferred_free_bytes_ > free_limit_)) {
      drain_deferred_frees_with_lock(lock, /* keep_locked */ true);
      limit = memory_limit_locked();
      mem_required = compute_mem_required();
    }
    if (mem_required > limit) {
      size_t mem_to_free = mem_required - limit;
      size_t before = buffer_cache_.cache_size();
      buffer_cache_.release_cached_buffers(mem_to_free);
      size_t freed = before - buffer_cache_.cache_size();
      if (separate_host_cache && freed < mem_to_free) {
        host_buffer_cache_.release_cached_buffers(mem_to_free - freed);
      }
    }

    // Try the scalar pool first
    if (size <= small_block_size) {
      buf = scalar_pool_.malloc();
    }
    cudaEvent_t alloc_event = nullptr;
    const bool track_stream_order =
        (!buf && device >= 0 && mem_pools_[device]);
    if (track_stream_order && !alloc_event_pool_[device].empty()) {
      alloc_event = alloc_event_pool_[device].back();
      alloc_event_pool_[device].pop_back();
    }
    const uint64_t frees_before = free_completions_;
    const bool freed_during_evict = (frees_before != frees_before_evict);
    lock.unlock();
    if (!buf) {
      ScopedCudaDeviceGuard device_guard(device);
      void* data = nullptr;
      try {
        const char* op_name = nullptr;
        cudaError_t err =
            try_cuda_malloc_async(size, device, stream, data, op_name);
        if (err == cudaErrorMemoryAllocation ||
            (err == cudaSuccess && !data)) {
          lock.lock();
          if (free_completions_ == frees_before && in_flight_frees_ > 0) {
            wait_for_frees_locked(lock, [&] {
              return free_completions_ != frees_before ||
                  in_flight_frees_ == 0;
            });
          }
          if (deferred_frees_head_ != nullptr) {
            if (err != cudaSuccess) {
              cudaGetLastError();
            }
            drain_deferred_frees_with_lock(lock, /* keep_locked */ true);
            cudaGetLastError();
            if (free_completions_ == frees_before && in_flight_frees_ > 0) {
              wait_for_frees_locked(lock, [&] {
                return free_completions_ != frees_before ||
                    in_flight_frees_ == 0;
              });
            }
          }
          const bool freed_since_attempt = (free_completions_ != frees_before);
          lock.unlock();
          bool should_retry = freed_since_attempt;
          if (device >= 0 && mem_pools_[device]) {
            if (!should_retry && freed_during_evict) {
              if (err != cudaSuccess) {
                cudaGetLastError();
              }
              cudaError_t q = cudaStreamQuery(free_streams_[device]);
              if (q == cudaSuccess) {
                should_retry = true;
              } else {
                cudaGetLastError();
              }
            }
          } else if (freed_since_attempt || freed_during_evict) {
            if (err != cudaSuccess) {
              cudaGetLastError();
            }
            ScopedCudaDeviceGuard trim_guard;
            for (size_t i = 0; i < mem_pools_.size(); ++i) {
              if (mem_pools_[i]) {
                if (cu::try_set_current_device(static_cast<int>(i)) !=
                    cudaSuccess) {
                  cudaGetLastError();
                  continue;
                }
                cudaError_t q = cudaStreamQuery(free_streams_[i]);
                if (q == cudaSuccess) {
                  if (cudaMemPoolTrimTo(mem_pools_[i], 0) == cudaSuccess) {
                    should_retry = true;
                  } else {
                    cudaGetLastError();
                  }
                } else {
                  cudaGetLastError();
                }
              }
            }
          }
          if (should_retry) {
            cudaGetLastError();
            err = try_cuda_malloc_async(size, device, stream, data, op_name);
          }
        }
        check_cuda_error(op_name, err);
        if (!data) {
          std::ostringstream msg;
          msg << "[malloc] Unable to allocate " << size << " bytes.";
          throw std::runtime_error(msg.str());
        }
        if (track_stream_order) {
          if (!alloc_event) {
            cudaEvent_t created = nullptr;
            CHECK_CUDA_ERROR(
                cudaEventCreateWithFlags(&created, cudaEventDisableTiming));
            alloc_event = created;
          }
          CHECK_CUDA_ERROR(cudaEventRecord(alloc_event, stream));
        }
        buf = new CudaBuffer{data, size, device, alloc_event, nullptr};
      } catch (...) {
        if (lock.owns_lock()) {
          lock.unlock();
        }
        if (data) {
          cuda_free_async(data, device, stream);
        }
        if (alloc_event) {
          cudaEventDestroy(alloc_event);
        }
        throw;
      }
    }
    lock.lock();

    // If any cuda memory pool has too much reserved memory, clear some
    // memory from the cache. This prevents graph / kernel execution failing
    // from OOM
    if (buffer_cache_.cache_size() > 0 || deferred_frees_head_ != nullptr) {
      for (auto p : mem_pools_) {
        if (p) {
          size_t used = 0;
          CHECK_CUDA_ERROR(cudaMemPoolGetAttribute(
              p, cudaMemPoolAttrReservedMemCurrent, &used));
          if (used > (total_memory_ - free_limit_)) {
            if (deferred_frees_head_ != nullptr) {
              drain_deferred_frees_with_lock(lock, /* keep_locked */ true);
            }
            if (buffer_cache_.cache_size() > 0) {
              buffer_cache_.release_cached_buffers(free_limit_);
            }
            break;
          }
        }
      }
    }
  }
  active_memory_ += buf->size;
  peak_memory_ = std::max(active_memory_, peak_memory_);

  // Maintain the cache below the requested limit (releases outside mutex_).
  trim_cache_with_lock(lock, 0, /* use_max_pool_size */ true);
  if (stale_event) {
    cudaEventDestroy(stale_event);
  }
  // Copy to unified memory here if the buffer is not on the right device.
  try {
    if (buf->device >= 0 && buf->device != device) {
      move_to_unified_memory(*buf, stream);
    } else if (
        reused && buf->alloc_event && stream && mem_pools_[buf->device]) {
      // A recycled buffer whose allocation stream has not completed yet must
      // be ordered before any work on a potentially different reusing stream.
      // cudaEventQuery and cudaStreamWaitEvent do not require switching the
      // current CUDA device.
      cudaError_t q = cudaEventQuery(buf->alloc_event);
      if (q == cudaErrorNotReady) {
        CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream, buf->alloc_event, 0));
      } else if (q != cudaSuccess) {
        CHECK_CUDA_ERROR(q);
      }
    }
  } catch (...) {
    std::unique_lock err_lock(mutex_);
    active_memory_ -= buf->size;
    if (scalar_pool_.in_pool(buf)) {
      scalar_pool_.free(buf);
    } else {
      CudaBuffer* one = buf;
      release_detached_batch(err_lock, &one, 1, /* keep_locked */ false);
    }
    throw;
  }
#ifndef NDEBUG
  track_allocation(buf->data, size);
#endif
  return Buffer{buf};
}

Buffer CudaAllocator::malloc(size_t size) {
  return malloc_async(size, -1, nullptr);
}

void CudaAllocator::free(Buffer buffer) {
  auto* buf = static_cast<CudaBuffer*>(buffer.ptr());
  if (!buf) {
    return;
  }
  if (buf->size == 0) {
    delete buf;
    return;
  }

#ifndef NDEBUG
  untrack_allocation(buf->data);
#endif

  std::unique_lock lock(mutex_);
  active_memory_ -= buf->size;
  auto release_direct = [&]() {
    if (scalar_pool_.in_pool(buf)) {
      scalar_pool_.free(buf);
    } else {
      CudaBuffer* one = buf;
      release_detached_batch(lock, &one, 1, /* keep_locked */ false);
    }
  };
  if (max_pool_size_ == 0 || buf->size > max_pool_size_) {
    release_direct();
    return;
  }
  const bool is_host = !supports_managed_memory() && buf->device == -1;
  const uint64_t seq = ++lru_seq_;
  const bool recycled = is_host ? host_buffer_cache_.recycle_to_cache(buf, seq)
                                : buffer_cache_.recycle_to_cache(buf, seq);
  if (!recycled) {
    release_direct();
    return;
  }
  trim_cache_with_lock(lock, 0, /* use_max_pool_size */ true);
}

size_t CudaAllocator::size(Buffer buffer) const {
  auto* buf = static_cast<CudaBuffer*>(buffer.ptr());
  if (!buf) {
    return 0;
  }
  return buf->size;
}

void CudaAllocator::move_to_unified_memory(
    CudaBuffer& buf,
    cudaStream_t stream) {
  if (buf.device == -1) {
    return;
  }
  void* data = unified_malloc(buf.size);
  cudaMemcpyKind kind =
      supports_managed_memory() ? cudaMemcpyDefault : cudaMemcpyDeviceToHost;
  const bool async_copy = (stream && mem_pools_[buf.device]);
  cudaError_t free_err = cudaSuccess;
  try {
    if (async_copy) {
      if (buf.alloc_event) {
        // Cross-device event query/wait does not require switching the
        // current CUDA device.
        cudaError_t q = cudaEventQuery(buf.alloc_event);
        if (q == cudaErrorNotReady) {
          CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream, buf.alloc_event, 0));
        } else if (q != cudaSuccess) {
          CHECK_CUDA_ERROR(q);
        }
      }
      CHECK_CUDA_ERROR(cudaMemcpyAsync(data, buf.data, buf.size, kind, stream));
      free_err = cuda_free_async(buf.data, buf.device, stream);
    } else {
      if (buf.alloc_event) {
        cudaError_t q = cudaEventQuery(buf.alloc_event);
        if (q == cudaErrorNotReady) {
          CHECK_CUDA_ERROR(cudaEventSynchronize(buf.alloc_event));
        } else if (q != cudaSuccess) {
          CHECK_CUDA_ERROR(q);
        }
      }
      CHECK_CUDA_ERROR(cudaMemcpy(data, buf.data, buf.size, kind));
      free_err = cuda_free_async(buf.data, buf.device);
    }
  } catch (...) {
    unified_free(data);
    throw;
  }
  if (free_err == cudaSuccess) {
    if (buf.alloc_event) {
      cudaEventDestroy(buf.alloc_event);
      buf.alloc_event = nullptr;
    }
  } else {
    if (async_copy) {
      cudaStreamSynchronize(stream);
    }
    cudaGetLastError();
    auto* orphan = new (std::nothrow) CudaBuffer{
        buf.data, buf.size, buf.device, buf.alloc_event, nullptr};
    if (!orphan) {
      unified_free(data);
      throw std::bad_alloc();
    }
    {
      std::lock_guard lock(mutex_);
      defer_unfreed_locked(&orphan, 1);
    }
    buf.alloc_event = nullptr;
  }
#ifndef NDEBUG
  swap_allocation(buf.data, data);
#endif
  buf.data = data;
  buf.device = -1;
}

void CudaAllocator::move_to_device_memory(
    CudaBuffer& buf,
    CommandEncoder& encoder) {
  // Allocate device buffer and copy to it.
  int device = encoder.device().cuda_device();
  ScopedCudaDeviceGuard device_guard(device);
  void* dbuf = cuda_malloc_async(buf.size, device, encoder.stream());
  if (mem_pools_[device]) { // async malloc is used
    CHECK_CUDA_ERROR(cudaMemcpyAsync(
        dbuf, buf.data, buf.size, cudaMemcpyHostToDevice, encoder.stream()));
    cuda_free_async(buf.data, buf.device, encoder.stream());
    encoder.synchronize();
  } else {
    CHECK_CUDA_ERROR(
        cudaMemcpy(dbuf, buf.data, buf.size, cudaMemcpyHostToDevice));
    cuda_free_async(buf.data, buf.device);
  }
#ifndef NDEBUG
  swap_allocation(buf.data, dbuf);
#endif
  buf.data = dbuf;
  buf.device = device;
}

// This must be called with mutex_ acquired
void CudaAllocator::free_cuda_buffer(CudaBuffer* buf) {
  if (scalar_pool_.in_pool(buf)) {
    scalar_pool_.free(buf);
    return;
  }
  CompletedEvent completed[1];
  size_t completed_count = 0;
  if (try_release_cuda_buffer(buf, completed, completed_count)) {
    ++free_completions_;
    if (free_waiters_ > 0) {
      free_cv_.notify_all();
    }
  } else {
    defer_unfreed_locked(&buf, 1);
  }
  if (completed_count > 0) {
    cudaEvent_t overflow[1];
    size_t overflow_count = 0;
    recycle_completed_events_locked(
        completed, completed_count, overflow, overflow_count);
    for (size_t i = 0; i < overflow_count; ++i) {
      cudaEventDestroy(overflow[i]);
    }
  }
}

cudaError_t CudaAllocator::try_cuda_malloc_async(
    size_t size,
    int device,
    cudaStream_t stream,
    void*& data,
    const char*& op_name) {
  data = nullptr;
  if (device == -1) {
    return try_unified_malloc(size, data, op_name);
  }
  cu::device(device).make_current();
  if (mem_pools_[device]) { // supports memory pools
    op_name = "cudaMallocAsync(&data, size, stream)";
    return cudaMallocAsync(&data, size, stream);
  }
  op_name = "cudaMalloc(&data, size)";
  return cudaMalloc(&data, size);
}

void* CudaAllocator::cuda_malloc_async(
    size_t size,
    int device,
    cudaStream_t stream) {
  void* data = nullptr;
  const char* op_name = nullptr;
  cudaError_t err = try_cuda_malloc_async(size, device, stream, data, op_name);
  check_cuda_error(op_name, err);
  if (!data) {
    std::ostringstream msg;
    msg << "[malloc] Unable to allocate " << size << " bytes.";
    throw std::runtime_error(msg.str());
  }
  return data;
}

cudaError_t CudaAllocator::cuda_free_async(
    void* data,
    int device,
    cudaStream_t stream) {
  if (device == -1) {
    return unified_free(data);
  } else {
    // Free asynchronously when memory pools is supported.
    if (mem_pools_[device]) {
      if (!stream) {
        stream = free_streams_[device];
      }
      return cudaFreeAsync(data, stream);
    } else {
      return cudaFree(data);
    }
  }
}

size_t CudaAllocator::get_active_memory() const {
  std::lock_guard lock(mutex_);
  return active_memory_;
}

size_t CudaAllocator::get_peak_memory() const {
  std::lock_guard lock(mutex_);
  return peak_memory_;
}

void CudaAllocator::reset_peak_memory() {
  std::lock_guard lock(mutex_);
  peak_memory_ = 0;
}

size_t CudaAllocator::get_memory_limit() {
  std::lock_guard lock(mutex_);
  return memory_limit_locked();
}

bool CudaAllocator::over_memory_limit() {
  std::lock_guard lock(mutex_);
  return active_memory_ > memory_limit_locked();
}

size_t CudaAllocator::memory_limit_locked() {
#ifdef _WIN32
  int device = default_device().index;
  return std::min(
      memory_limit_, get_wddm_memory_limit(device, mem_pools_[device]));
#else
  return memory_limit_;
#endif
}

size_t CudaAllocator::set_memory_limit(size_t limit) {
  std::lock_guard lock(mutex_);
  std::swap(limit, memory_limit_);
  return limit;
}

size_t CudaAllocator::get_cache_memory() const {
  std::lock_guard lock(mutex_);
  return cache_memory_locked();
}

void CudaAllocator::recycle_completed_events_locked(
    const CompletedEvent* events,
    size_t count,
    cudaEvent_t* overflow,
    size_t& overflow_count) {
  overflow_count = 0;
  for (size_t i = 0; i < count; ++i) {
    auto& pool = alloc_event_pool_[events[i].device];
    if (pool.size() < kMaxPooledEvents) {
      pool.push_back(events[i].event);
    } else {
      overflow[overflow_count++] = events[i].event;
    }
  }
}

void CudaAllocator::defer_unfreed_locked(
    CudaBuffer* const* bufs,
    size_t count) noexcept {
  for (size_t i = 0; i < count; ++i) {
    CudaBuffer* buf = bufs[i];
    buf->next_deferred = nullptr;
    if (deferred_frees_tail_) {
      deferred_frees_tail_->next_deferred = buf;
    } else {
      deferred_frees_head_ = buf;
    }
    deferred_frees_tail_ = buf;
    assert(
        buf->size <=
        std::numeric_limits<size_t>::max() - deferred_free_bytes_);
    deferred_free_bytes_ += buf->size;
  }
}

size_t CudaAllocator::drain_deferred_frees_with_lock(
    std::unique_lock<std::mutex>& lock,
    bool keep_locked) {
  CudaBuffer* list = deferred_frees_head_;
  deferred_frees_head_ = nullptr;
  deferred_frees_tail_ = nullptr;
  deferred_free_bytes_ = 0;
  if (!list) {
    if (!keep_locked && lock.owns_lock()) {
      lock.unlock();
    }
    return 0;
  }
  size_t total_freed = 0;
  CudaBuffer* batch[kEvictBatchSize];
  while (list) {
    size_t batch_count = 0;
    while (list && batch_count < kEvictBatchSize) {
      CudaBuffer* cur = list;
      list = cur->next_deferred;
      cur->next_deferred = nullptr;
      batch[batch_count++] = cur;
    }
    const bool more = (list != nullptr);
    total_freed += release_detached_batch(
        lock, batch, batch_count, /* keep_locked */ more || keep_locked);
  }
  return total_freed;
}

bool CudaAllocator::try_release_cuda_buffer(
    CudaBuffer* buf,
    CompletedEvent* completed,
    size_t& completed_count) noexcept {
  cudaEvent_t ev = buf->alloc_event;
  bool event_completed = false;
  if (ev) {
    assert(buf->device >= 0);
    cudaError_t q = cudaEventQuery(ev);
    if (q == cudaSuccess) {
      event_completed = true;
    } else if (q == cudaErrorNotReady) {
      // Cross-device stream wait does not require switching current device.
      if (cudaStreamWaitEvent(free_streams_[buf->device], ev, 0) !=
          cudaSuccess) {
        return false;
      }
    } else {
      // Real CUDA error on event query; preserve ordering and buf ownership.
      return false;
    }
  }
  if (cuda_free_async(buf->data, buf->device) != cudaSuccess) {
    if (event_completed) {
      completed[completed_count++] = {buf->device, ev};
      buf->alloc_event = nullptr;
    }
    return false;
  }
  if (ev) {
    if (event_completed) {
      completed[completed_count++] = {buf->device, ev};
    } else {
      cudaEventDestroy(ev);
    }
    buf->alloc_event = nullptr;
  }
  delete buf;
  return true;
}

size_t CudaAllocator::release_cuda_buffers_unlocked(
    CudaBuffer* const* bufs,
    size_t count,
    CompletedEvent* completed,
    size_t& completed_count,
    CudaBuffer** unfreed,
    size_t& unfreed_count) noexcept {
  completed_count = 0;
  unfreed_count = 0;
  size_t freed_bytes = 0;
  for (size_t i = 0; i < count; ++i) {
    CudaBuffer* buf = bufs[i];
    const size_t sz = buf->size;
    if (try_release_cuda_buffer(buf, completed, completed_count)) {
      freed_bytes += sz;
    } else {
      unfreed[unfreed_count++] = buf;
    }
  }
  return freed_bytes;
}

size_t CudaAllocator::release_detached_batch(
    std::unique_lock<std::mutex>& lock,
    CudaBuffer* const* bufs,
    size_t count,
    bool keep_locked) {
  if (count == 0) {
    if (!keep_locked && lock.owns_lock()) {
      lock.unlock();
    }
    return 0;
  }
  assert(count <= kEvictBatchSize);
  CompletedEvent completed[kEvictBatchSize];
  size_t completed_count = 0;
  CudaBuffer* unfreed[kEvictBatchSize];
  size_t unfreed_count = 0;
  size_t freed_bytes = 0;
  ++in_flight_frees_;
  lock.unlock();
  struct InFlightFreeGuard {
    CudaAllocator& self;
    std::unique_lock<std::mutex>& lock;
    CompletedEvent* completed;
    size_t& completed_count;
    CudaBuffer** unfreed;
    size_t& unfreed_count;
    size_t& freed_bytes;
    bool keep_locked;
    ~InFlightFreeGuard() {
      cudaEvent_t overflow[kEvictBatchSize];
      size_t overflow_count = 0;
      lock.lock();
      self.recycle_completed_events_locked(
          completed, completed_count, overflow, overflow_count);
      self.defer_unfreed_locked(unfreed, unfreed_count);
      if (freed_bytes > 0) {
        ++self.free_completions_;
      }
      assert(self.in_flight_frees_ > 0);
      --self.in_flight_frees_;
      if (self.free_waiters_ > 0 &&
          (freed_bytes > 0 || self.in_flight_frees_ == 0)) {
        self.free_cv_.notify_all();
      }
      if (!keep_locked) {
        lock.unlock();
      }
      for (size_t i = 0; i < overflow_count; ++i) {
        cudaEventDestroy(overflow[i]);
      }
    }
  } guard{
      *this,
      lock,
      completed,
      completed_count,
      unfreed,
      unfreed_count,
      freed_bytes,
      keep_locked};
  freed_bytes = release_cuda_buffers_unlocked(
      bufs, count, completed, completed_count, unfreed, unfreed_count);
  return freed_bytes;
}

size_t CudaAllocator::trim_cache_with_lock(
    std::unique_lock<std::mutex>& lock,
    size_t target_bytes,
    bool use_max_pool_size,
    bool drain_deferred) {
  auto limit = [&]() {
    return use_max_pool_size ? max_pool_size_ : target_bytes;
  };
  size_t total_freed = 0;
  if (drain_deferred && deferred_frees_head_) {
    total_freed +=
        drain_deferred_frees_with_lock(lock, /* keep_locked */ true);
  }
  size_t current = cache_memory_locked();
  if (current <= limit()) {
    lock.unlock();
    return total_freed;
  }
  CudaBuffer* batch[kEvictBatchSize];
  const size_t initial_excess = current - limit();
  size_t popped_bytes = 0;

  while (popped_bytes < initial_excess && cache_memory_locked() > limit()) {
    const size_t need = std::min(
        initial_excess - popped_bytes, cache_memory_locked() - limit());
    size_t batch_count = 0;
    size_t batch_popped = 0;
    while (batch_popped < need && batch_count < kEvictBatchSize &&
           (!buffer_cache_.empty() || !host_buffer_cache_.empty())) {
      size_t sz = 0;
      CudaBuffer* victim = nullptr;
      if (supports_managed_memory() || host_buffer_cache_.empty() ||
          (!buffer_cache_.empty() &&
           buffer_cache_.tail_lru_seq() <
               host_buffer_cache_.tail_lru_seq())) {
        victim = buffer_cache_.pop_oldest_one(sz);
      } else {
        victim = host_buffer_cache_.pop_oldest_one(sz);
      }
      if (!victim) {
        break;
      }
      batch_popped += sz;
      if (scalar_pool_.in_pool(victim)) {
        scalar_pool_.free(victim);
        total_freed += sz;
      } else {
        batch[batch_count++] = victim;
      }
    }
    popped_bytes += batch_popped;
    const bool done = (popped_bytes >= initial_excess) ||
        (cache_memory_locked() <= limit()) ||
        (buffer_cache_.empty() && host_buffer_cache_.empty());
    if (batch_count > 0) {
      total_freed += release_detached_batch(
          lock, batch, batch_count, /* keep_locked */ !done);
      if (done) {
        return total_freed;
      }
    } else if (done) {
      break;
    }
  }
  if (lock.owns_lock()) {
    lock.unlock();
  }
  return total_freed;
}

size_t CudaAllocator::set_cache_limit(size_t limit) {
  std::unique_lock lk(mutex_);
  std::swap(limit, max_pool_size_);
  trim_cache_with_lock(
      lk, 0, /* use_max_pool_size */ true, /* drain_deferred */ true);
  return limit;
}

size_t CudaAllocator::trim_cache(size_t target_bytes) {
  std::unique_lock lk(mutex_);
  return trim_cache_with_lock(
      lk,
      target_bytes,
      /* use_max_pool_size */ false,
      /* drain_deferred */ true);
}

void CudaAllocator::clear_cache() {
  {
    std::unique_lock lk(mutex_);
    buffer_cache_.clear();
    host_buffer_cache_.clear();
    if (in_flight_frees_ > 0) {
      wait_for_frees_locked(lk, [this] { return in_flight_frees_ == 0; });
    }
    drain_deferred_frees_with_lock(lk, /* keep_locked */ true);
    if (in_flight_frees_ > 0) {
      wait_for_frees_locked(lk, [this] { return in_flight_frees_ == 0; });
    }
  }
  ScopedCudaDeviceGuard device_guard;
  for (size_t i = 0; i < mem_pools_.size(); ++i) {
    if (mem_pools_[i]) {
      cu::device(static_cast<int>(i)).make_current();
      CHECK_CUDA_ERROR(cudaStreamSynchronize(free_streams_[i]));
      CHECK_CUDA_ERROR(cudaMemPoolTrimTo(mem_pools_[i], 0));
    }
  }
}

CudaAllocator& allocator() {
  static auto* allocator_ = []() {
    // Ensure scheduler is created before allocator.
    scheduler::scheduler();
    // By creating the |allocator_| on heap, the destructor of CudaAllocator
    // will not be called on exit and buffers in the cache will be leaked. This
    // can save some time at program exit.
    return new CudaAllocator();
  }();
  return *allocator_;
}

allocator::Data malloc_async(size_t size, CommandEncoder& encoder) {
  encoder.add_graph_bytes(size);
  return allocator::Data(
      allocator().malloc_async(
          size, encoder.device().cuda_device(), encoder.stream()));
}

} // namespace cu

namespace allocator {

Allocator& allocator() {
  return cu::allocator();
}

void* Buffer::raw_ptr() {
  if (!ptr_) {
    return nullptr;
  }
  auto& cbuf = *static_cast<cu::CudaBuffer*>(ptr_);
  cu::allocator().move_to_unified_memory(cbuf);
  return cbuf.data;
}

bool can_reuse_alien_buffer(void* ptr) {
  return true;
}

bool over_memory_limit() {
  return cu::allocator().over_memory_limit();
}

size_t max_reusable_size(size_t size) {
  constexpr size_t extra_bytes = 16384;
  return size <= std::numeric_limits<size_t>::max() - extra_bytes
      ? size + extra_bytes
      : std::numeric_limits<size_t>::max();
}

void move_to_device_memory(Buffer buffer, StreamOrDevice s_) {
  if (!buffer.ptr()) {
    return;
  }
  cu::CudaBuffer& buf = *static_cast<cu::CudaBuffer*>(buffer.ptr());
  if (buf.device != -1) { // already on device memory
    return;
  }
  if (buf.size < cu::page_size) { // small buffers are cheap to read over PCIe
    return;
  }
  Stream s = to_stream(s_);
  if (s.device.type != Device::gpu) {
    return;
  }
  cu::allocator().move_to_device_memory(buf, cu::get_command_encoder(s));
}

} // namespace allocator

size_t get_active_memory() {
  return cu::allocator().get_active_memory();
}
size_t get_peak_memory() {
  return cu::allocator().get_peak_memory();
}
void reset_peak_memory() {
  return cu::allocator().reset_peak_memory();
}
size_t set_memory_limit(size_t limit) {
  return cu::allocator().set_memory_limit(limit);
}
size_t get_memory_limit() {
  return cu::allocator().get_memory_limit();
}
size_t get_cache_memory() {
  return cu::allocator().get_cache_memory();
}
size_t set_cache_limit(size_t limit) {
  return cu::allocator().set_cache_limit(limit);
}
size_t trim_cache(size_t target_bytes) {
  return cu::allocator().trim_cache(target_bytes);
}
void clear_cache() {
  cu::allocator().clear_cache();
}

// Not supported in CUDA.
size_t set_wired_limit(size_t) {
  return 0;
}

} // namespace mlx::core
