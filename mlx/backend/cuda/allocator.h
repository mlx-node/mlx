// Copyright © 2025 Apple Inc.

#pragma once

#include "mlx/allocator.h"
#include "mlx/backend/common/buffer_cache.h"
#include "mlx/backend/cuda/cuda_utils.h"

#include <condition_variable>
#include <cstdint>
#include <cuda_runtime.h>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

namespace mlx::core::cu {

class CommandEncoder;

using allocator::Buffer;

// Stores cuda-managed unified memory.
struct CudaBuffer {
  void* data;
  size_t size;
  int device; // -1 for managed
  cudaEvent_t alloc_event;
  CudaBuffer* next_deferred;
};

class SmallSizePool {
 private:
  union Block {
    Block* next;
    CudaBuffer buf;
  };

  Block* buffer_{nullptr};
  void* data_{nullptr};
  Block* next_free_{nullptr};

 public:
  SmallSizePool();
  ~SmallSizePool();

  SmallSizePool(const SmallSizePool&) = delete;
  SmallSizePool& operator=(const SmallSizePool&) = delete;

  CudaBuffer* malloc();
  void free(CudaBuffer* buf);
  bool in_pool(CudaBuffer* buf);
};

class CudaAllocator : public allocator::Allocator {
 public:
  Buffer malloc(size_t size) override;
  Buffer malloc_async(size_t size, int device, cudaStream_t stream);
  void free(Buffer buffer) override;
  size_t size(Buffer buffer) const override;

  // Replace the memory of |buf| with unified memory (managed memory or pinned
  // host memory), and copy the data over. Pass |stream| to copy asynchronously.
  void move_to_unified_memory(CudaBuffer& buf, cudaStream_t stream = nullptr);

  // Replace the memory of |buf| with memory on |device| and copy the data
  // over synchronously.
  void move_to_device_memory(CudaBuffer& buf, CommandEncoder& encoder);

  size_t get_active_memory() const;
  size_t get_peak_memory() const;
  void reset_peak_memory();
  size_t get_memory_limit();
  bool over_memory_limit();
  size_t set_memory_limit(size_t limit);
  size_t get_cache_memory() const;
  size_t set_cache_limit(size_t limit);
  size_t trim_cache(size_t target_bytes);
  void clear_cache();

 private:
  struct CompletedEvent {
    int device;
    cudaEvent_t event;
  };
  static constexpr size_t kMaxPooledEvents = 256;
  static constexpr size_t kEvictBatchSize = 64;

  size_t memory_limit_locked();
  size_t cache_memory_locked() const {
    return buffer_cache_.cache_size() + host_buffer_cache_.cache_size();
  }
  size_t trim_cache_with_lock(
      std::unique_lock<std::mutex>& lock,
      size_t target_bytes,
      bool use_max_pool_size,
      bool drain_deferred = false);
  void recycle_completed_events_locked(
      const CompletedEvent* events,
      size_t count,
      cudaEvent_t* overflow,
      size_t& overflow_count);
  void defer_unfreed_locked(CudaBuffer* const* bufs, size_t count) noexcept;
  size_t drain_deferred_frees_with_lock(
      std::unique_lock<std::mutex>& lock,
      bool keep_locked);
  template <typename Pred>
  void wait_for_frees_locked(std::unique_lock<std::mutex>& lock, Pred&& pred) {
    ++free_waiters_;
    struct WaiterGuard {
      size_t& count;
      ~WaiterGuard() {
        --count;
      }
    } guard{free_waiters_};
    free_cv_.wait(lock, std::forward<Pred>(pred));
  }
  bool try_release_cuda_buffer(
      CudaBuffer* buf,
      CompletedEvent* completed,
      size_t& completed_count) noexcept;
  size_t release_cuda_buffers_unlocked(
      CudaBuffer* const* bufs,
      size_t count,
      CompletedEvent* completed,
      size_t& completed_count,
      CudaBuffer** unfreed,
      size_t& unfreed_count) noexcept;
  size_t release_detached_batch(
      std::unique_lock<std::mutex>& lock,
      CudaBuffer* const* bufs,
      size_t count,
      bool keep_locked);
  void free_cuda_buffer(CudaBuffer* buf);
  cudaError_t try_cuda_malloc_async(
      size_t size,
      int device,
      cudaStream_t stream,
      void*& data,
      const char*& op_name);
  void* cuda_malloc_async(size_t size, int device, cudaStream_t stream);
  cudaError_t
  cuda_free_async(void* data, int device = -1, cudaStream_t stream = nullptr);

  CudaAllocator();
  friend CudaAllocator& allocator();

  mutable std::mutex mutex_;
  std::condition_variable free_cv_;
  size_t in_flight_frees_{0};
  size_t free_waiters_{0};
  size_t memory_limit_;
  size_t free_limit_;
  size_t total_memory_;
  size_t max_pool_size_;
  BufferCache<CudaBuffer> buffer_cache_;
  BufferCache<CudaBuffer> host_buffer_cache_;
  uint64_t lru_seq_{0};
  size_t active_memory_{0};
  size_t peak_memory_{0};
  std::vector<CudaStream> free_streams_;
  std::vector<cudaMemPool_t> mem_pools_;
  std::vector<std::vector<cudaEvent_t>> alloc_event_pool_;
  CudaBuffer* deferred_frees_head_{nullptr};
  CudaBuffer* deferred_frees_tail_{nullptr};
  size_t deferred_free_bytes_{0};
  uint64_t free_completions_{0};
  SmallSizePool scalar_pool_;
};

CudaAllocator& allocator();

allocator::Data malloc_async(size_t size, CommandEncoder& encoder);

} // namespace mlx::core::cu
