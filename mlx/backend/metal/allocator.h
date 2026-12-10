// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/common/buffer_cache.h"
#include "mlx/backend/metal/device.h"

namespace mlx::core::metal {

using allocator::Buffer;

class MetalAllocator : public allocator::Allocator {
  /** Allocator for Metal GPUs. */
 public:
  virtual Buffer malloc(size_t size) override;
  virtual void free(Buffer buffer) override;
  virtual size_t size(Buffer buffer) const override;
  size_t max_reusable_size(size_t size) const;
  virtual Buffer make_buffer(void* ptr, size_t size) override;
  virtual void release(Buffer buffer) override;

  size_t get_active_memory() {
    std::unique_lock lk(mutex_);
    return active_memory_;
  };
  size_t get_peak_memory() {
    std::unique_lock lk(mutex_);
    return peak_memory_;
  };
  void reset_peak_memory() {
    std::unique_lock lk(mutex_);
    peak_memory_ = 0;
  };
  size_t get_cache_memory() {
    std::unique_lock lk(mutex_);
    return buffer_cache_.cache_size();
  };
  bool over_memory_limit() {
    return over_memory_limit_.load(std::memory_order_relaxed);
  }
  size_t set_cache_limit(size_t limit);
  size_t set_memory_limit(size_t limit);
  size_t get_memory_limit();
  size_t set_wired_limit(size_t limit);
  size_t trim_cache(size_t target_bytes);
  void clear_cache();

  // Testing only: inspect/override the Metal resource count and limit.
  size_t get_num_resources() {
    std::unique_lock lk(mutex_);
    return num_resources_;
  }
  size_t set_resource_limit(size_t limit) {
    std::unique_lock lk(mutex_);
    std::swap(limit, resource_limit_);
    return limit;
  }

 private:
  // The size of allocations which go on the heap until it is full. This size
  // is chosen because it is the actual minimum size of a buffer allocated from
  // the heap, a heap can have at most heap.size() / 256 buffers.
  static constexpr int small_size_ = 256;
  static constexpr int heap_size_ = 1 << 20;

  MetalAllocator(Device& d);
  ~MetalAllocator();

  void update_over_memory_limit() {
    over_memory_limit_.store(
        active_memory_ > block_limit_, std::memory_order_relaxed);
  }

  // Must be called with `lk` held. Optionally unwires `batch[0..count)`,
  // tracks them as in-flight releases, unlocks `lk`, releases the Metal
  // objects outside `mutex_`, then re-acquires `lk` to decrement
  // `num_resources_` and `in_flight_release_resources_` and notify waiters.
  // Leaves `lk` locked iff `keep_locked` is true.
  void release_detached_batch(
      std::unique_lock<std::mutex>& lk,
      MTL::Buffer* const* batch,
      size_t count,
      bool unwire,
      bool keep_locked);

  template <typename Pred>
  void wait_for_releases_locked(std::unique_lock<std::mutex>& lk, Pred&& pred) {
    ++release_waiters_;
    struct WaiterGuard {
      size_t& count;
      ~WaiterGuard() {
        --count;
      }
    } guard{release_waiters_};
    release_cv_.wait(lk, std::forward<Pred>(pred));
  }

  // Allocation-free fixed-stack-batch LRU reclamation helpers. Each batch is
  // unwired under mutex_ and released outside mutex_.
  size_t evict_lru_bytes_with_lock(
      std::unique_lock<std::mutex>& lk,
      size_t min_bytes,
      bool allow_clear_shortcut);
  size_t evict_lru_count_with_lock(
      std::unique_lock<std::mutex>& lk,
      size_t target_count);
  size_t trim_to_target_unlocked_exit(
      std::unique_lock<std::mutex>& lk,
      size_t target_bytes,
      bool use_max_pool_size);

  friend MetalAllocator& allocator();

  MTL::Device* device_;
  size_t max_buffer_length_;

  NS::SharedPtr<MTL::Heap> heap_;
  ResidencySets& residency_sets_;

  // Caching allocator
  BufferCache<MTL::Buffer> buffer_cache_;

  // Allocation stats
  size_t block_limit_;
  size_t gc_limit_;
  size_t active_memory_{0};
  size_t peak_memory_{0};
  size_t max_pool_size_;
  size_t wired_limit_{0};
  size_t num_resources_{0};
  size_t resource_limit_{0};
  std::atomic<bool> over_memory_limit_{false};

  std::mutex mutex_;
  std::condition_variable release_cv_;
  size_t in_flight_release_resources_{0};
  size_t release_waiters_{0};
  uint64_t release_completions_{0};
};

MetalAllocator& allocator();

} // namespace mlx::core::metal
