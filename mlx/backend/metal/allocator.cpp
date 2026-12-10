// Copyright © 2023-2024 Apple Inc.
#include "mlx/backend/metal/allocator.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/resident.h"
#include "mlx/config.h"
#include "mlx/memory.h"

#include <mach/vm_page_size.h>
#include <unistd.h>
#include <bit>
#include <cassert>
#include <cstdlib>
#include <limits>

namespace mlx::core {

constexpr size_t resource_options =
    MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked;

namespace allocator {

Allocator& allocator() {
  return metal::allocator();
}

void* Buffer::raw_ptr() {
  if (!ptr_) {
    return nullptr;
  }
  auto* buf = static_cast<MTL::Buffer*>(ptr_);
  assert(buf->storageMode() != MTL::StorageModePrivate);
  return buf->contents();
}

bool can_reuse_alien_buffer(void* ptr) {
  if (!ptr) {
    return true;
  }
  auto* buf = static_cast<MTL::Buffer*>(ptr);
  return buf->storageMode() != MTL::StorageModePrivate;
}

void move_to_device_memory(Buffer, StreamOrDevice s) {}

} // namespace allocator

namespace metal {

namespace {

size_t round_up_size(size_t size, size_t page_size, size_t max_buffer_length) {
  constexpr size_t kSmallSize = 256;
  constexpr size_t kMidStart = 256ULL << 10; // 256 KiB
  constexpr size_t kLargeStart = 16ULL << 20; // 16 MiB
  constexpr size_t kLargeQuantum = 1ULL << 20; // 1 MiB

  if (size < kSmallSize) {
    return size;
  }
  size_t rounded;
  if (size < page_size) {
    rounded = std::bit_ceil(size);
  } else if (size < kMidStart) {
    rounded = page_size * ((size + page_size - 1) / page_size);
  } else if (size < kLargeStart) {
    unsigned msb = static_cast<unsigned>(std::bit_width(size) - 1);
    size_t quantum = size_t{1} << (msb - 4);
    rounded = (size + quantum - 1) & ~(quantum - 1);
  } else if (size <= std::numeric_limits<size_t>::max() - (kLargeQuantum - 1)) {
    rounded = (size + kLargeQuantum - 1) & ~(kLargeQuantum - 1);
  } else {
    rounded = size;
  }
  return std::min(rounded, max_buffer_length);
}

void release_buffer_batch(MTL::Buffer* const* victims, size_t count) {
  if (count == 0) {
    return;
  }
  auto pool = metal::new_scoped_memory_pool();
  for (size_t i = 0; i < count; ++i) {
    victims[i]->release();
  }
}

constexpr size_t kEvictBatchSize = 64;

size_t metal_reuse_slack_bytes() {
  int slack_mb = config::get("MLX_METAL_BUFFER_REUSE_SLACK_MB", 32);
  return slack_mb > 0 ? (static_cast<size_t>(slack_mb) << 20) : 0;
}

} // namespace

MetalAllocator::MetalAllocator(Device& d)
    : device_(d.mtl_device()),
      max_buffer_length_(static_cast<size_t>(device_->maxBufferLength())),
      residency_sets_(d.residency_sets()),
      buffer_cache_(
          vm_page_size,
          [](MTL::Buffer* buf) { return buf->length(); },
          [this](MTL::Buffer* buf) {
            if (!buf->heap()) {
              residency_sets_.erase(buf);
            }
            auto pool = metal::new_scoped_memory_pool();
            buf->release();
          },
          metal_reuse_slack_bytes(),
          /* bounded_mid_slack */ true) {
  const auto& info = gpu::device_info(0);
  auto memsize = std::get<size_t>(info.at("memory_size"));
  auto max_rec_size =
      std::get<size_t>(info.at("max_recommended_working_set_size"));
  resource_limit_ = std::get<size_t>(info.at("resource_limit"));
  block_limit_ = std::min(1.5 * max_rec_size, 0.95 * memsize);
  gc_limit_ = std::min(static_cast<size_t>(0.95 * max_rec_size), block_limit_);
  max_pool_size_ = block_limit_;
  bool is_vm = std::get<std::string>(info.at("device_name")) ==
      "Apple Paravirtual device";
  if (is_vm) {
    return;
  }
  auto pool = metal::new_scoped_memory_pool();
  auto heap_desc = MTL::HeapDescriptor::alloc()->init()->autorelease();
  heap_desc->setResourceOptions(resource_options);
  heap_desc->setSize(heap_size_);
  heap_ = NS::TransferPtr(device_->newHeap(heap_desc));
  residency_sets_.insert(heap_.get());
}

MetalAllocator::~MetalAllocator() = default;

void MetalAllocator::release_detached_batch(
    std::unique_lock<std::mutex>& lk,
    MTL::Buffer* const* batch,
    size_t count,
    bool unwire,
    bool keep_locked) {
  if (count == 0) {
    if (!keep_locked && lk.owns_lock()) {
      lk.unlock();
    }
    return;
  }
  assert(count <= num_resources_);
  if (unwire) {
    residency_sets_.erase_batch(batch, count);
  }
  in_flight_release_resources_ += count;
  lk.unlock();
  struct ReleaseGuard {
    MetalAllocator& self;
    std::unique_lock<std::mutex>& lk;
    size_t count;
    bool keep_locked;
    ~ReleaseGuard() {
      lk.lock();
      assert(count <= self.num_resources_);
      self.num_resources_ -= count;
      assert(count <= self.in_flight_release_resources_);
      self.in_flight_release_resources_ -= count;
      ++self.release_completions_;
      if (self.release_waiters_ > 0) {
        self.release_cv_.notify_all();
      }
      if (!keep_locked) {
        lk.unlock();
      }
    }
  } guard{*this, lk, count, keep_locked};
  release_buffer_batch(batch, count);
}

size_t MetalAllocator::evict_lru_bytes_with_lock(
    std::unique_lock<std::mutex>& lk,
    size_t min_bytes,
    bool allow_clear_shortcut) {
  if (min_bytes == 0 || buffer_cache_.empty()) {
    return 0;
  }
  if (allow_clear_shortcut && min_bytes >= 0.9 * buffer_cache_.cache_size()) {
    min_bytes = buffer_cache_.cache_size();
  }
  MTL::Buffer* batch[kEvictBatchSize];
  size_t total_freed = 0;
  while (total_freed < min_bytes && !buffer_cache_.empty()) {
    size_t count = 0;
    total_freed += buffer_cache_.extract_lru_batch(
        min_bytes - total_freed, batch, kEvictBatchSize, count);
    if (count == 0) {
      break;
    }
    release_detached_batch(
        lk, batch, count, /* unwire */ true, /* keep_locked */ true);
  }
  return total_freed;
}

size_t MetalAllocator::evict_lru_count_with_lock(
    std::unique_lock<std::mutex>& lk,
    size_t target_count) {
  MTL::Buffer* batch[kEvictBatchSize];
  size_t total_freed = 0;
  size_t remaining = target_count;
  while (remaining > 0 && !buffer_cache_.empty()) {
    size_t count = 0;
    total_freed += buffer_cache_.extract_lru_count_batch(
        remaining, batch, kEvictBatchSize, count);
    if (count == 0) {
      break;
    }
    remaining -= count;
    release_detached_batch(
        lk, batch, count, /* unwire */ true, /* keep_locked */ true);
  }
  return total_freed;
}

size_t MetalAllocator::trim_to_target_unlocked_exit(
    std::unique_lock<std::mutex>& lk,
    size_t target_bytes,
    bool use_max_pool_size) {
  auto limit = [&]() {
    return use_max_pool_size ? max_pool_size_ : target_bytes;
  };
  size_t current = buffer_cache_.cache_size();
  if (current <= limit()) {
    lk.unlock();
    return 0;
  }
  const size_t initial_excess = current - limit();
  MTL::Buffer* batch[kEvictBatchSize];
  size_t total_freed = 0;
  while (total_freed < initial_excess && buffer_cache_.cache_size() > limit()) {
    const size_t need = std::min(
        initial_excess - total_freed, buffer_cache_.cache_size() - limit());
    size_t count = 0;
    total_freed +=
        buffer_cache_.extract_lru_batch(need, batch, kEvictBatchSize, count);
    if (count == 0) {
      break;
    }
    const bool done = (total_freed >= initial_excess) ||
        (buffer_cache_.cache_size() <= limit()) || buffer_cache_.empty();
    release_detached_batch(
        lk, batch, count, /* unwire */ true, /* keep_locked */ !done);
    if (done) {
      return total_freed;
    }
  }
  if (lk.owns_lock()) {
    lk.unlock();
  }
  return total_freed;
}

size_t MetalAllocator::max_reusable_size(size_t size) const {
  constexpr size_t extra_bytes = 16384;
  if (size == 0) {
    return extra_bytes;
  }
  const size_t rounded = round_up_size(size, vm_page_size, max_buffer_length_);
  const size_t upper = buffer_cache_.reuse_upper_bound(rounded);
  const size_t max_cached = upper > 0 ? (upper - 1) : rounded;
  const size_t with_extra =
      size <= std::numeric_limits<size_t>::max() - extra_bytes
      ? size + extra_bytes
      : std::numeric_limits<size_t>::max();
  return std::max<size_t>({with_extra, rounded, max_cached});
}

size_t MetalAllocator::set_cache_limit(size_t limit) {
  std::unique_lock lk(mutex_);
  size_t prev_limit = max_pool_size_;
  max_pool_size_ = limit;
  trim_to_target_unlocked_exit(lk, limit, /* use_max_pool_size */ true);
  return prev_limit;
}

size_t MetalAllocator::trim_cache(size_t target_bytes) {
  std::unique_lock lk(mutex_);
  return trim_to_target_unlocked_exit(
      lk, target_bytes, /* use_max_pool_size */ false);
}

size_t MetalAllocator::set_memory_limit(size_t limit) {
  std::unique_lock lk(mutex_);
  std::swap(limit, block_limit_);
  update_over_memory_limit();
  gc_limit_ = std::min(
      block_limit_,
      static_cast<size_t>(0.95 * device_->recommendedMaxWorkingSetSize()));
  return limit;
};

size_t MetalAllocator::get_memory_limit() {
  std::unique_lock lk(mutex_);
  return block_limit_;
}

size_t MetalAllocator::set_wired_limit(size_t limit) {
  std::unique_lock lk(mutex_);
  std::swap(limit, wired_limit_);
  residency_sets_.resize(wired_limit_);
  return limit;
};

Buffer MetalAllocator::malloc(size_t size) {
  // Metal doesn't like empty buffers
  if (size == 0) {
    return Buffer{nullptr};
  }

  // More helpful message if maximum buffer length is exceeded
  if (size > max_buffer_length_) {
    std::ostringstream msg;
    msg << "[metal::malloc] Attempting to allocate " << size
        << " bytes which is greater than"
        << " the maximum allowed buffer size of " << max_buffer_length_
        << " bytes.";
    throw std::runtime_error(msg.str());
  }

  // Round up into bounded size classes for high buffer-cache reuse.
  size = round_up_size(size, vm_page_size, max_buffer_length_);

  // Try the cache.
  std::unique_lock lk(mutex_);
  MTL::Buffer* buf = buffer_cache_.reuse_from_cache(size);
  if (!buf) {
    auto cache_size = buffer_cache_.cache_size();
    assert(active_memory_ <= std::numeric_limits<size_t>::max() - cache_size);
    assert(
        size <=
        std::numeric_limits<size_t>::max() - active_memory_ - cache_size);
    size_t mem_required = active_memory_ + cache_size + size;

    // Reclaim cached memory when under memory pressure (avoid size_t underflow)
    if (mem_required >= gc_limit_) {
      evict_lru_bytes_with_lock(
          lk, mem_required - gc_limit_, /* allow_clear_shortcut */ true);
    }
    // Separately evict LRU entries (and wait on in-flight detached releases)
    // if at the Metal resource limit.
    while (num_resources_ >= resource_limit_) {
      if (!buffer_cache_.empty()) {
        const size_t count =
            std::max<size_t>(16, num_resources_ - resource_limit_ + 1);
        evict_lru_count_with_lock(lk, count);
      } else if (in_flight_release_resources_ > 0) {
        wait_for_releases_locked(lk, [this] {
          return num_resources_ < resource_limit_ || !buffer_cache_.empty() ||
              in_flight_release_resources_ == 0;
        });
      } else {
        break;
      }
    }

    // Allocate new buffer if needed
    if (num_resources_ >= resource_limit_) {
      std::ostringstream msg;
      msg << "[metal::malloc] Resource limit (" << resource_limit_
          << ") exceeded.";
      throw std::runtime_error(msg.str());
    }
    const uint64_t releases_before = release_completions_;
    lk.unlock();

    auto alloc_buffer = [&]() -> MTL::Buffer* {
      MTL::Buffer* allocated = nullptr;
      if (size < small_size_ && heap_) {
        allocated = heap_->newBuffer(size, resource_options);
      }
      if (!allocated) {
        allocated = device_->newBuffer(size, resource_options);
      }
      return allocated;
    };

    buf = alloc_buffer();
    if (!buf) {
      lk.lock();
      if (release_completions_ == releases_before &&
          in_flight_release_resources_ > 0) {
        wait_for_releases_locked(lk, [&] {
          return release_completions_ != releases_before ||
              in_flight_release_resources_ == 0;
        });
      }
      const bool should_retry = (release_completions_ != releases_before);
      lk.unlock();
      if (should_retry) {
        buf = alloc_buffer();
      }
    }
    if (!buf) {
      std::ostringstream msg;
      msg << "[malloc] Unable to allocate " << size << " bytes.";
      throw std::runtime_error(msg.str());
    }
    lk.lock();
    num_resources_++;
    if (!buf->heap()) {
      residency_sets_.insert(buf);
    }
  }

  assert(buf->length() <= std::numeric_limits<size_t>::max() - active_memory_);
  active_memory_ += buf->length();
  peak_memory_ = std::max(peak_memory_, active_memory_);
  update_over_memory_limit();

  // Maintain the cache below the requested limit (allocation-free stack batch).
  trim_to_target_unlocked_exit(lk, 0, /* use_max_pool_size */ true);

  Buffer buffer(static_cast<void*>(buf));
#ifndef NDEBUG
  track_allocation(buffer.raw_ptr(), size);
#endif
  return buffer;
}

void MetalAllocator::clear_cache() {
  MTL::Buffer* batch[kEvictBatchSize];
  std::unique_lock lk(mutex_);
  while (!buffer_cache_.empty()) {
    size_t count = 0;
    buffer_cache_.extract_lru_count_batch(
        kEvictBatchSize, batch, kEvictBatchSize, count);
    if (count == 0) {
      break;
    }
    release_detached_batch(
        lk, batch, count, /* unwire */ true, /* keep_locked */ true);
  }
  if (in_flight_release_resources_ > 0) {
    wait_for_releases_locked(
        lk, [this] { return in_flight_release_resources_ == 0; });
  }
}

void MetalAllocator::free(Buffer buffer) {
  auto buf = static_cast<MTL::Buffer*>(buffer.ptr());
  if (buf == nullptr) {
    return;
  }

#ifndef NDEBUG
  untrack_allocation(buffer.raw_ptr());
#endif

  const size_t buf_len = buf->length();
  std::unique_lock lk(mutex_);
  assert(buf_len <= active_memory_);
  active_memory_ -= buf_len;
  update_over_memory_limit();

  auto release_direct = [&]() {
    MTL::Buffer* one = buf;
    release_detached_batch(
        lk, &one, 1, /* unwire */ !buf->heap(), /* keep_locked */ false);
  };

  if (max_pool_size_ == 0 || buf_len > max_pool_size_ ||
      !buffer_cache_.recycle_to_cache(buf)) {
    release_direct();
    return;
  }

  // Allocation-free stack-batched LRU eviction (cannot throw).
  trim_to_target_unlocked_exit(lk, 0, /* use_max_pool_size */ true);
}

size_t MetalAllocator::size(Buffer buffer) const {
  if (const auto* p = buffer.ptr(); p) {
    return static_cast<const MTL::Buffer*>(p)->length();
  }
  return 0;
}

Buffer MetalAllocator::make_buffer(void* ptr, size_t size) {
  auto buf = device_->newBuffer(ptr, size, resource_options, nullptr);
  if (!buf) {
    return Buffer{nullptr};
  }
  // The caller owns this memory, so it is not wired. Wiring a file-backed
  // mapping would read the whole file and keep it in memory.
  std::unique_lock lk(mutex_);
  assert(buf->length() <= std::numeric_limits<size_t>::max() - active_memory_);
  active_memory_ += buf->length();
  update_over_memory_limit();
  peak_memory_ = std::max(peak_memory_, active_memory_);
  num_resources_++;
  return Buffer{static_cast<void*>(buf)};
}

void MetalAllocator::release(Buffer buffer) {
  auto buf = static_cast<MTL::Buffer*>(buffer.ptr());
  if (buf == nullptr) {
    return;
  }
  std::unique_lock lk(mutex_);
  assert(buf->length() <= active_memory_);
  active_memory_ -= buf->length();
  update_over_memory_limit();
  MTL::Buffer* one = buf;
  release_detached_batch(
      lk, &one, 1, /* unwire */ false, /* keep_locked */ false);
}

MetalAllocator& allocator() {
  // By creating the |allocator_| on heap, the destructor of MetalAllocator
  // will not be called on exit and buffers in the cache will be leaked. This
  // can save some time at program exit.
  static MetalAllocator* allocator_ =
      new MetalAllocator(device(mlx::core::Device::gpu));
  return *allocator_;
}

} // namespace metal

namespace allocator {

bool over_memory_limit() {
  return metal::allocator().over_memory_limit();
}

size_t max_reusable_size(size_t size) {
  return metal::allocator().max_reusable_size(size);
}

} // namespace allocator

size_t set_cache_limit(size_t limit) {
  return metal::allocator().set_cache_limit(limit);
}
size_t set_memory_limit(size_t limit) {
  return metal::allocator().set_memory_limit(limit);
}
size_t get_memory_limit() {
  return metal::allocator().get_memory_limit();
}
size_t set_wired_limit(size_t limit) {
  if (limit > std::get<size_t>(
                  gpu::device_info(0).at("max_recommended_working_set_size"))) {
    throw std::invalid_argument(
        "[metal::set_wired_limit] Setting a wired limit larger than "
        "the maximum working set size is not allowed.");
  }
  return metal::allocator().set_wired_limit(limit);
}
size_t get_active_memory() {
  return metal::allocator().get_active_memory();
}
size_t get_peak_memory() {
  return metal::allocator().get_peak_memory();
}
void reset_peak_memory() {
  metal::allocator().reset_peak_memory();
}
size_t get_cache_memory() {
  return metal::allocator().get_cache_memory();
}
size_t trim_cache(size_t target_bytes) {
  return metal::allocator().trim_cache(target_bytes);
}
void clear_cache() {
  return metal::allocator().clear_cache();
}

} // namespace mlx::core
