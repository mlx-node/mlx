// Copyright © 2025 Apple Inc.

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <functional>
#include <map>
#include <new>
#include <vector>

#if defined(__has_include)
#if __has_include(<bit>) && \
    ((defined(_MSVC_LANG) && _MSVC_LANG >= 202002L) || __cplusplus >= 202002L)
#include <bit>
#endif
#endif
#if !(defined(__cpp_lib_bitops) && __cpp_lib_bitops >= 201907L) && \
    defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
#include <intrin.h>
#endif

namespace mlx::core {

template <typename T>
class BufferCache {
 public:
  BufferCache(
      size_t page_size,
      std::function<size_t(T*)> get_size,
      std::function<void(T*)> free,
      size_t max_reuse_slack = 0,
      bool bounded_mid_slack = false)
      : page_size_(page_size),
        max_reuse_slack_(max_reuse_slack ? max_reuse_slack : 2 * page_size),
        bounded_mid_slack_(bounded_mid_slack),
        get_size_(std::move(get_size)),
        free_(std::move(free)) {}

  ~BufferCache() {
    clear();
    drain_free_holders();
  }

  BufferCache(const BufferCache&) = delete;
  BufferCache& operator=(const BufferCache&) = delete;

  // Exclusive upper bound: reuse_from_cache(size) accepts cached buffers with
  // length in [size, reuse_upper_bound(size)). Thread-safe (reads const state).
  size_t reuse_upper_bound(size_t size) const {
    if (bounded_mid_slack_) {
      // Bounded slack across size bands for Metal while keeping < 64 KiB
      // identical to the default policy.
      if (size < (size_t{64} << 10)) {
        return std::min<size_t>(2 * size, size + 2 * page_size_);
      } else if (size < (size_t{1} << 20)) {
        return std::min<size_t>(size + size / 2, size + (size_t{256} << 10));
      } else {
        return std::min<size_t>(size + size / 2, size + max_reuse_slack_);
      }
    } else {
      // Apply relaxed reuse slack only to large buffers (>= 1 MiB) so small
      // decode allocations preserve exact-size FIFO address stability for CUDA
      // Graph exec updates.
      const size_t slack =
          (size >= (size_t{1} << 20)) ? max_reuse_slack_ : (2 * page_size_);
      return std::min<size_t>(2 * size, size + slack);
    }
  }

  T* reuse_from_cache(size_t size) {
    if (count_ == 0 || size == 0) {
      return nullptr;
    }
    const size_t upper_bound = reuse_upper_bound(size);
    if (upper_bound <= size) {
      return nullptr;
    }

    // 1. O(1) lookup in direct small-page bucket table via non-empty bitmask.
    size_t small_idx = kSmallBuckets;
    size_t small_size = 0;
    if (page_size_ > 0 && small_mask_ != 0) {
      const size_t min_pages = (size - 1) / page_size_ + 1;
      if (min_pages <= kSmallBuckets) {
        const uint64_t avail =
            small_mask_ & (~uint64_t{0} << static_cast<unsigned>(min_pages - 1));
        if (avail != 0) {
          const size_t hit = ctz64(avail);
          const size_t cand_size = (hit + 1) * page_size_;
          if (cand_size < upper_bound) {
            small_idx = hit;
            small_size = cand_size;
          }
        }
      }
    }

    // Fast path: an exact small-bucket match cannot be beaten by large_pool_
    // (small and large size classes are disjoint), and when large_pool_ is
    // empty no other candidate can exist.
    if (small_idx < kSmallBuckets &&
        (small_size == size || large_pool_.empty())) {
      return pop_from_small_bucket(small_idx);
    }

    // 2. Check large/unaligned pool and pick the strictly smaller valid match
    // so closest-size semantics remain identical for unaligned sizes.
    auto it = large_pool_.lower_bound(size);
    const bool has_large =
        (it != large_pool_.end() && it->first < upper_bound);

    if (small_idx < kSmallBuckets && (!has_large || small_size < it->first)) {
      return pop_from_small_bucket(small_idx);
    }
    if (has_large) {
      return pop_from_large_bucket(it);
    }
    return nullptr;
  }

  bool recycle_to_cache(T* buf, uint64_t lru_seq = 0) noexcept {
    assert(buf);
    const size_t size = get_size_(buf);
    // Acquire holder and ensure bucket exists before mutating LRU or counters
    // so any allocation failure leaves cache invariants intact.
    BufferHolder* bh = acquire_holder(buf, size, lru_seq);
    if (!bh) {
      return false;
    }
    if (is_small_size(size)) {
      const size_t idx = size / page_size_ - 1;
      bh->small_idx = static_cast<uint8_t>(idx);
      bucket_push_back(small_buckets_[idx], bh);
      small_mask_ |= (uint64_t{1} << static_cast<unsigned>(idx));
    } else {
      typename LargePoolMap::iterator it;
      try {
        it = large_pool_.try_emplace(size).first;
      } catch (const std::bad_alloc&) {
        release_holder(bh);
        return false;
      }
      bh->small_idx = kNotSmall;
      bh->large_it = it;
      bucket_push_back(it->second, bh);
    }
    add_at_head(bh);
    pool_size_ += size;
    ++count_;
    return true;
  }

  // Remove and return the most-recently-used buffer (head_) without invoking
  // `free_` or allocating. Returns nullptr if empty.
  T* pop_mru() noexcept {
    if (!head_) {
      return nullptr;
    }
    return remove_holder(head_);
  }

  bool empty() const {
    return tail_ == nullptr;
  }

  uint64_t tail_lru_seq() const {
    assert(tail_);
    return tail_->lru_seq;
  }

  // Remove and return the single least-recently-used buffer (tail_) without
  // invoking `free_` or allocating. Stores its size in `freed_bytes`.
  T* pop_oldest_one(size_t& freed_bytes) noexcept {
    if (!tail_) {
      freed_bytes = 0;
      return nullptr;
    }
    freed_bytes = tail_->size;
    return remove_holder(tail_);
  }

  // Allocation-free fixed-batch extraction of LRU tail buffers totaling at
  // least `min_bytes` (capped at `max_count` entries). Returns bytes extracted.
  size_t extract_lru_batch(
      size_t min_bytes,
      T** out,
      size_t max_count,
      size_t& out_count) noexcept {
    out_count = 0;
    size_t total_bytes = 0;
    while (tail_ && total_bytes < min_bytes && out_count < max_count) {
      size_t sz = 0;
      out[out_count++] = pop_oldest_one(sz);
      total_bytes += sz;
    }
    return total_bytes;
  }

  // Allocation-free fixed-batch extraction of up to `min(count, max_count)`
  // LRU tail buffers. Returns bytes extracted.
  size_t extract_lru_count_batch(
      size_t count,
      T** out,
      size_t max_count,
      size_t& out_count) noexcept {
    out_count = 0;
    size_t total_bytes = 0;
    const size_t limit = std::min(count, max_count);
    while (tail_ && out_count < limit) {
      size_t sz = 0;
      out[out_count++] = pop_oldest_one(sz);
      total_bytes += sz;
    }
    return total_bytes;
  }

  // Release the single least-recently-used buffer (tail_) via `free_`.
  // Returns bytes freed (0 if empty).
  size_t release_oldest_one() {
    size_t size = 0;
    T* buf = pop_oldest_one(size);
    if (buf) {
      free_(buf);
    }
    return size;
  }

  // Extract LRU buffers totaling at least `min_bytes` into `out` without
  // invoking `free_`. Pre-reserves `out` before mutating cache state so a
  // failed allocation never leaks buffers or corrupts `pool_size_`.
  // Returns total bytes extracted.
  size_t extract_lru_buffers(
      size_t min_bytes,
      std::vector<T*>& out,
      bool allow_clear_shortcut = false) {
    if (min_bytes == 0 || !tail_) {
      return 0;
    }
    if (allow_clear_shortcut && min_bytes >= 0.9 * pool_size_) {
      return extract_all(out);
    }
    size_t n_victims = 0;
    size_t planned_bytes = 0;
    for (BufferHolder* cur = tail_; cur && planned_bytes < min_bytes;
         cur = cur->prev) {
      planned_bytes += cur->size;
      ++n_victims;
    }
    out.reserve(out.size() + n_victims);

    size_t total_bytes_freed = 0;
    for (size_t i = 0; i < n_victims; ++i) {
      size_t sz = 0;
      out.push_back(pop_oldest_one(sz));
      total_bytes_freed += sz;
    }
    return total_bytes_freed;
  }

  // Extract up to `count` LRU buffers into `out` without invoking `free_`.
  // Pre-reserves `out` before mutating cache state. Returns total bytes
  // extracted.
  size_t extract_lru_count(size_t count, std::vector<T*>& out) {
    if (count == 0 || !tail_) {
      return 0;
    }
    const size_t n_victims = std::min(count, count_);
    out.reserve(out.size() + n_victims);

    size_t total_bytes_freed = 0;
    for (size_t i = 0; i < n_victims; ++i) {
      size_t sz = 0;
      out.push_back(pop_oldest_one(sz));
      total_bytes_freed += sz;
    }
    return total_bytes_freed;
  }

  // Extract every cached buffer into `out` without invoking `free_`.
  // Returns total bytes extracted.
  size_t extract_all(std::vector<T*>& out) {
    if (count_ == 0) {
      return 0;
    }
    out.reserve(out.size() + count_);
    const size_t total_bytes_freed = pool_size_;
    BufferHolder* cur = head_;
    reset_buckets_and_stats();
    while (cur) {
      BufferHolder* next = cur->next;
      out.push_back(cur->buf);
      release_holder(cur);
      cur = next;
    }
    return total_bytes_freed;
  }

  int release_cached_buffers(
      size_t min_bytes_to_free,
      bool allow_clear_shortcut = true) {
    if (allow_clear_shortcut && min_bytes_to_free >= 0.9 * pool_size_) {
      return clear();
    } else {
      int n_release = 0;
      size_t total_bytes_freed = 0;

      while (tail_ && (total_bytes_freed < min_bytes_to_free)) {
        size_t size = 0;
        T* buf = pop_oldest_one(size);
        total_bytes_freed += size;
        free_(buf);
        n_release++;
      }

      return n_release;
    }
  }

  int clear() {
    int n_release = 0;
    while (tail_) {
      size_t size = 0;
      T* buf = pop_oldest_one(size);
      free_(buf);
      n_release++;
    }
    return n_release;
  }

  size_t cache_size() const {
    return pool_size_;
  }

  size_t page_size() const {
    return page_size_;
  }

 private:
  static constexpr size_t kSmallBuckets = 64;
  static constexpr uint8_t kNotSmall = 0xFF;
  static constexpr size_t kMaxFreeHolders = 4096;

  struct BufferHolder;

  struct SizeBucket {
    BufferHolder* head{nullptr};
    BufferHolder* tail{nullptr};
  };

  using LargePoolMap = std::map<size_t, SizeBucket>;

  struct BufferHolder {
    BufferHolder(T* buf_, size_t size_, uint64_t lru_seq_) noexcept
        : buf(buf_), size(size_), lru_seq(lru_seq_) {}

    BufferHolder* prev{nullptr};
    BufferHolder* next{nullptr};
    BufferHolder* b_prev{nullptr};
    BufferHolder* b_next{nullptr};
    T* buf{nullptr};
    size_t size{0};
    uint64_t lru_seq{0};
    typename LargePoolMap::iterator large_it{};
    uint8_t small_idx{kNotSmall};
  };

  static size_t ctz64(uint64_t x) noexcept {
    assert(x != 0);
#if defined(__cpp_lib_bitops) && __cpp_lib_bitops >= 201907L
    return static_cast<size_t>(std::countr_zero(x));
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<size_t>(__builtin_ctzll(x));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<size_t>(idx);
#else
    size_t idx = 0;
    while ((x & uint64_t{1}) == 0) {
      x >>= 1;
      ++idx;
    }
    return idx;
#endif
  }

  bool is_small_size(size_t size) const noexcept {
    return page_size_ > 0 && size > 0 && (size % page_size_ == 0) &&
        (size / page_size_) <= kSmallBuckets;
  }

  static void bucket_push_back(SizeBucket& bucket, BufferHolder* bh) noexcept {
    bh->b_prev = bucket.tail;
    bh->b_next = nullptr;
    if (bucket.tail) {
      bucket.tail->b_next = bh;
    } else {
      bucket.head = bh;
    }
    bucket.tail = bh;
  }

  static void bucket_remove(SizeBucket& bucket, BufferHolder* bh) noexcept {
    if (bh->b_prev) {
      bh->b_prev->b_next = bh->b_next;
    } else {
      bucket.head = bh->b_next;
    }
    if (bh->b_next) {
      bh->b_next->b_prev = bh->b_prev;
    } else {
      bucket.tail = bh->b_prev;
    }
    bh->b_prev = nullptr;
    bh->b_next = nullptr;
  }

  void add_at_head(BufferHolder* to_add) noexcept {
    to_add->prev = nullptr;
    to_add->next = head_;
    if (head_) {
      head_->prev = to_add;
    } else {
      tail_ = to_add;
    }
    head_ = to_add;
  }

  void unlink_from_lru(BufferHolder* to_remove) noexcept {
    if (to_remove->prev) {
      to_remove->prev->next = to_remove->next;
    } else {
      head_ = to_remove->next;
    }
    if (to_remove->next) {
      to_remove->next->prev = to_remove->prev;
    } else {
      tail_ = to_remove->prev;
    }
    to_remove->prev = nullptr;
    to_remove->next = nullptr;
  }

  void unlink_from_bucket(BufferHolder* bh) noexcept {
    if (bh->small_idx != kNotSmall) {
      const size_t idx = bh->small_idx;
      SizeBucket& bucket = small_buckets_[idx];
      bucket_remove(bucket, bh);
      if (!bucket.head) {
        small_mask_ &= ~(uint64_t{1} << static_cast<unsigned>(idx));
      }
    } else {
      auto it = bh->large_it;
      SizeBucket& bucket = it->second;
      bucket_remove(bucket, bh);
      if (!bucket.head) {
        large_pool_.erase(it);
      }
    }
  }

  BufferHolder* acquire_holder(T* buf, size_t size, uint64_t lru_seq) noexcept {
    if (free_holders_) {
      BufferHolder* bh = free_holders_;
      free_holders_ = bh->next;
      --free_holder_count_;
      bh->prev = nullptr;
      bh->next = nullptr;
      bh->b_prev = nullptr;
      bh->b_next = nullptr;
      bh->buf = buf;
      bh->size = size;
      bh->lru_seq = lru_seq;
      bh->small_idx = kNotSmall;
      return bh;
    }
    return new (std::nothrow) BufferHolder(buf, size, lru_seq);
  }

  void release_holder(BufferHolder* bh) noexcept {
    if (free_holder_count_ < kMaxFreeHolders) {
      bh->next = free_holders_;
      free_holders_ = bh;
      ++free_holder_count_;
    } else {
      delete bh;
    }
  }

  void drain_free_holders() noexcept {
    BufferHolder* cur = free_holders_;
    free_holders_ = nullptr;
    free_holder_count_ = 0;
    while (cur) {
      BufferHolder* next = cur->next;
      delete cur;
      cur = next;
    }
  }

  T* remove_holder(BufferHolder* bh) noexcept {
    T* buf = bh->buf;
    pool_size_ -= bh->size;
    --count_;
    unlink_from_bucket(bh);
    unlink_from_lru(bh);
    release_holder(bh);
    return buf;
  }

  T* pop_from_small_bucket(size_t idx) noexcept {
    BufferHolder* bh = small_buckets_[idx].head;
    assert(bh);
    return remove_holder(bh);
  }

  T* pop_from_large_bucket(typename LargePoolMap::iterator it) noexcept {
    BufferHolder* bh = it->second.head;
    assert(bh);
    return remove_holder(bh);
  }

  void reset_buckets_and_stats() noexcept {
    uint64_t mask = small_mask_;
    while (mask != 0) {
      const size_t idx = ctz64(mask);
      small_buckets_[idx].head = nullptr;
      small_buckets_[idx].tail = nullptr;
      mask &= (mask - 1);
    }
    small_mask_ = 0;
    large_pool_.clear();
    pool_size_ = 0;
    count_ = 0;
    head_ = nullptr;
    tail_ = nullptr;
  }

  uint64_t small_mask_{0};
  std::array<SizeBucket, kSmallBuckets> small_buckets_{};
  LargePoolMap large_pool_;
  BufferHolder* head_{nullptr};
  BufferHolder* tail_{nullptr};
  BufferHolder* free_holders_{nullptr};
  size_t free_holder_count_{0};
  size_t pool_size_{0};
  size_t count_{0};

  const size_t page_size_;
  const size_t max_reuse_slack_;
  const bool bounded_mid_slack_;
  std::function<size_t(T*)> get_size_;
  std::function<void(T*)> free_;
};

} // namespace mlx::core
