// Copyright © 2024-2026 Apple Inc.

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <Metal/Metal.hpp>

#include "mlx/api.h"

namespace mlx::core::metal {

// Keeps allocations GPU-resident, up to the wired limit set by
// `set_wired_limit` (0 by default, i.e. nothing is wired unless asked for).
//
// Within that budget the allocations are distributed over several size-capped
// MTL::ResidencySets rather than one large one. macOS makes residency decisions
// per residency set, so when a set loses residency under GPU memory pressure
// only the allocations in that set have to be made resident again. Capping the
// size of each set bounds the cost of one such event. Every set holds a
// standing requestResidency() and is attached to every command queue.
//
// MLX_RESIDENCY_SET_MAX_PCT sets the per-set cap. The total wired budget is
// unaffected by it: that is still `set_wired_limit`.
class ResidencySets {
 public:
  ResidencySets(MTL::Device* d);
  ~ResidencySets();

  ResidencySets(const ResidencySets&) = delete;
  ResidencySets& operator=(const ResidencySets&) = delete;

  // Defers MTL::ResidencySet::commit() on insert() calls made on the current
  // thread until prepare_for_commit() / flush_commits() / resize(). Used around
  // gpu::eval() so allocations during command encoding batch into one commit
  // per command buffer while CPU-side allocations commit immediately.
  class MLX_API ScopedDeferredCommit {
   public:
    ScopedDeferredCommit();
    ~ScopedDeferredCommit();
    ScopedDeferredCommit(const ScopedDeferredCommit&) = delete;
    ScopedDeferredCommit& operator=(const ScopedDeferredCommit&) = delete;

   private:
    bool prev_;
  };

  // Called with the allocator's mutex held.
  void insert(MTL::Allocation* buf);
  void erase(MTL::Allocation* buf);
  void erase_batch(const std::vector<MTL::Allocation*>& bufs);
  // Allocation-free pointer+count overload for MetalAllocator fixed stack
  // batches; skips heap-backed buffers directly.
  void erase_batch(MTL::Buffer* const* bufs, size_t count);

  void resize(size_t size);
  void flush_commits();

  bool enabled() const {
    return enabled_;
  }

  // Attaches the sets this queue has not seen yet. Called from the encoder
  // constructor; commit() uses prepare_for_commit().
  void attach_new_sets(MTL::CommandQueue* q, uint64_t& attached);

  // Attaches any new sets to `q` and flushes any pending set commits before
  // command-buffer commit. Lock-free on the common no-change fast path.
  void prepare_for_commit(MTL::CommandQueue* q, uint64_t& attached);

  // Total bytes currently wired across all sets.
  size_t wired_size() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return total_wired_;
  }
  // Total bytes currently committed across all underlying MTL::ResidencySets.
  MLX_API size_t committed_size() const;
  size_t num_sets() const {
    return num_sets_.load(std::memory_order_acquire);
  }

  // Testing only: sets the per-set cap for subsequent inserts, bypassing the
  // size floor so tests can reach the multi-set paths cheaply. 0 selects the
  // single-set layout.
  void set_max_bytes_per_set(size_t bytes) {
    std::lock_guard<std::mutex> lk(mtx_);
    max_bytes_per_set_ = bytes;
  }
  size_t max_bytes_per_set() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return max_bytes_per_set_;
  }

 private:
  // A set id of kNoSet means the allocation is tracked but is not in any
  // set, because it did not fit in the wired limit.
  static constexpr uint32_t kNoSet = UINT32_MAX;
  // A command queue accepts a limited number of residency sets and every set
  // is attached to every queue, so the number of sets is capped. Once the cap
  // is reached allocations go to the emptiest set, which then grows past
  // max_bytes_per_set_. The limit is from the Metal feature set tables:
  // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
  static constexpr uint32_t kMaxSets = 32;
  static_assert(kMaxSets <= 32, "pending_commit_mask_ is a 32-bit bitmask");

  // Residency set methods are not thread-safe. Every call on a set holds its
  // own mutex, so the refresh thread can request residency for one set
  // without mtx_ while the other sets stay usable. Take mtx_ before a set's
  // mutex, never the reverse.
  struct Set {
    NS::SharedPtr<MTL::ResidencySet> set;
    size_t size{0};
    std::mutex mtx;
  };

  // The set an allocation lives in and the size it was inserted with. Sizes
  // are recorded rather than read back from the allocation at erase, so the
  // running totals cannot drift.
  struct Placement {
    uint32_t set_id;
    size_t bytes;
  };

  // The following all require mtx_. add_set_locked reports whether the driver
  // gave us a set; the new set is the last one. add_to_set_locked returns the
  // set it used. Neither it nor remove_from_set_locked commits, so a bulk
  // resize costs one commit per set instead of one per allocation;
  // commit_locked does that.
  bool add_set_locked(std::string* error = nullptr);
  uint32_t choose_set_locked(size_t bytes);
  uint32_t add_to_set_locked(const MTL::Allocation* buf, Placement& at);
  void remove_from_set_locked(const MTL::Allocation* buf, Placement& at);
  void commit_locked(uint32_t idx);
  void flush_commits_locked();

  MTL::Device* device_{nullptr};
  bool enabled_{false};

  // Per-set cap in bytes (0 for a single set) and the total wired budget.
  size_t max_bytes_per_set_{0};
  size_t capacity_{0};
  size_t total_wired_{0};

  // Sets indexed by id. Append-only, so ids stay valid and dense. Each set is
  // shared so the refresh thread can hold it without mtx_.
  std::vector<std::shared_ptr<Set>> sets_;
  // Every tracked allocation, wired or not.
  std::unordered_map<const MTL::Allocation*, Placement> buf_to_set_;

  // sets_.size(), published so a queue can check for new sets without
  // taking the lock.
  std::atomic<uint64_t> num_sets_{0};
  // Bitmask of sets with staged addAllocation() calls awaiting commit().
  // Guarded by mtx_; has_pending_commits_ mirrors (pending_commit_mask_ != 0)
  // for lock-free fast-path checks before command-buffer commit.
  uint32_t pending_commit_mask_{0};
  std::atomic<bool> has_pending_commits_{false};
  mutable std::mutex mtx_;
  std::condition_variable refresh_cv_;
  bool stop_refresh_{false};
  std::thread refresh_thread_;
};

} // namespace mlx::core::metal
