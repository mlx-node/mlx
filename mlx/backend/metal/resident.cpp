// Copyright © 2024-2026 Apple Inc.

#include <algorithm>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>

#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/resident.h"
#include "mlx/config.h"

namespace mlx::core::metal {

namespace {
thread_local bool defer_insert_commit = false;
} // namespace

ResidencySets::ScopedDeferredCommit::ScopedDeferredCommit()
    : prev_(defer_insert_commit) {
  defer_insert_commit = true;
}

ResidencySets::ScopedDeferredCommit::~ScopedDeferredCommit() {
  defer_insert_commit = prev_;
}

size_t ResidencySets::committed_size() const {
  if (!enabled_) {
    return 0;
  }
  std::lock_guard<std::mutex> lk(mtx_);
  size_t total = 0;
  for (const auto& s : sets_) {
    std::lock_guard<std::mutex> set_lock(s->mtx);
    total += static_cast<size_t>(s->set->allocatedSize());
  }
  return total;
}

ResidencySets::ResidencySets(MTL::Device* d) {
  if (!d->supportsFamily(MTL::GPUFamilyMetal3)) {
    return; // enabled_ stays false, so everything below is a no-op
  }
  if (__builtin_available(macOS 15, iOS 18, *)) {
    device_ = d;
    enabled_ = true;
    // Per-set residency-set size, as a percentage of the device's recommended
    // max working-set size. Controls only how wired memory is distributed
    // across residency sets, never how much is wired; see metal::ResidencySets.
    // A value <= 0 or >= 100 puts everything in a single set.
    int pct = config::get("MLX_RESIDENCY_SET_MAX_PCT", 5);
    if (pct <= 0 || pct >= 100) {
      max_bytes_per_set_ = 0; // a single set holds everything
    } else {
      size_t ws = static_cast<size_t>(d->recommendedMaxWorkingSetSize());
      // Floor the cap so a small working set or a small percentage cannot ask
      // for an absurd number of sets. 64 MiB comfortably exceeds the
      // allocator's heap.
      max_bytes_per_set_ = std::max<size_t>(
          (ws / 100) * static_cast<size_t>(pct), size_t(64) << 20);
    }
    std::lock_guard<std::mutex> lk(mtx_);
    // Set 0 always exists and is the fallback when a later set cannot be
    // made, so failing to create it is fatal.
    std::string error;
    if (!add_set_locked(&error)) {
      std::ostringstream msg;
      msg << "[metal::Device] Unable to construct residency set.\n";
      if (!error.empty()) {
        msg << error << "\n";
      }
      throw std::runtime_error(msg.str());
    }
    if (int interval =
            config::get("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", 0);
        interval > 0) {
      refresh_thread_ = std::thread([this, interval] {
        std::vector<std::shared_ptr<Set>> to_refresh;
        std::unique_lock<std::mutex> lock(mtx_);
        while (!refresh_cv_.wait_for(
            lock, std::chrono::milliseconds(interval), [this] {
              return stop_refresh_;
            })) {
          flush_commits_locked();
          // Collect the sets under mtx_, but request residency with only
          // the set's own mutex. Under memory pressure requestResidency()
          // can stay in the kernel for a long time, and only a change to
          // that one set must wait for it. The shared pointers keep each set
          // alive while it is refreshed.
          to_refresh.clear();
          for (auto& s : sets_) {
            if (s->size != 0) {
              to_refresh.push_back(s);
            }
          }
          lock.unlock();
          {
            auto pool = new_scoped_memory_pool();
            // macOS can drop residency after GPU idle despite a standing
            // request.
            for (auto& s : to_refresh) {
              std::lock_guard<std::mutex> set_lock(s->mtx);
              s->set->requestResidency();
            }
          }
          lock.lock();
        }
      });
    }
  }
}

ResidencySets::~ResidencySets() {
  if (refresh_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(mtx_);
      stop_refresh_ = true;
    }
    refresh_cv_.notify_one();
    refresh_thread_.join();
  }
}

bool ResidencySets::add_set_locked(std::string* error_out) {
  NS::SharedPtr<MTL::ResidencySet> set;
  if (__builtin_available(macOS 15, iOS 18, *)) {
    auto pool = new_scoped_memory_pool();
    auto desc = MTL::ResidencySetDescriptor::alloc()->init()->autorelease();
    NS::Error* error = nullptr;
    set = NS::TransferPtr(device_->newResidencySet(desc, &error));
    if (set) {
      // A standing request, so allocations added to this set later are
      // covered without requesting residency again on every insert.
      set->requestResidency();
    } else if (error_out && error) {
      // The error is autoreleased into this pool, so copy its text out now.
      *error_out = error->localizedDescription()->utf8String();
    }
  }
  if (!set) {
    return false;
  }
  auto s = std::make_shared<Set>();
  s->set = std::move(set);
  sets_.push_back(std::move(s));
  num_sets_.store(sets_.size(), std::memory_order_release);
  if (config::get("MLX_RESIDENCY_DEBUG", 0)) {
    fprintf(
        stderr,
        "[residency] created residency set %zu (max_bytes_per_set=%zu MB)\n",
        sets_.size() - 1,
        max_bytes_per_set_ >> 20);
  }
  return true;
}

uint32_t ResidencySets::choose_set_locked(size_t bytes) {
  if (max_bytes_per_set_ == 0) {
    return 0;
  }
  const uint32_t none = static_cast<uint32_t>(sets_.size());
  uint32_t empty = none;
  uint32_t emptiest = 0;
  for (uint32_t i = 0; i < sets_.size(); ++i) {
    const size_t size = sets_[i]->size;
    if (size + bytes <= max_bytes_per_set_) {
      return i; // first fit
    }
    // Only reached by an allocation larger than the cap, which needs a set of
    // its own. Reusing an emptied one keeps the set count from growing.
    if (i != 0 && size == 0 && empty == none) {
      empty = i;
    }
    if (size < sets_[emptiest]->size) {
      emptiest = i;
    }
  }
  if (empty != none) {
    return empty;
  }
  if (sets_.size() < kMaxSets && add_set_locked()) {
    return static_cast<uint32_t>(sets_.size() - 1);
  }
  // At the cap, or the driver would not make another set. Filling the emptiest
  // set keeps them evenly sized, so each one still holds a bounded fraction of
  // the wired bytes.
  return emptiest;
}

uint32_t ResidencySets::add_to_set_locked(
    const MTL::Allocation* buf,
    Placement& at) {
  uint32_t idx = choose_set_locked(at.bytes);
  auto& s = *sets_[idx];
  {
    std::lock_guard<std::mutex> set_lock(s.mtx);
    s.set->addAllocation(buf);
  }
  s.size += at.bytes;
  total_wired_ += at.bytes;
  at.set_id = idx;
  return idx;
}

void ResidencySets::remove_from_set_locked(
    const MTL::Allocation* buf,
    Placement& at) {
  auto& s = *sets_[at.set_id];
  {
    std::lock_guard<std::mutex> set_lock(s.mtx);
    s.set->removeAllocation(buf);
  }
  // Subtract the size recorded at insert; allocatedSize() is never read back.
  s.size -= at.bytes;
  total_wired_ -= at.bytes;
  at.set_id = kNoSet;
}

void ResidencySets::commit_locked(uint32_t idx) {
  auto& s = *sets_[idx];
  std::lock_guard<std::mutex> set_lock(s.mtx);
  s.set->commit();
}

void ResidencySets::flush_commits_locked() {
  if (pending_commit_mask_ == 0) {
    return;
  }
  auto pool = new_scoped_memory_pool();
  uint32_t mask = pending_commit_mask_;
  while (mask != 0) {
    uint32_t idx = static_cast<uint32_t>(std::countr_zero(mask));
    commit_locked(idx);
    mask &= mask - 1;
  }
  pending_commit_mask_ = 0;
  has_pending_commits_.store(false, std::memory_order_release);
}

void ResidencySets::flush_commits() {
  if (!enabled_ || !has_pending_commits_.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::mutex> lk(mtx_);
  flush_commits_locked();
}

void ResidencySets::insert(MTL::Allocation* buf) {
  if (!enabled_) {
    return;
  }
  const size_t bytes = buf->allocatedSize();
  std::lock_guard<std::mutex> lk(mtx_);

  auto [it, inserted] = buf_to_set_.try_emplace(buf, Placement{kNoSet, bytes});
  if (!inserted) {
    assert(false && "allocation is already tracked");
    return;
  }
  // Stay within the wired limit. The excess is tracked but left out of any
  // set, and is added to one by resize() if the limit is raised later.
  if (total_wired_ + bytes > capacity_) {
    return;
  }
  uint32_t idx = add_to_set_locked(buf, it->second);
  assert(idx < kMaxSets);
  if (defer_insert_commit) {
    pending_commit_mask_ |= (uint32_t{1} << idx);
    has_pending_commits_.store(true, std::memory_order_release);
  } else {
    auto pool = new_scoped_memory_pool();
    commit_locked(idx);
    pending_commit_mask_ &= ~(uint32_t{1} << idx);
    if (pending_commit_mask_ == 0) {
      has_pending_commits_.store(false, std::memory_order_release);
    }
  }
}

void ResidencySets::erase(MTL::Allocation* buf) {
  if (!enabled_) {
    return;
  }
  std::lock_guard<std::mutex> lk(mtx_);
  auto it = buf_to_set_.find(buf);
  if (it == buf_to_set_.end()) {
    assert(false && "erasing an allocation that was never inserted");
    return;
  }
  if (it->second.set_id != kNoSet) {
    const uint32_t idx = it->second.set_id;
    remove_from_set_locked(buf, it->second);
    auto pool = new_scoped_memory_pool();
    commit_locked(idx);
    pending_commit_mask_ &= ~(uint32_t{1} << idx);
    if (pending_commit_mask_ == 0) {
      has_pending_commits_.store(false, std::memory_order_release);
    }
  }
  buf_to_set_.erase(it);
}

void ResidencySets::erase_batch(const std::vector<MTL::Allocation*>& bufs) {
  if (!enabled_ || bufs.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lk(mtx_);
  uint32_t touched_mask = 0;
  for (MTL::Allocation* buf : bufs) {
    auto it = buf_to_set_.find(buf);
    if (it == buf_to_set_.end()) {
      assert(false && "erasing an allocation that was never inserted");
      continue;
    }
    if (it->second.set_id != kNoSet) {
      const uint32_t idx = it->second.set_id;
      remove_from_set_locked(buf, it->second);
      touched_mask |= (uint32_t{1} << idx);
    }
    buf_to_set_.erase(it);
  }
  if (touched_mask != 0) {
    auto pool = new_scoped_memory_pool();
    uint32_t mask = touched_mask;
    while (mask != 0) {
      uint32_t idx = static_cast<uint32_t>(std::countr_zero(mask));
      commit_locked(idx);
      mask &= mask - 1;
    }
    pending_commit_mask_ &= ~touched_mask;
    if (pending_commit_mask_ == 0) {
      has_pending_commits_.store(false, std::memory_order_release);
    }
  }
}

void ResidencySets::erase_batch(MTL::Buffer* const* bufs, size_t count) {
  if (!enabled_ || count == 0) {
    return;
  }
  std::lock_guard<std::mutex> lk(mtx_);
  uint32_t touched_mask = 0;
  for (size_t i = 0; i < count; ++i) {
    MTL::Buffer* buf = bufs[i];
    if (buf->heap()) {
      continue;
    }
    auto it = buf_to_set_.find(buf);
    if (it == buf_to_set_.end()) {
      assert(false && "erasing an allocation that was never inserted");
      continue;
    }
    if (it->second.set_id != kNoSet) {
      const uint32_t idx = it->second.set_id;
      remove_from_set_locked(buf, it->second);
      touched_mask |= (uint32_t{1} << idx);
    }
    buf_to_set_.erase(it);
  }
  if (touched_mask != 0) {
    auto pool = new_scoped_memory_pool();
    uint32_t mask = touched_mask;
    while (mask != 0) {
      uint32_t idx = static_cast<uint32_t>(std::countr_zero(mask));
      commit_locked(idx);
      mask &= mask - 1;
    }
    pending_commit_mask_ &= ~touched_mask;
    if (pending_commit_mask_ == 0) {
      has_pending_commits_.store(false, std::memory_order_release);
    }
  }
}

void ResidencySets::resize(size_t size) {
  if (!enabled_) {
    return;
  }
  std::lock_guard<std::mutex> lk(mtx_);
  if (capacity_ == size) {
    flush_commits_locked();
    return;
  }
  capacity_ = size;

  uint32_t touched_mask = pending_commit_mask_;
  // The loops below only mutate map values, never insert or erase, so the
  // iterators stay valid across the whole walk.
  if (total_wired_ < capacity_) {
    // The budget grew: add allocations that now fit.
    for (auto& [buf, at] : buf_to_set_) {
      if (at.set_id != kNoSet || total_wired_ + at.bytes > capacity_) {
        continue;
      }
      uint32_t idx = add_to_set_locked(buf, at);
      touched_mask |= (uint32_t{1} << idx);
    }
  } else {
    // The budget shrank: remove allocations until we are back under it.
    for (auto& [buf, at] : buf_to_set_) {
      if (total_wired_ <= capacity_) {
        break;
      }
      if (at.set_id == kNoSet) {
        continue;
      }
      touched_mask |= (uint32_t{1} << at.set_id);
      remove_from_set_locked(buf, at);
    }
  }
  if (touched_mask != 0) {
    auto pool = new_scoped_memory_pool();
    uint32_t mask = touched_mask;
    while (mask != 0) {
      uint32_t idx = static_cast<uint32_t>(std::countr_zero(mask));
      commit_locked(idx);
      mask &= mask - 1;
    }
    pending_commit_mask_ = 0;
    has_pending_commits_.store(false, std::memory_order_release);
  }
}

void ResidencySets::attach_new_sets(MTL::CommandQueue* q, uint64_t& attached) {
  // Lock-free when there is nothing new, which is the common case. It also
  // covers the disabled case, where the count stays 0.
  if (num_sets_.load(std::memory_order_acquire) == attached) {
    return;
  }
  // Attach the new sets and record how far we got under a single lock hold,
  // so a set created in between cannot be missed.
  std::lock_guard<std::mutex> lk(mtx_);
  if (attached < sets_.size()) {
    std::vector<const MTL::ResidencySet*> sets;
    sets.reserve(sets_.size() - attached);
    for (uint64_t id = attached; id < sets_.size(); ++id) {
      sets.push_back(sets_[id]->set.get());
    }
    q->addResidencySets(sets.data(), sets.size());
    attached = sets_.size();
  }
}

void ResidencySets::prepare_for_commit(
    MTL::CommandQueue* q,
    uint64_t& attached) {
  if (num_sets_.load(std::memory_order_acquire) == attached &&
      !has_pending_commits_.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::mutex> lk(mtx_);
  if (attached < sets_.size()) {
    std::vector<const MTL::ResidencySet*> sets;
    sets.reserve(sets_.size() - attached);
    for (uint64_t id = attached; id < sets_.size(); ++id) {
      sets.push_back(sets_[id]->set.get());
    }
    q->addResidencySets(sets.data(), sets.size());
    attached = sets_.size();
  }
  flush_commits_locked();
}

} // namespace mlx::core::metal
