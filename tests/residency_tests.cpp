// Copyright © 2026 Apple Inc.

#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

#include "doctest/doctest.h"

#include "mlx/allocator.h"
#include "mlx/backend/metal/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/memory.h"
#include "mlx/mlx.h"

using namespace mlx::core;

namespace {

constexpr size_t MB = 1 << 20;

metal::ResidencySets& residency() {
  return metal::device(Device::gpu).residency_sets();
}

// Restores the wired limit, the cache limit and the set cap on scope exit so
// a failing assertion can't leak global state into the rest of the suite. A
// cache limit of 0 makes free() release (and unwire) immediately instead of
// recycling, so residency accounting is observable synchronously.
struct LimitGuard {
  size_t wired;
  size_t cache;
  size_t max_per_set;
  LimitGuard(size_t new_wired, size_t new_cache)
      : cache(set_cache_limit(new_cache)),
        max_per_set(residency().max_bytes_per_set()) {
    clear_cache();
    synchronize(); // retire command buffers still holding temporaries
    wired = set_wired_limit(new_wired);
  }
  ~LimitGuard() {
    residency().set_max_bytes_per_set(max_per_set);
    set_cache_limit(cache);
    set_wired_limit(wired);
  }
};

// Sum of a small graph, used to drive a command-buffer commit (and with it the
// residency attach path) while sets exist. Synchronizes so the command
// buffer's temporaries are released before the caller checks accounting.
void check_gpu_work() {
  auto x = sum(ones({256, 256}, float32));
  eval(x);
  CHECK_EQ(x.item<float>(), 65536.0f);
  synchronize();
}

} // namespace

TEST_CASE("test residency set wires nothing when the wired limit is zero") {
  if (!residency().enabled()) {
    INFO("skipped: needs a Metal 3 GPU on macOS >= 15");
    return;
  }
  LimitGuard guard(0, 0);

  // The default wired limit is 0, and at 0 nothing may be wired -- not even
  // the allocator's heap.
  CHECK_EQ(residency().wired_size(), 0);

  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 4; ++i) {
    bufs.push_back(allocator::allocator().malloc(4 * MB));
    CHECK_EQ(residency().wired_size(), 0);
  }
  for (auto buf : bufs) {
    allocator::allocator().free(buf);
  }
  CHECK_EQ(residency().wired_size(), 0);
}

TEST_CASE("test residency set never wires more than the wired limit") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  // Sample the baseline with a budget in place, so the allocator's heap is
  // already wired and only our own allocations move the total.
  set_wired_limit(256 * MB);
  const size_t baseline = residency().wired_size();
  const size_t limit = baseline + 8 * MB;
  set_wired_limit(limit);

  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 8; ++i) { // asks for 32 MB against an 8 MB budget
    bufs.push_back(allocator::allocator().malloc(4 * MB));
    CHECK_LE(residency().wired_size(), limit);
  }
  // Over budget overall, but the budget itself is still used.
  CHECK_GE(residency().wired_size(), baseline + 4 * MB);

  for (auto buf : bufs) {
    allocator::allocator().free(buf);
  }
  // Everything of ours is unwired again, exactly.
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test raising the wired limit wires already-allocated buffers") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);

  auto buf = allocator::allocator().malloc(8 * MB);
  CHECK_EQ(residency().wired_size(), 0);

  set_wired_limit(64 * MB);
  CHECK_GE(residency().wired_size(), 8 * MB);

  allocator::allocator().free(buf);
}

TEST_CASE("test lowering the wired limit unwires buffers") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(64 * MB, 0);
  const size_t baseline_with_budget = residency().wired_size();

  auto buf = allocator::allocator().malloc(8 * MB);
  CHECK_GE(residency().wired_size(), baseline_with_budget + 8 * MB);

  set_wired_limit(0);
  CHECK_EQ(residency().wired_size(), 0);

  // ...and comes back when the budget is restored.
  set_wired_limit(64 * MB);
  CHECK_GE(residency().wired_size(), baseline_with_budget + 8 * MB);

  allocator::allocator().free(buf);
}

TEST_CASE("test residency accounting is exact across free/realloc cycles") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(64 * MB, 0);

  // Baseline is whatever is wired with nothing of ours allocated (the heap).
  const size_t baseline = residency().wired_size();

  for (int i = 0; i < 32; ++i) {
    auto buf = allocator::allocator().malloc(8 * MB);
    CHECK_GE(residency().wired_size(), baseline + 8 * MB);
    allocator::allocator().free(buf);
    // Exact: erase subtracts the bytes recorded at insert, so repeated
    // cycles must not drift the running total.
    CHECK_EQ(residency().wired_size(), baseline);
  }
}

TEST_CASE("test wired allocations are spread across size-capped sets") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  const size_t max_per_set = 8 * MB;
  residency().set_max_bytes_per_set(max_per_set);
  set_wired_limit(128 * MB);
  const size_t baseline = residency().wired_size();
  const size_t baseline_sets = residency().num_sets();

  // Each buffer is over half the cap, so no two share a set.
  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 8; ++i) {
    bufs.push_back(allocator::allocator().malloc(5 * MB));
  }
  CHECK_EQ(residency().wired_size(), baseline + 8 * 5 * MB);
  CHECK_GT(residency().num_sets(), baseline_sets);
  // No set may exceed the cap while there is room to make more.
  CHECK_GE(residency().num_sets(), 8);

  // Sets created after the queue exists must still be attached before the
  // commit that could reference them.
  check_gpu_work();

  const size_t sets_before = residency().num_sets();
  for (auto buf : bufs) {
    allocator::allocator().free(buf);
  }
  CHECK_EQ(residency().wired_size(), baseline);

  // Emptied sets are reused rather than leaked, so cycling the same
  // allocations must not keep growing the set count.
  for (int cycle = 0; cycle < 4; ++cycle) {
    std::vector<allocator::Buffer> again;
    for (int i = 0; i < 8; ++i) {
      again.push_back(allocator::allocator().malloc(5 * MB));
    }
    CHECK_EQ(residency().num_sets(), sets_before);
    for (auto buf : again) {
      allocator::allocator().free(buf);
    }
  }
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test the set count stays within the command queue limit") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  // A tiny cap against a large budget asks for far more sets than a command
  // queue accepts; the count must saturate instead.
  residency().set_max_bytes_per_set(2 * MB);
  set_wired_limit(256 * MB);
  const size_t baseline = residency().wired_size();

  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 64; ++i) {
    bufs.push_back(allocator::allocator().malloc(2 * MB));
  }
  CHECK_LE(residency().num_sets(), 32);
  CHECK_EQ(residency().wired_size(), baseline + 64 * 2 * MB);

  // Attaching a saturated set set to a queue must not fail.
  check_gpu_work();

  for (auto buf : bufs) {
    allocator::allocator().free(buf);
  }
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test an allocation larger than the set cap is still wired") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  residency().set_max_bytes_per_set(4 * MB);
  set_wired_limit(128 * MB);
  const size_t baseline = residency().wired_size();

  auto big = allocator::allocator().malloc(32 * MB);
  CHECK_EQ(residency().wired_size(), baseline + 32 * MB);
  check_gpu_work();

  allocator::allocator().free(big);
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test a set cap of zero keeps everything in one set") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  residency().set_max_bytes_per_set(0);
  set_wired_limit(128 * MB);
  const size_t baseline = residency().wired_size();
  const size_t baseline_sets = residency().num_sets();

  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 16; ++i) {
    bufs.push_back(allocator::allocator().malloc(4 * MB));
  }
  CHECK_EQ(residency().num_sets(), baseline_sets);
  CHECK_EQ(residency().wired_size(), baseline + 16 * 4 * MB);

  for (auto buf : bufs) {
    allocator::allocator().free(buf);
  }
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test the wired limit is used up to its boundary") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  // Sample the baseline with a budget in place, then leave room for exactly one
  // more 4 MB allocation.
  set_wired_limit(256 * MB);
  const size_t baseline = residency().wired_size();
  set_wired_limit(baseline + 4 * MB);

  auto first = allocator::allocator().malloc(4 * MB);
  CHECK_EQ(residency().wired_size(), baseline + 4 * MB);

  // The budget is exactly full: the next allocation is tracked but not wired.
  auto second = allocator::allocator().malloc(4 * MB);
  CHECK_EQ(residency().wired_size(), baseline + 4 * MB);

  // Freeing the wired one does not promote the pending one.
  allocator::allocator().free(first);
  CHECK_EQ(residency().wired_size(), baseline);

  allocator::allocator().free(second);
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test a user buffer is not wired") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  set_wired_limit(256 * MB);
  const size_t baseline = residency().wired_size();

  // Page-aligned, so Metal can wrap it without a copy.
  const size_t page = static_cast<size_t>(getpagesize());
  constexpr int size = 4 * MB / sizeof(float);
  std::unique_ptr<float, decltype(&std::free)> data(
      static_cast<float*>(std::aligned_alloc(page, size * sizeof(float))),
      &std::free);
  REQUIRE(data != nullptr);
  std::fill_n(data.get(), size, 1.0f);
  {
    auto a = array(data.get(), Shape{size}, float32, [](void*) {});
    REQUIRE_EQ(a.data<float>(), data.get());
    CHECK_EQ(residency().wired_size(), baseline);

    // Raising the limit wires MLX's own allocations, but not this buffer.
    auto own = allocator::allocator().malloc(4 * MB);
    set_wired_limit(512 * MB);
    CHECK_EQ(residency().wired_size(), baseline + 4 * MB);

    auto b = sum(a);
    eval(b);
    CHECK_EQ(b.item<float>(), static_cast<float>(size));
    synchronize();
    allocator::allocator().free(own);
  }
  // Releasing the buffer must not touch the residency accounting.
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test residency deferred commit and batch trim") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(128 * MB, 64 * MB);
  // Prior tests may leave live sub-page non-heap buffers whose Metal driver
  // slab size (reported by MTLResidencySet.allocatedSize) exceeds their
  // individual MTLBuffer.allocatedSize, so track wired and committed baselines
  // separately and verify exact deltas for page-aligned 4 MB allocations.
  const size_t wired_baseline = residency().wired_size();
  const size_t committed_baseline = residency().committed_size();
  CHECK_GE(committed_baseline, wired_baseline);

  // CPU-side allocations outside gpu::eval commit immediately without waiting
  // for a later GPU submission.
  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 4; ++i) {
    bufs.push_back(allocator::allocator().malloc(4 * MB));
  }
  CHECK_EQ(residency().wired_size(), wired_baseline + 16 * MB);
  CHECK_EQ(residency().committed_size(), committed_baseline + 16 * MB);

  // Inside a deferred-commit scope (used by gpu::eval), allocations update
  // wired_size() synchronously for budget enforcement while deferring Metal
  // residency set commit() until prepare_for_commit().
  {
    metal::ResidencySets::ScopedDeferredCommit defer_scope;
    for (int i = 0; i < 4; ++i) {
      bufs.push_back(allocator::allocator().malloc(4 * MB));
    }
    CHECK_EQ(residency().wired_size(), wired_baseline + 32 * MB);
    CHECK_EQ(residency().committed_size(), committed_baseline + 16 * MB);
  }

  // Drive GPU work so prepare_for_commit() flushes pending residency sets,
  // then clear any small temporaries that check_gpu_work() left cached.
  check_gpu_work();
  clear_cache();
  CHECK_EQ(get_cache_memory(), 0);
  CHECK_EQ(residency().wired_size(), wired_baseline + 32 * MB);
  CHECK_EQ(residency().committed_size(), committed_baseline + 32 * MB);

  // Real GPU eval() allocates under ScopedDeferredCommit and flushes on
  // gpu::finalize() -> CommandEncoder::commit().
  {
    auto gpu_arr = ones({static_cast<int>(4 * MB / sizeof(float))}, float32);
    eval(gpu_arr);
    synchronize();
    const size_t wired_delta = residency().wired_size() - wired_baseline;
    const size_t committed_delta =
        residency().committed_size() - committed_baseline;
    CHECK_GE(wired_delta, 36 * MB);
    CHECK_EQ(committed_delta, wired_delta);
  }
  clear_cache();
  CHECK_EQ(residency().wired_size(), wired_baseline + 32 * MB);
  CHECK_EQ(residency().committed_size(), committed_baseline + 32 * MB);

  for (auto buf : bufs) {
    allocator::allocator().free(buf);
  }
  CHECK_EQ(get_cache_memory(), 32 * MB);
  CHECK_EQ(residency().wired_size(), wired_baseline + 32 * MB);
  CHECK_EQ(residency().committed_size(), committed_baseline + 32 * MB);

  // Batch-trim half the cache and verify both wired_size and committed_size
  // drop synchronously.
  size_t freed = trim_cache(16 * MB);
  CHECK_EQ(freed, 16 * MB);
  CHECK_EQ(get_cache_memory(), 16 * MB);
  CHECK_EQ(residency().wired_size(), wired_baseline + 16 * MB);
  CHECK_EQ(residency().committed_size(), committed_baseline + 16 * MB);

  clear_cache();
  CHECK_EQ(get_cache_memory(), 0);
  CHECK_EQ(residency().wired_size(), wired_baseline);
  CHECK_EQ(residency().committed_size(), committed_baseline);
}

TEST_CASE("test metal resource limit evicts LRU batch without underflow") {
  constexpr size_t kBufSize = 256 * 1024; // 256 KiB
  auto old_cache = set_cache_limit(64 * MB);
  clear_cache();
  synchronize();

  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 40; ++i) {
    bufs.push_back(allocator::allocator().malloc(kBufSize));
  }
  for (auto b : bufs) {
    allocator::allocator().free(b);
  }
  const size_t cached_before = get_cache_memory();
  CHECK_EQ(cached_before, 40 * kBufSize);

  // Hit num_resources_ >= resource_limit_ while mem_required < gc_limit_.
  auto& alloc = static_cast<metal::MetalAllocator&>(allocator::allocator());
  const size_t current_resources = alloc.get_num_resources();
  const size_t old_res_limit = alloc.set_resource_limit(current_resources);
  struct ResLimitGuard {
    metal::MetalAllocator& a;
    size_t old_val;
    ~ResLimitGuard() {
      a.set_resource_limit(old_val);
    }
  } res_guard{alloc, old_res_limit};

  // Request a 4 MiB buffer that misses the 256 KiB cache entries.
  auto miss = allocator::allocator().malloc(4 * MB);
  // Must evict only a bounded 16-buffer LRU batch rather than wiping cache,
  // and num_resources_ must reflect the completed releases + 1 new buffer.
  CHECK_EQ(get_cache_memory(), (40 - 16) * kBufSize);
  CHECK_EQ(alloc.get_num_resources(), current_resources - 16 + 1);

  allocator::allocator().free(miss);
  clear_cache();
  CHECK_EQ(get_cache_memory(), 0);
  CHECK_EQ(alloc.get_num_resources(), current_resources - 40);
  set_cache_limit(old_cache);
}

TEST_CASE("test metal concurrent clear_cache and resource limit releases") {
  constexpr size_t kBufSize = 64 * 1024; // 64 KiB
  constexpr int kNumBufs = 128;
  auto old_cache = set_cache_limit(64 * MB);
  clear_cache();
  synchronize();

  auto& alloc = static_cast<metal::MetalAllocator&>(allocator::allocator());
  const size_t base_resources = alloc.get_num_resources();

  // Seed cache and verify concurrent clear_cache() waits for in-flight
  // detached releases to finish before returning.
  for (int round = 0; round < 5; ++round) {
    std::vector<allocator::Buffer> bufs;
    bufs.reserve(kNumBufs);
    for (int i = 0; i < kNumBufs; ++i) {
      bufs.push_back(allocator::allocator().malloc(kBufSize));
    }
    for (auto b : bufs) {
      allocator::allocator().free(b);
    }
    CHECK_EQ(alloc.get_num_resources(), base_resources + kNumBufs);

    std::atomic<bool> start{false};
    std::thread trimmer([&] {
      while (!start.load(std::memory_order_acquire)) {
      }
      trim_cache(0);
    });
    std::thread clearer([&] {
      while (!start.load(std::memory_order_acquire)) {
      }
      clear_cache();
      CHECK_EQ(get_cache_memory(), 0);
      CHECK_EQ(alloc.get_num_resources(), base_resources);
    });
    start.store(true, std::memory_order_release);
    trimmer.join();
    clearer.join();
    CHECK_EQ(get_cache_memory(), 0);
    CHECK_EQ(alloc.get_num_resources(), base_resources);
  }

  // Concurrent malloc under a tight resource_limit_ must wait for in-flight
  // releases rather than spuriously failing or exceeding the limit.
  {
    std::vector<allocator::Buffer> seed;
    seed.reserve(32);
    for (int i = 0; i < 32; ++i) {
      seed.push_back(allocator::allocator().malloc(kBufSize));
    }
    for (auto b : seed) {
      allocator::allocator().free(b);
    }
    const size_t tight_limit = base_resources + 32;
    const size_t old_res_limit = alloc.set_resource_limit(tight_limit);
    struct ResLimitGuard {
      metal::MetalAllocator& a;
      size_t old_val;
      ~ResLimitGuard() {
        a.set_resource_limit(old_val);
      }
    } res_guard{alloc, old_res_limit};

    std::atomic<bool> start{false};
    std::atomic<int> failures{0};
    auto worker = [&] {
      while (!start.load(std::memory_order_acquire)) {
      }
      try {
        auto b = allocator::allocator().malloc(4 * MB);
        allocator::allocator().free(b);
      } catch (...) {
        ++failures;
      }
    };
    std::thread t1(worker);
    std::thread t2(worker);
    start.store(true, std::memory_order_release);
    t1.join();
    t2.join();
    CHECK_EQ(failures.load(), 0);
  }

  clear_cache();
  CHECK_EQ(alloc.get_num_resources(), base_resources);
  set_cache_limit(old_cache);
}
