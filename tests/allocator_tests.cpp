// Copyright © 2023-2026 Apple Inc.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

#include "doctest/doctest.h"

#include "mlx/allocator.h"
#include "mlx/backend/common/buffer_cache.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/device.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/scheduler.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

TEST_CASE("test simple allocations") {
  {
    auto buffer = allocator::allocator().malloc(sizeof(float));
    auto fptr = static_cast<float*>(buffer.raw_ptr());
    *fptr = 0.5f;
    CHECK_EQ(*fptr, 0.5f);
    allocator::allocator().free(buffer);
  }

  {
    auto buffer = allocator::allocator().malloc(128 * sizeof(int));
    int* ptr = static_cast<int*>(buffer.raw_ptr());
    for (int i = 0; i < 128; ++i) {
      ptr[i] = i;
    }
    allocator::allocator().free(buffer);
  }

  {
    auto buffer = allocator::allocator().malloc(0);
    allocator::allocator().free(buffer);
  }
}

TEST_CASE("test size of a zero-sized allocation") {
  auto buffer = allocator::allocator().malloc(0);
  CHECK_EQ(allocator::allocator().size(buffer), 0);
  allocator::allocator().free(buffer);

  auto x = zeros({0});
  auto y = remainder(x, array(2.0f));
  eval(y);
  CHECK_EQ(y.size(), 0);
}

TEST_CASE("test peak memory is the largest active memory") {
  clear_cache();
  reset_peak_memory();
  size_t size = 1 << 20;
  size_t active_with_buffer = 0;
  for (int i = 0; i < 10; ++i) {
    auto buffer = allocator::allocator().malloc(size);
    active_with_buffer = std::max(active_with_buffer, get_active_memory());
    allocator::allocator().free(buffer);
  }
  CHECK_GE(get_peak_memory(), active_with_buffer);
  CHECK_GE(get_peak_memory(), size);
  CHECK_LT(get_peak_memory(), 5 * size);
  clear_cache();
}

TEST_CASE("test memory stats are readable while another thread allocates") {
  std::atomic<bool> done{false};
  std::thread allocating([&done] {
    for (int i = 0; i < 1000; ++i) {
      auto buffer = allocator::allocator().malloc(4096);
      allocator::allocator().free(buffer);
    }
    done = true;
  });
  bool peak_never_decreased = true;
  auto last_peak = get_peak_memory();
  do {
    get_active_memory();
    get_cache_memory();
    get_memory_limit();
    allocator::over_memory_limit();
    auto peak = get_peak_memory();
    peak_never_decreased = peak_never_decreased && peak >= last_peak;
    last_peak = peak;
  } while (!done);
  allocating.join();
  CHECK(peak_never_decreased);
  CHECK_GE(get_peak_memory(), 4096);
}

TEST_CASE("test over memory limit follows the memory limit") {
  auto buffer = allocator::allocator().malloc(1 << 20);
  auto old_limit = set_memory_limit(1);
  CHECK(allocator::over_memory_limit());
  set_memory_limit(std::numeric_limits<size_t>::max());
  CHECK_FALSE(allocator::over_memory_limit());
  set_memory_limit(old_limit);
  allocator::allocator().free(buffer);
}

TEST_CASE("test large allocations") {
  size_t size = 1 << 30;
  for (int i = 0; i < 100; ++i) {
    auto buffer = allocator::allocator().malloc(size);
    allocator::allocator().free(buffer);
  }
}

TEST_CASE("test cached allocation keeps capacity") {
  auto old_limit = set_cache_limit(1 << 20);
  clear_cache();

  auto large = allocator::allocator().malloc(8192);
  allocator::allocator().free(large);
  auto cached = get_cache_memory();
  CHECK_GE(cached, 8192);

  auto small = allocator::allocator().malloc(6000);
  CHECK_GE(allocator::allocator().size(small), cached);
  allocator::allocator().free(small);
  CHECK_GE(get_cache_memory(), cached);

  clear_cache();
  set_cache_limit(old_limit);
}

TEST_CASE("test array buffer size") {
  auto a = array({1.0f, 2.0f, 3.0f, 4.0f});
  auto view = reshape(a, {2, 2});

  CHECK_THROWS_AS(get_array_buffer_size({view}), std::invalid_argument);

  eval(view);
  auto a_size = a.buffer_size();
  CHECK_EQ(get_array_buffer_size({}), 0);
  CHECK_EQ(get_array_buffer_size({a}), a_size);
  CHECK_EQ(get_array_buffer_size({a, a}), a_size);
  CHECK_EQ(get_array_buffer_size({a, view}), a_size);

  auto b = array({5.0f, 6.0f});
  CHECK_EQ(get_array_buffer_size({a, b}), a_size + b.buffer_size());
  CHECK_EQ(get_array_buffer_size({array({})}), 0);
}

TEST_CASE("test clear cache synchronizes cpu streams") {
  if (is_available(Device{Device::gpu})) {
    return;
  }

  auto old_limit = set_cache_limit(1 << 20);
  clear_cache();

  auto cached = allocator::allocator().malloc(8192);
  allocator::allocator().free(cached);
  CHECK_GE(get_cache_memory(), 8192);

  auto task_started = std::make_shared<std::promise<void>>();
  auto task_started_future = task_started->get_future();
  auto release_task = std::make_shared<std::promise<void>>();
  auto release_task_future = release_task->get_future().share();
  auto task_finished = std::make_shared<std::promise<void>>();
  auto task_finished_future = task_finished->get_future();
  auto clear_finished = std::make_shared<std::promise<void>>();
  auto clear_finished_future = clear_finished->get_future();

  auto stream = new_stream(Device{Device::cpu});
  scheduler::enqueue(
      stream, [task_started, release_task_future, task_finished] {
        task_started->set_value();
        release_task_future.wait();
        task_finished->set_value();
      });

  task_started_future.wait();

  std::thread clear_thread([clear_finished] {
    clear_cache();
    clear_finished->set_value();
  });

  CHECK_EQ(
      clear_finished_future.wait_for(std::chrono::milliseconds(50)),
      std::future_status::timeout);

  release_task->set_value();

  CHECK_EQ(
      task_finished_future.wait_for(std::chrono::seconds(10)),
      std::future_status::ready);
  CHECK_EQ(
      clear_finished_future.wait_for(std::chrono::seconds(10)),
      std::future_status::ready);
  clear_thread.join();

  set_cache_limit(old_limit);
}

TEST_CASE("test trim_cache evicts LRU tail") {
  constexpr size_t kMB = 1ULL << 20;
  auto old_limit = set_cache_limit(32 * kMB);
  clear_cache();

  // Allocate 3 distinct sizes so reuse is unambiguous, then free in order
  // cold (LRU) -> warm -> hot (MRU).
  auto b_cold = allocator::allocator().malloc(1 * kMB);
  auto b_warm = allocator::allocator().malloc(2 * kMB);
  auto b_hot = allocator::allocator().malloc(3 * kMB);
  void* hot_ptr = b_hot.ptr();

  allocator::allocator().free(b_cold);
  allocator::allocator().free(b_warm);
  allocator::allocator().free(b_hot);
  CHECK_EQ(get_cache_memory(), 6 * kMB);

  // Trimming to >= current cache size is a no-op.
  CHECK_EQ(trim_cache(6 * kMB), 0);
  CHECK_EQ(trim_cache(16 * kMB), 0);
  CHECK_EQ(get_cache_memory(), 6 * kMB);

  // Trim down to 4 MiB: evicts b_cold (1 MiB) and b_warm (2 MiB) from LRU tail,
  // preserving b_hot (3 MiB) at MRU head.
  size_t freed = trim_cache(4 * kMB);
  CHECK_EQ(freed, 3 * kMB);
  CHECK_EQ(get_cache_memory(), 3 * kMB);

  auto reused = allocator::allocator().malloc(3 * kMB);
  CHECK_EQ(reused.ptr(), hot_ptr);
  CHECK_EQ(get_cache_memory(), 0);
  allocator::allocator().free(reused);
  CHECK_EQ(get_cache_memory(), 3 * kMB);

  // Trim down to 0 releases everything remaining.
  CHECK_EQ(trim_cache(0), 3 * kMB);
  CHECK_EQ(get_cache_memory(), 0);

  set_cache_limit(old_limit);
}

TEST_CASE("test free keeps MRU buffer and evicts LRU tail when cache is full") {
  if (!is_available(Device{Device::gpu})) {
    return;
  }
  constexpr size_t kMB = 1ULL << 20;
  auto old_limit = set_cache_limit(4 * kMB);
  clear_cache();

  auto b_cold = allocator::allocator().malloc(2 * kMB);
  auto b_warm = allocator::allocator().malloc(2 * kMB);
  auto b_hot = allocator::allocator().malloc(3 * kMB);
  void* hot_ptr = b_hot.ptr();

  // Fill cache to the 4 MiB limit with cold (LRU) and warm.
  allocator::allocator().free(b_cold);
  allocator::allocator().free(b_warm);
  CHECK_EQ(get_cache_memory(), 4 * kMB);

  // Freeing b_hot (3 MiB) into a full 4 MiB cache must retain b_hot at MRU
  // head and evict cold/warm from the LRU tail instead of destroying b_hot.
  allocator::allocator().free(b_hot);
  CHECK_EQ(get_cache_memory(), 3 * kMB);

  auto reused = allocator::allocator().malloc(3 * kMB);
  CHECK_EQ(reused.ptr(), hot_ptr);
  CHECK_EQ(get_cache_memory(), 0);
  allocator::allocator().free(reused);
  CHECK_EQ(get_cache_memory(), 3 * kMB);

  // Lowering cache limit must immediately trim cached excess.
  set_cache_limit(1 * kMB);
  CHECK_LE(get_cache_memory(), 1 * kMB);

  clear_cache();
  set_cache_limit(old_limit);
}

TEST_CASE("test size-class padded tensors remain donatable and contiguous") {
  constexpr size_t kMB = 1ULL << 20;
  auto old_limit = set_cache_limit(64 * kMB);
  clear_cache();

  // Sizes that round up by more than 16 KiB on Metal (256 KiB + 4 B,
  // 512 KiB + 4 B -> +32 KiB, 16 MiB + 4 B -> +1 MiB).
  const std::vector<int> counts = {
      (256 * 1024) / 4 + 1,
      (512 * 1024) / 4 + 1,
      (16 * 1024 * 1024) / 4 + 1,
  };

  for (int n : counts) {
    clear_cache();
    // Contiguous must zero-copy share the freshly allocated buffer.
    auto x = ones({n}, float32);
    eval(x);
    void* x_ptr = x.buffer().ptr();
    auto c = contiguous(x);
    eval(c);
    CHECK_EQ(c.buffer().ptr(), x_ptr);
    c = array(0.0f);
    x = array(0.0f);

    // Unary op on a unique (donatable) tensor must donate in place.
    clear_cache();
    auto a = ones({n}, float32);
    eval(a);
    synchronize(); // ensure completion handler drops synchronizer's retention
    void* a_ptr = a.buffer().ptr();
    a = abs(a);
    eval(a);
    CHECK_EQ(a.buffer().ptr(), a_ptr);
    synchronize();
  }

  // A small contiguous slice of a much larger buffer must still copy on
  // contiguous() and refuse donation on abs() so it does not pin 16 MiB.
  {
    clear_cache();
    auto big = ones({4 * 1024 * 1024}, float32); // 16 MiB
    eval(big);
    synchronize();
    void* big_ptr = big.buffer().ptr();
    auto s = slice(big, {0}, {1024});
    eval(s);
    synchronize();
    auto c = contiguous(s);
    eval(c);
    CHECK_NE(c.buffer().ptr(), big_ptr);
    CHECK_LT(c.buffer_size(), 1 * kMB);

    big = array(0.0f);
    auto y = abs(s);
    s = array(0.0f);
    eval(y);
    CHECK_NE(y.buffer().ptr(), big_ptr);
    CHECK_LT(y.buffer_size(), 1 * kMB);
    synchronize();
  }

  // Warm-cache hit: a 16 MiB + 4 B tensor reusing a cached 18 MiB buffer
  // (via bounded reuse slack on Metal) must remain zero-copy on contiguous()
  // and donatable on abs(), while a small slice of it still copies/refuses
  // donation.
  {
    clear_cache();
    auto cached_18mb = allocator::allocator().malloc(18 * kMB);
    void* cached_ptr = cached_18mb.ptr();
    allocator::allocator().free(cached_18mb);

    auto x = ones({4 * 1024 * 1024 + 1}, float32); // 16 MiB + 4 B
    eval(x);
    synchronize();
    void* x_ptr = x.buffer().ptr();
    if (metal::is_available()) {
      CHECK_EQ(x_ptr, cached_ptr);
      CHECK_EQ(x.buffer_size(), 18 * kMB);
    }

    auto c = contiguous(x);
    eval(c);
    CHECK_EQ(c.buffer().ptr(), x_ptr);
    c = array(0.0f);
    synchronize();

    // Small slice of the 18 MiB-backed tensor must still copy on contiguous().
    auto s = slice(x, {0}, {1024});
    eval(s);
    synchronize();
    auto cs = contiguous(s);
    eval(cs);
    CHECK_NE(cs.buffer().ptr(), x_ptr);
    CHECK_LT(cs.buffer_size(), 1 * kMB);
    cs = array(0.0f);
    s = array(0.0f);
    synchronize();

    // Full tensor must donate its 18 MiB buffer in place.
    x = abs(x);
    eval(x);
    CHECK_EQ(x.buffer().ptr(), x_ptr);
    synchronize();
  }

  clear_cache();
  set_cache_limit(old_limit);
}

TEST_CASE("test buffer_cache pop_mru and global lru_seq merge eviction") {
  struct FakeBuf {
    size_t size;
    int id;
  };
  std::vector<int> freed_ids;
  auto make_cache = [&]() {
    return BufferCache<FakeBuf>(
        4096,
        [](FakeBuf* b) { return b->size; },
        [&](FakeBuf* b) { freed_ids.push_back(b->id); });
  };

  // pop_mru removes head without invoking free_.
  {
    FakeBuf a{4096, 1}, b{8192, 2};
    auto cache = make_cache();
    cache.recycle_to_cache(&a, 1);
    cache.recycle_to_cache(&b, 2);
    CHECK_EQ(cache.cache_size(), 12288);

    FakeBuf* popped = cache.pop_mru();
    CHECK_EQ(popped, &b);
    CHECK_EQ(cache.cache_size(), 4096);
    CHECK(freed_ids.empty());
    cache.clear();
    CHECK_EQ(freed_ids, std::vector<int>{1});
    freed_ids.clear();
  }

  // Interleaved global lru_seq across two caches evicts oldest-first.
  {
    FakeBuf h1{4096, 10}, d1{4096, 20}, h2{4096, 30}, d2{4096, 40};
    auto dev_cache = make_cache();
    auto host_cache = make_cache();
    host_cache.recycle_to_cache(&h1, 1);
    dev_cache.recycle_to_cache(&d1, 2);
    host_cache.recycle_to_cache(&h2, 3);
    dev_cache.recycle_to_cache(&d2, 4);

    size_t freed = 0;
    while (freed < 12288) {
      if (host_cache.empty() ||
          (!dev_cache.empty() &&
           dev_cache.tail_lru_seq() < host_cache.tail_lru_seq())) {
        freed += dev_cache.release_oldest_one();
      } else {
        freed += host_cache.release_oldest_one();
      }
    }
    CHECK_EQ(freed_ids, std::vector<int>({10, 20, 30}));
    CHECK_EQ(dev_cache.cache_size(), 4096);
    CHECK(host_cache.empty());
  }
}

TEST_CASE("test multi-batch trim_cache and clear_cache") {
  constexpr size_t kBufSize = 64 * 1024; // 64 KiB
  constexpr size_t kCount = 150; // > kEvictBatchSize (64)
  auto old_limit = set_cache_limit(64ULL << 20);
  clear_cache();

  std::vector<allocator::Buffer> bufs;
  bufs.reserve(kCount);
  for (size_t i = 0; i < kCount; ++i) {
    bufs.push_back(allocator::allocator().malloc(kBufSize));
  }
  for (auto b : bufs) {
    allocator::allocator().free(b);
  }
  CHECK_EQ(get_cache_memory(), kCount * kBufSize);

  // Trim across > 1 batch (evicts 100 buffers -> 2 batches of 64 + 36).
  size_t freed = trim_cache(50 * kBufSize);
  CHECK_EQ(freed, 100 * kBufSize);
  CHECK_EQ(get_cache_memory(), 50 * kBufSize);

  // Clear remaining buffers.
  clear_cache();
  CHECK_EQ(get_cache_memory(), 0);

  set_cache_limit(old_limit);
}

TEST_CASE("test buffer_cache small buckets fifo and bitmask boundaries") {
  struct FakeBuf {
    size_t size;
    int id;
  };
  constexpr size_t kPage = 4096;

  // Strict FIFO within a small-page bucket.
  {
    FakeBuf a1{kPage, 1}, a2{kPage, 2}, a3{kPage, 3};
    std::vector<int> freed_ids;
    BufferCache<FakeBuf> cache(
        kPage,
        [](FakeBuf* b) { return b->size; },
        [&](FakeBuf* b) { freed_ids.push_back(b->id); });
    cache.recycle_to_cache(&a1, 1);
    cache.recycle_to_cache(&a2, 2);
    cache.recycle_to_cache(&a3, 3);
    CHECK_EQ(cache.cache_size(), 3 * kPage);
    CHECK_EQ(cache.reuse_from_cache(0), nullptr);
    CHECK_EQ(cache.reuse_from_cache(kPage), &a1);
    CHECK_EQ(cache.reuse_from_cache(kPage), &a2);
    CHECK_EQ(cache.reuse_from_cache(kPage), &a3);
    CHECK_EQ(cache.reuse_from_cache(kPage), nullptr);
    CHECK(cache.empty());
    CHECK_EQ(cache.cache_size(), 0);
    CHECK(freed_ids.empty());
  }

  // Closest-size lookup across bitmask boundaries (bits 0, 31, 62, 63) and
  // across the 64-page -> large_pool_ boundary (65 pages).
  {
    FakeBuf p1{1 * kPage, 10};
    FakeBuf p32{32 * kPage, 11};
    FakeBuf p64{64 * kPage, 12};
    FakeBuf p65_a{65 * kPage, 13};
    FakeBuf p65_b{65 * kPage, 14};
    std::vector<int> freed_ids;
    BufferCache<FakeBuf> cache(
        kPage,
        [](FakeBuf* b) { return b->size; },
        [&](FakeBuf* b) { freed_ids.push_back(b->id); });
    cache.recycle_to_cache(&p1, 10);
    cache.recycle_to_cache(&p32, 11);
    cache.recycle_to_cache(&p64, 12);
    cache.recycle_to_cache(&p65_a, 13);
    cache.recycle_to_cache(&p65_b, 14);

    // Request 30 pages: upper_bound = 32 pages (exclusive), so p32 must miss.
    CHECK_EQ(cache.reuse_from_cache(30 * kPage), nullptr);
    // Request 31 pages: upper_bound = 33 pages, hits bit 31 (p32).
    CHECK_EQ(cache.reuse_from_cache(31 * kPage), &p32);
    CHECK_EQ(cache.reuse_from_cache(31 * kPage), nullptr);

    // Request 63 pages: upper_bound = 65 pages, hits bit 63 (p64).
    CHECK_EQ(cache.reuse_from_cache(63 * kPage), &p64);

    // Bucket 63 is now empty; requesting 64 pages crosses into large_pool_
    // (upper_bound = 66 pages) and pops p65_a then p65_b in strict FIFO order.
    CHECK_EQ(cache.reuse_from_cache(64 * kPage), &p65_a);
    CHECK_EQ(cache.reuse_from_cache(64 * kPage), &p65_b);
    CHECK_EQ(cache.reuse_from_cache(64 * kPage), nullptr);

    // Only p1 remains.
    CHECK_EQ(cache.cache_size(), kPage);
    CHECK_EQ(cache.reuse_from_cache(kPage), &p1);
    CHECK(cache.empty());
    CHECK(freed_ids.empty());
  }
}

TEST_CASE("test buffer_cache unaligned large_pool vs small_buckets precedence") {
  struct FakeBuf {
    size_t size;
    int id;
  };
  constexpr size_t kPage = 4096;

  // Case 1: unaligned buffer in large_pool_ (6000) beats small bucket (8192)
  // for a 5000-byte request (upper_bound = 10000).
  {
    FakeBuf small_2p{2 * kPage, 1};
    FakeBuf unaligned_6k{6000, 2};
    std::vector<int> freed_ids;
    BufferCache<FakeBuf> cache(
        kPage,
        [](FakeBuf* b) { return b->size; },
        [&](FakeBuf* b) { freed_ids.push_back(b->id); });
    cache.recycle_to_cache(&small_2p, 1);
    cache.recycle_to_cache(&unaligned_6k, 2);

    CHECK_EQ(cache.reuse_from_cache(5000), &unaligned_6k);
    CHECK_EQ(cache.reuse_from_cache(5000), &small_2p);
    CHECK(cache.empty());
    CHECK(freed_ids.empty());
  }

  // Case 2: small bucket (8192) beats unaligned large_pool_ (9000) for a
  // 5000-byte request (upper_bound = 10000).
  {
    FakeBuf small_2p{2 * kPage, 3};
    FakeBuf unaligned_9k{9000, 4};
    std::vector<int> freed_ids;
    BufferCache<FakeBuf> cache(
        kPage,
        [](FakeBuf* b) { return b->size; },
        [&](FakeBuf* b) { freed_ids.push_back(b->id); });
    cache.recycle_to_cache(&small_2p, 3);
    cache.recycle_to_cache(&unaligned_9k, 4);

    CHECK_EQ(cache.reuse_from_cache(5000), &small_2p);
    CHECK_EQ(cache.reuse_from_cache(5000), &unaligned_9k);
    CHECK(cache.empty());
    CHECK(freed_ids.empty());
  }

  // Case 3: exact small hit (4096) with sub-page and super-page entries in
  // large_pool_.
  {
    FakeBuf sub_1k{1024, 5};
    FakeBuf small_1p{kPage, 6};
    FakeBuf unaligned_5k{5000, 7};
    std::vector<int> freed_ids;
    BufferCache<FakeBuf> cache(
        kPage,
        [](FakeBuf* b) { return b->size; },
        [&](FakeBuf* b) { freed_ids.push_back(b->id); });
    cache.recycle_to_cache(&sub_1k, 5);
    cache.recycle_to_cache(&small_1p, 6);
    cache.recycle_to_cache(&unaligned_5k, 7);

    CHECK_EQ(cache.reuse_from_cache(kPage), &small_1p);
    CHECK_EQ(cache.reuse_from_cache(900), &sub_1k);
    CHECK_EQ(cache.reuse_from_cache(4500), &unaligned_5k);
    CHECK(cache.empty());
    CHECK(freed_ids.empty());
  }
}

TEST_CASE("test buffer_cache lru eviction, extraction, clear, and holder pool") {
  struct FakeBuf {
    size_t size;
    int id;
  };
  constexpr size_t kPage = 4096;

  // pop_mru and pop_oldest_one keep per-size FIFO intact and clear bitmask.
  {
    FakeBuf s1{kPage, 1}, u1{5000, 2}, s2{kPage, 3}, s3{kPage, 4},
        l1{65 * kPage, 5};
    std::vector<int> freed_ids;
    BufferCache<FakeBuf> cache(
        kPage,
        [](FakeBuf* b) { return b->size; },
        [&](FakeBuf* b) { freed_ids.push_back(b->id); });
    cache.recycle_to_cache(&s1, 1);
    cache.recycle_to_cache(&u1, 2);
    cache.recycle_to_cache(&s2, 3);
    cache.recycle_to_cache(&s3, 4);
    cache.recycle_to_cache(&l1, 5);

    // MRU is l1, then s3.
    CHECK_EQ(cache.pop_mru(), &l1);
    CHECK_EQ(cache.pop_mru(), &s3);
    // LRU tail is s1 (seq=1), then u1 (seq=2).
    CHECK_EQ(cache.tail_lru_seq(), 1);
    size_t freed_bytes = 0;
    CHECK_EQ(cache.pop_oldest_one(freed_bytes), &s1);
    CHECK_EQ(freed_bytes, kPage);
    CHECK_EQ(cache.pop_oldest_one(freed_bytes), &u1);
    CHECK_EQ(freed_bytes, 5000);
    // Only s2 remains in small bucket 0.
    CHECK_EQ(cache.cache_size(), kPage);
    CHECK_EQ(cache.reuse_from_cache(kPage), &s2);
    CHECK(cache.empty());
    CHECK_EQ(cache.pop_mru(), nullptr);
    CHECK_EQ(cache.pop_oldest_one(freed_bytes), nullptr);
    CHECK_EQ(freed_bytes, 0);
    CHECK(freed_ids.empty());
  }

  // extract_lru_batch, extract_lru_count_batch, extract_lru_buffers,
  // extract_lru_count, and extract_all across mixed small + large entries.
  {
    FakeBuf b1{kPage, 10}, b2{6000, 11}, b3{2 * kPage, 12},
        b4{65 * kPage, 13}, b5{kPage, 14};
    std::vector<int> freed_ids;
    BufferCache<FakeBuf> cache(
        kPage,
        [](FakeBuf* b) { return b->size; },
        [&](FakeBuf* b) { freed_ids.push_back(b->id); });
    cache.recycle_to_cache(&b1, 10);
    cache.recycle_to_cache(&b2, 11);
    cache.recycle_to_cache(&b3, 12);
    cache.recycle_to_cache(&b4, 13);
    cache.recycle_to_cache(&b5, 14);

    FakeBuf* batch[4]{};
    size_t out_count = 0;
    size_t bytes = cache.extract_lru_batch(kPage + 1, batch, 4, out_count);
    CHECK_EQ(out_count, 2);
    CHECK_EQ(batch[0], &b1);
    CHECK_EQ(batch[1], &b2);
    CHECK_EQ(bytes, kPage + 6000);

    bytes = cache.extract_lru_count_batch(1, batch, 4, out_count);
    CHECK_EQ(out_count, 1);
    CHECK_EQ(batch[0], &b3);
    CHECK_EQ(bytes, 2 * kPage);

    std::vector<FakeBuf*> extracted;
    extracted.push_back(&b1); // existing element must be preserved
    bytes = cache.extract_lru_buffers(1, extracted, false);
    CHECK_EQ(bytes, 65 * kPage);
    CHECK_EQ(extracted.size(), 2);
    CHECK_EQ(extracted[1], &b4);

    bytes = cache.extract_all(extracted);
    CHECK_EQ(bytes, kPage);
    CHECK_EQ(extracted.size(), 3);
    CHECK_EQ(extracted[2], &b5);
    CHECK(cache.empty());
    CHECK_EQ(cache.cache_size(), 0);
    CHECK_EQ(cache.reuse_from_cache(kPage), nullptr);
    CHECK_EQ(cache.reuse_from_cache(65 * kPage), nullptr);

    // extract_lru_count + release_cached_buffers
    cache.recycle_to_cache(&b1, 20);
    cache.recycle_to_cache(&b2, 21);
    cache.recycle_to_cache(&b3, 22);
    extracted.clear();
    CHECK_EQ(cache.extract_lru_count(1, extracted), kPage);
    CHECK_EQ(extracted.size(), 1);
    CHECK_EQ(extracted[0], &b1);
    CHECK_EQ(cache.release_cached_buffers(6000, false), 1);
    CHECK_EQ(freed_ids, std::vector<int>{11});
    CHECK_EQ(cache.cache_size(), 2 * kPage);
    CHECK_EQ(cache.reuse_from_cache(2 * kPage), &b3);
    CHECK(cache.empty());
  }

  // Repeated recycle/reuse cycles and holder free-list cap + clear.
  {
    constexpr size_t kNumBufs = 5000; // > kMaxFreeHolders (4096)
    std::vector<FakeBuf> bufs;
    bufs.reserve(kNumBufs);
    for (size_t i = 0; i < kNumBufs; ++i) {
      const size_t sz =
          (i % 3 == 0) ? ((i % 64) + 1) * kPage : (65 + (i % 5)) * kPage;
      bufs.push_back(FakeBuf{sz, static_cast<int>(i)});
    }
    std::vector<int> freed_ids;
    BufferCache<FakeBuf> cache(
        kPage,
        [](FakeBuf* b) { return b->size; },
        [&](FakeBuf* b) { freed_ids.push_back(b->id); });
    for (size_t round = 0; round < 2; ++round) {
      for (size_t i = 0; i < kNumBufs; ++i) {
        cache.recycle_to_cache(&bufs[i], round * kNumBufs + i);
      }
      size_t reused = 0;
      for (size_t i = 0; i < kNumBufs; ++i) {
        if (cache.reuse_from_cache(bufs[i].size) != nullptr) {
          ++reused;
        }
      }
      CHECK_EQ(reused, kNumBufs);
      CHECK(cache.empty());
      CHECK_EQ(cache.cache_size(), 0);
    }

    // Recycle all again and verify clear() frees every single buffer.
    for (size_t i = 0; i < kNumBufs; ++i) {
      cache.recycle_to_cache(&bufs[i], i);
    }
    int n_cleared = cache.clear();
    CHECK_EQ(n_cleared, static_cast<int>(kNumBufs));
    CHECK_EQ(freed_ids.size(), kNumBufs);
    CHECK(cache.empty());
    CHECK_EQ(cache.cache_size(), 0);
  }

  // Verify BufferCache<void> with page_size == 0 works cleanly without
  // dividing by zero.
  {
    size_t sz_a = size_t{1} << 20;
    size_t sz_b = (size_t{1} << 20) + 128;
    int void_freed = 0;
    BufferCache<void> void_cache(
        0,
        [](void* p) { return *static_cast<size_t*>(p); },
        [&](void*) { ++void_freed; },
        256);
    void_cache.recycle_to_cache(&sz_a, 1);
    void_cache.recycle_to_cache(&sz_b, 2);
    // For size < 1 MiB with page_size == 0, upper_bound == size -> miss.
    CHECK_EQ(void_cache.reuse_from_cache(128), nullptr);
    // For size >= 1 MiB, max_reuse_slack (256) applies -> exact hit on sz_a.
    CHECK_EQ(
        void_cache.reuse_from_cache(size_t{1} << 20),
        static_cast<void*>(&sz_a));
    CHECK_EQ(void_cache.clear(), 1);
    CHECK_EQ(void_freed, 1);
    CHECK(void_cache.empty());
  }

  // Throwing free_ callback during clear() must leave untouched entries
  // owned and releasable on retry.
  {
    FakeBuf a{4096, 1}, b{8192, 2};
    bool should_throw = true;
    std::vector<int> released;
    BufferCache<FakeBuf> cache(
        4096,
        [](FakeBuf* p) { return p->size; },
        [&](FakeBuf* p) {
          if (should_throw) {
            should_throw = false;
            throw std::runtime_error("injected release failure");
          }
          released.push_back(p->id);
        });
    cache.recycle_to_cache(&a, 1);
    cache.recycle_to_cache(&b, 2);
    CHECK_THROWS_AS(cache.clear(), std::runtime_error);
    CHECK_EQ(cache.cache_size(), 8192);
    CHECK_EQ(cache.clear(), 1);
    CHECK_EQ(released, std::vector<int>{2});
    CHECK(cache.empty());
    CHECK_EQ(cache.cache_size(), 0);
  }
}
