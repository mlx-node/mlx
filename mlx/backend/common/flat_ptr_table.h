// Copyright © 2026 Apple Inc.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace mlx::core {

namespace detail {

inline size_t hash_ptr_key(uintptr_t k) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  return static_cast<size_t>(k);
}

} // namespace detail

// Compact open-addressed pointer set backed by a single contiguous vector
// whose storage is reused across clear() calls. Uses ~0 and ~0 - 1 as
// sentinels so nullptr (0) is a valid key.
class FlatPtrSet {
 public:
  static constexpr uintptr_t kEmpty = ~uintptr_t{0};
  static constexpr uintptr_t kTombstone = ~uintptr_t{0} - 1;
  static constexpr size_t kMaxRetainedCapacity = 16384;

  bool empty() const {
    return size_ == 0;
  }

  size_t size() const {
    return size_;
  }

  bool contains(const void* ptr) const {
    if (size_ == 0) {
      return false;
    }
    const uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
    const size_t mask = table_.size() - 1;
    size_t idx = detail::hash_ptr_key(key) & mask;
    while (true) {
      uintptr_t cur = table_[idx];
      if (cur == key) {
        return true;
      }
      if (cur == kEmpty) {
        return false;
      }
      idx = (idx + 1) & mask;
    }
  }

  // Returns true if inserted, false if already present.
  bool insert(const void* ptr) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
    if ((used_ + 1) * 10 >= table_.size() * 7) {
      rehash(table_.empty() ? 32 : table_.size() * 2);
    }
    const size_t mask = table_.size() - 1;
    size_t idx = detail::hash_ptr_key(key) & mask;
    size_t first_tomb = table_.size();
    while (true) {
      uintptr_t cur = table_[idx];
      if (cur == key) {
        return false;
      }
      if (cur == kEmpty) {
        if (first_tomb != table_.size()) {
          table_[first_tomb] = key;
        } else {
          table_[idx] = key;
          ++used_;
        }
        ++size_;
        return true;
      }
      if (cur == kTombstone && first_tomb == table_.size()) {
        first_tomb = idx;
      }
      idx = (idx + 1) & mask;
    }
  }

  bool erase(const void* ptr) {
    if (size_ == 0) {
      return false;
    }
    const uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
    const size_t mask = table_.size() - 1;
    size_t idx = detail::hash_ptr_key(key) & mask;
    while (true) {
      uintptr_t cur = table_[idx];
      if (cur == key) {
        table_[idx] = kTombstone;
        --size_;
        return true;
      }
      if (cur == kEmpty) {
        return false;
      }
      idx = (idx + 1) & mask;
    }
  }

  void clear() noexcept {
    if (table_.size() > kMaxRetainedCapacity) {
      std::vector<uintptr_t>{}.swap(table_);
    } else if (used_ > 0) {
      std::fill(table_.begin(), table_.end(), kEmpty);
    }
    size_ = 0;
    used_ = 0;
  }

  template <typename Fn>
  void for_each(Fn&& fn) const {
    if (size_ == 0) {
      return;
    }
    for (uintptr_t cur : table_) {
      if (cur != kEmpty && cur != kTombstone) {
        fn(reinterpret_cast<const void*>(cur));
      }
    }
  }

 private:
  void rehash(size_t new_cap) {
    if (new_cap > 32 && size_ * 4 < new_cap && new_cap == table_.size() * 2) {
      new_cap = table_.size();
    }
    std::vector<uintptr_t> next(new_cap, kEmpty);
    const size_t mask = new_cap - 1;
    size_t count = 0;
    for (uintptr_t cur : table_) {
      if (cur != kEmpty && cur != kTombstone) {
        size_t idx = detail::hash_ptr_key(cur) & mask;
        while (next[idx] != kEmpty) {
          idx = (idx + 1) & mask;
        }
        next[idx] = cur;
        ++count;
      }
    }
    table_.swap(next);
    size_ = count;
    used_ = count;
  }

  std::vector<uintptr_t> table_;
  size_t size_{0};
  size_t used_{0};
};

// Compact open-addressed map from pointer/uintptr_t keys to value type V
// backed by a single contiguous vector reused across clear() calls.
template <typename K, typename V>
class FlatPtrMap {
 public:
  static constexpr uintptr_t kEmpty = ~uintptr_t{0};
  static constexpr uintptr_t kTombstone = ~uintptr_t{0} - 1;
  static constexpr size_t kMaxRetainedCapacity = 16384;

  struct Slot {
    uintptr_t key{kEmpty};
    V value{};
  };

  bool empty() const {
    return size_ == 0;
  }

  size_t size() const {
    return size_;
  }

  V* find(K ptr) {
    if (size_ == 0) {
      return nullptr;
    }
    const uintptr_t key = to_key(ptr);
    const size_t mask = table_.size() - 1;
    size_t idx = detail::hash_ptr_key(key) & mask;
    while (true) {
      uintptr_t cur = table_[idx].key;
      if (cur == key) {
        return &table_[idx].value;
      }
      if (cur == kEmpty) {
        return nullptr;
      }
      idx = (idx + 1) & mask;
    }
  }

  const V* find(K ptr) const {
    return const_cast<FlatPtrMap*>(this)->find(ptr);
  }

  bool contains(K ptr) const {
    return find(ptr) != nullptr;
  }

  std::pair<V*, bool> emplace(K ptr, const V& val) {
    const uintptr_t key = to_key(ptr);
    if ((used_ + 1) * 10 >= table_.size() * 7) {
      rehash(table_.empty() ? 32 : table_.size() * 2);
    }
    const size_t mask = table_.size() - 1;
    size_t idx = detail::hash_ptr_key(key) & mask;
    size_t first_tomb = table_.size();
    while (true) {
      uintptr_t cur = table_[idx].key;
      if (cur == key) {
        return {&table_[idx].value, false};
      }
      if (cur == kEmpty) {
        size_t target = (first_tomb != table_.size()) ? first_tomb : idx;
        if (first_tomb == table_.size()) {
          ++used_;
        }
        table_[target].key = key;
        table_[target].value = val;
        ++size_;
        return {&table_[target].value, true};
      }
      if (cur == kTombstone && first_tomb == table_.size()) {
        first_tomb = idx;
      }
      idx = (idx + 1) & mask;
    }
  }

  V& operator[](K ptr) {
    return *emplace(ptr, V{}).first;
  }

  bool erase(K ptr) {
    if (size_ == 0) {
      return false;
    }
    const uintptr_t key = to_key(ptr);
    const size_t mask = table_.size() - 1;
    size_t idx = detail::hash_ptr_key(key) & mask;
    while (true) {
      uintptr_t cur = table_[idx].key;
      if (cur == key) {
        table_[idx].key = kTombstone;
        if constexpr (!std::is_trivially_destructible_v<V>) {
          table_[idx].value = V{};
        }
        --size_;
        return true;
      }
      if (cur == kEmpty) {
        return false;
      }
      idx = (idx + 1) & mask;
    }
  }

  // Ensures at least `extra` subsequent insertions will succeed without
  // rehashing or allocating.
  void reserve_for_inserts(size_t extra) {
    if (extra == 0) {
      return;
    }
    if ((used_ + extra) * 10 < table_.size() * 7) {
      return;
    }
    size_t cap = table_.empty() ? 32 : table_.size();
    while ((size_ + extra) * 10 >= cap * 7) {
      cap *= 2;
    }
    rehash(cap, /* allow_same_cap */ false);
  }

  template <typename Fn>
  void for_each(Fn&& fn) const {
    if (size_ == 0) {
      return;
    }
    for (const auto& s : table_) {
      if (s.key != kEmpty && s.key != kTombstone) {
        fn(from_key(s.key), s.value);
      }
    }
  }

  void clear() {
    if (table_.size() > kMaxRetainedCapacity) {
      table_.clear();
      table_.shrink_to_fit();
    } else if (used_ > 0) {
      for (auto& slot : table_) {
        slot.key = kEmpty;
        if constexpr (!std::is_trivially_destructible_v<V>) {
          slot.value = V{};
        }
      }
    }
    size_ = 0;
    used_ = 0;
  }

  void reset() {
    table_.clear();
    table_.shrink_to_fit();
    size_ = 0;
    used_ = 0;
  }

 private:
  static uintptr_t to_key(K ptr) {
    if constexpr (std::is_pointer_v<K>) {
      return reinterpret_cast<uintptr_t>(ptr);
    } else {
      return static_cast<uintptr_t>(ptr);
    }
  }

  static K from_key(uintptr_t key) {
    if constexpr (std::is_pointer_v<K>) {
      return reinterpret_cast<K>(key);
    } else {
      return static_cast<K>(key);
    }
  }

  void rehash(size_t new_cap, bool allow_same_cap = true) {
    if (allow_same_cap && new_cap > 32 && size_ * 4 < new_cap &&
        new_cap == table_.size() * 2) {
      new_cap = table_.size();
    }
    std::vector<Slot> next(new_cap);
    const size_t mask = new_cap - 1;
    size_t count = 0;
    for (const auto& s : table_) {
      if (s.key != kEmpty && s.key != kTombstone) {
        size_t idx = detail::hash_ptr_key(s.key) & mask;
        while (next[idx].key != kEmpty) {
          idx = (idx + 1) & mask;
        }
        next[idx] = s;
        ++count;
      }
    }
    table_.swap(next);
    size_ = count;
    used_ = count;
  }

  std::vector<Slot> table_;
  size_t size_{0};
  size_t used_{0};
};

} // namespace mlx::core
