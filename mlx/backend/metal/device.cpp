// Copyright © 2023-2024 Apple Inc.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <sstream>

#include <fmt/format.h>

#include <TargetConditionals.h>
#if TARGET_OS_OSX
#include <IOKit/IOKitLib.h>
#endif

#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

#include "mlx/backend/common/utils.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/event.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/config.h"
#include "mlx/utils.h"

namespace std {

// Required for putting the pointer in set.
template <typename T>
struct less<NS::SharedPtr<T>> {
  bool operator()(const NS::SharedPtr<T>& lhs, const NS::SharedPtr<T>& rhs)
      const {
    return std::less<T*>{}(lhs.get(), rhs.get());
  }
};

template <typename T>
struct hash<NS::SharedPtr<T>> {
  size_t operator()(const NS::SharedPtr<T>& p) const {
    return std::hash<T*>{}(p.get());
  }
};

} // namespace std

namespace mlx::core::metal {

namespace {

constexpr const char* default_mtllib_path = METAL_PATH;

double command_trace_seconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// MLX_METAL_COMMAND_TRACE: 1 = [metal-command] per command buffer,
// 2 = also [metal-op] per primitive, 3 = also its dtypes.
int command_trace_level() {
  static const int level = [] {
    const char* value = std::getenv("MLX_METAL_COMMAND_TRACE");
    const int level = value ? std::atoi(value) : 0;
    return level > 0 ? level : 0;
  }();
  return level;
}

struct CommandTraceRecord {
  uint64_t id;
  int stream;
  int dispatches;
  size_t primitives;
  size_t resources;
  size_t resource_bytes;
  size_t size_units;
  size_t barriers;
  size_t encoders;
  size_t waits;
  size_t signals;
  double encode_start;
  double submit;
  const char* reason;
};

void write_command_trace(
    const CommandTraceRecord& record,
    MTL::CommandBuffer* cb) {
  // CPU and GPU timestamps are separate domains. The analyzer compares
  // GPU intervals with one another, never subtracts a CPU timestamp.
  fprintf(
      stderr,
      "[metal-command] {\"id\":%llu,\"commandBuffer\":\"%p\",\"stream\":%d,\"reason\":\"%s\","
      "\"dispatches\":%d,\"primitives\":%zu,\"resources\":%zu,"
      "\"resourceBytes\":%zu,\"sizeUnits\":%zu,\"barriers\":%zu,"
      "\"encoders\":%zu,\"waits\":%zu,\"signals\":%zu,"
      "\"encodeStartCpu\":%.9f,\"submitCpu\":%.9f,\"gpuStart\":%.9f,"
      "\"gpuEnd\":%.9f,\"status\":%lu}\n",
      static_cast<unsigned long long>(record.id),
      static_cast<void*>(cb),
      record.stream,
      record.reason,
      record.dispatches,
      record.primitives,
      record.resources,
      record.resource_bytes,
      record.size_units,
      record.barriers,
      record.encoders,
      record.waits,
      record.signals,
      record.encode_start,
      record.submit,
      cb->GPUStartTime(),
      cb->GPUEndTime(),
      static_cast<unsigned long>(cb->status()));
}

const std::string& metal_gpu_arch() {
  static std::string gpu_arch_ = []() {
    if (const char* str = std::getenv("MLX_METAL_GPU_ARCH")) {
      return str;
    } else {
      return "";
    }
  }();
  return gpu_arch_;
}

void set_compile_options(
    MTL::CompileOptions* mtl_options,
    const fast::CompileOptions& compile_options) {
  if (__builtin_available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)) {
    switch (compile_options.math_mode) {
      case fast::MathMode::Safe:
        mtl_options->setMathMode(MTL::MathModeSafe);
        break;
      case fast::MathMode::Relaxed:
        mtl_options->setMathMode(MTL::MathModeRelaxed);
        break;
      case fast::MathMode::Fast:
        mtl_options->setMathMode(MTL::MathModeFast);
        break;
      default:
        throw std::invalid_argument("[metal::Device] Invalid math mode.");
    }
  } else {
    if (compile_options.math_mode == fast::MathMode::Relaxed) {
      throw std::runtime_error(
          "[metal::Device] Metal math mode `relaxed` requires macOS 15, "
          "iOS 18, tvOS 18, or visionOS 2.");
    }
    mtl_options->setFastMathEnabled(
        compile_options.math_mode == fast::MathMode::Fast);
  }
}

auto get_metal_version() {
  auto get_metal_version_ = []() {
    if (__builtin_available(macOS 27, iOS 27, tvOS 27, visionOS 27, *)) {
      // TODO: Use MTL::LanguageVersion4_1 after metal-cpp_27 is released.
      return static_cast<MTL::LanguageVersion>((4 << 16) + 1);
    } else if (__builtin_available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)) {
      return MTL::LanguageVersion4_0;
    } else if (__builtin_available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)) {
      return MTL::LanguageVersion3_2;
    } else {
      return MTL::LanguageVersion3_1;
    }
  };
  static auto metal_version_ = get_metal_version_();
  return metal_version_;
}

NS::SharedPtr<MTL::Device> load_device() {
  auto pool = new_scoped_memory_pool();
  auto devices = NS::TransferPtr(MTL::CopyAllDevices());
  // In headless, sandboxed, or virtualized macOS sessions CopyAllDevices()
  // returns an empty NSArray. Indexing object(0) on an empty array raises
  // an unrecoverable NSRangeException, so guard the access and fall back to
  // CreateSystemDefaultDevice (which can also return null).
  MTL::Device* first = nullptr;
  if (devices && devices->count() > 0) {
    first = static_cast<MTL::Device*>(devices->object(0));
  }
  auto device = first ? NS::RetainPtr(first)
                      : NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  if (!device) {
    throw std::runtime_error(
        "[metal::load_device] No Metal device available. This typically "
        "occurs in headless, sandboxed, or virtualized macOS sessions "
        "where the GPU is not accessible.");
  }
  return device;
}

std::pair<MTL::Library*, NS::Error*> load_library_from_path(
    MTL::Device* device,
    const char* path) {
  auto library = NS::String::string(path, NS::UTF8StringEncoding);
  NS::Error* error;
  auto lib = device->newLibrary(library, &error);

  return std::make_pair(lib, error);
}

#ifdef SWIFTPM_BUNDLE
MTL::Library* try_load_bundle(
    MTL::Device* device,
    NS::URL* url,
    const std::string& lib_name) {
  std::string bundle_path = std::string(url->fileSystemRepresentation()) + "/" +
      SWIFTPM_BUNDLE + ".bundle";
  auto bundle = NS::Bundle::alloc()->init(
      NS::String::string(bundle_path.c_str(), NS::UTF8StringEncoding));
  if (bundle != nullptr) {
    std::string resource_path =
        std::string(bundle->resourceURL()->fileSystemRepresentation()) + "/" +
        lib_name + ".metallib";
    auto [lib, error] = load_library_from_path(device, resource_path.c_str());
    if (lib) {
      return lib;
    }
  }
  return nullptr;
}

MTL::Library* try_load_framework(
    MTL::Device* device,
    NS::URL* url,
    const std::string& lib_name) {
  std::string resource_path = std::string(url->fileSystemRepresentation()) +
      "/" + lib_name + ".metallib";
  auto [lib, error] = load_library_from_path(device, resource_path.c_str());
  if (lib) {
    return lib;
  }
  return nullptr;
}
#endif

// Firstly, search for the metallib in the same path as this binary
std::pair<MTL::Library*, NS::Error*> load_colocated_library(
    MTL::Device* device,
    const std::string& relative_path) {
  auto path = current_binary_dir() / relative_path;
  if (!path.has_extension()) {
    path.replace_extension(".metallib");
  }

  return load_library_from_path(device, path.c_str());
}

std::pair<MTL::Library*, NS::Error*> load_swiftpm_library(
    MTL::Device* device,
    const std::string& lib_name) {
#ifdef SWIFTPM_BUNDLE
  MTL::Library* library =
      try_load_bundle(device, NS::Bundle::mainBundle()->bundleURL(), lib_name);
  if (library != nullptr) {
    return {library, nullptr};
  }
  auto bundles = NS::Bundle::allBundles();
  for (int i = 0, c = (int)bundles->count(); i < c; i++) {
    auto bundle = reinterpret_cast<NS::Bundle*>(bundles->object(i));
    library = try_load_bundle(device, bundle->resourceURL(), lib_name);
    if (library != nullptr) {
      return {library, nullptr};
    }
  }
  // if SWIFTPM_BUNDLE is a framework identifier, try loading from that
  auto frameworks = NS::Bundle::allFrameworks();
  for (int i = 0, c = (int)frameworks->count(); i < c; i++) {
    const auto bundle = reinterpret_cast<NS::Bundle*>(frameworks->object(i));
    const auto identifier = bundle->bundleIdentifier();
    if (identifier != nullptr &&
        !strcmp(identifier->utf8String(), SWIFTPM_BUNDLE)) {
      library = try_load_framework(device, bundle->resourceURL(), lib_name);
      if (library != nullptr) {
        return {library, nullptr};
      }
    }
  }
#endif
  return {nullptr, nullptr};
}

MTL::Library* load_default_library(MTL::Device* device) {
  // Check override path before automatic lookup
  if (!get_metallib_path().empty()) {
    auto [lib, error] =
        load_library_from_path(device, get_metallib_path().c_str());
    if (!lib) {
      throw std::runtime_error(
          fmt::format(
              "Can not load metallib from specified location \"{}\": {}.",
              get_metallib_path(),
              error->localizedDescription()->utf8String()));
    }
    return lib;
  }

  NS::Error* error[6];
  MTL::Library* lib;
  // First try the colocated mlx.metallib
  std::tie(lib, error[0]) = load_colocated_library(device, "mlx");
  if (lib) {
    return lib;
  }

  std::tie(lib, error[1]) = load_colocated_library(device, "Resources/mlx");
  if (lib) {
    return lib;
  }

#ifdef SWIFTPM_BUNDLE
  // `swift test` with the default Swift Build build system nests resource
  // bundles inside the .xctest and runs tests via the toolchain's
  // swiftpm-testing-helper, so the running binary is the toolchain helper:
  // neither Bundle.main nor Bundle.allBundles names the test bundle, and the
  // SwiftPM bundle search below cannot reach it. In that layout the metallib
  // sits at a fixed offset from the binary.
  std::tie(lib, error[5]) = load_colocated_library(
      device,
      std::string("../Resources/") + SWIFTPM_BUNDLE +
          ".bundle/Contents/Resources/default");
  if (lib) {
    return lib;
  }
#endif

  // Then try default.metallib in a SwiftPM bundle if we have one
  std::tie(lib, error[2]) = load_swiftpm_library(device, "default");
  if (lib) {
    return lib;
  }

  // Try lo load resources from Framework resources if SwiftPM wrapped as a
  // dynamic framework.
  std::tie(lib, error[3]) = load_colocated_library(device, "Resources/default");
  if (lib) {
    return lib;
  }

  // Finally try default_mtllib_path
  std::tie(lib, error[4]) = load_library_from_path(device, default_mtllib_path);
  if (!lib) {
    std::ostringstream msg;
    msg << "Failed to load the default metallib. ";
    for (int i = 0; i < 6; i++) {
      if (error[i] != nullptr) {
        msg << error[i]->localizedDescription()->utf8String() << " ";
      }
    }
    throw std::runtime_error(msg.str());
  }
  return lib;
}

MTL::Library* load_library(
    MTL::Device* device,
    const std::string& lib_name,
    const std::string& lib_path) {
  // We have been given a path that ends in metallib so try to load it
  if (lib_path.size() > 9 &&
      std::equal(lib_path.end() - 9, lib_path.end(), ".metallib")) {
    auto [lib, error] = load_library_from_path(device, lib_path.c_str());
    if (!lib) {
      std::ostringstream msg;
      msg << "Failed to load the metallib from <" << lib_path << "> with error "
          << error->localizedDescription()->utf8String();
      throw std::runtime_error(msg.str());
    }
    return lib;
  }

  // We have been given a path so try to load from lib_path / lib_name.metallib
  if (lib_path.size() > 0) {
    std::string full_path = lib_path + "/" + lib_name + ".metallib";
    auto [lib, error] = load_library_from_path(device, full_path.c_str());
    if (!lib) {
      std::ostringstream msg;
      msg << "Failed to load the metallib from <" << full_path
          << "> with error " << error->localizedDescription()->utf8String();
      throw std::runtime_error(msg.str());
    }
    return lib;
  }

  // Try to load the colocated library
  {
    auto [lib, error] = load_colocated_library(device, lib_name);
    if (lib) {
      return lib;
    }
  }

  // Try to load the library from swiftpm
  {
    auto [lib, error] = load_swiftpm_library(device, lib_name);
    if (lib) {
      return lib;
    }
  }

  std::ostringstream msg;
  msg << "Failed to load the metallib " << lib_name << ".metallib. "
      << "We attempted to load it from <" << current_binary_dir() << "/"
      << lib_name << ".metallib>";
#ifdef SWIFTPM_BUNDLE
  msg << " and from the Swift PM bundle.";
#endif
  throw std::runtime_error(msg.str());
}

bool in_epoch(
    const FlatPtrMap<MTL::Resource*, uint64_t>& stamped,
    MTL::Resource* resource,
    uint64_t epoch) {
  const uint64_t* stamp = stamped.find(resource);
  return stamp != nullptr && *stamp == epoch;
}

// Stamps are never erased on the dispatch path. Once per command buffer an
// outgrown map is dropped so an encoder does not keep every buffer it saw.
constexpr size_t max_stamped_resources = 8192;

void forget_stale(FlatPtrMap<MTL::Resource*, uint64_t>& stamped) {
  if (stamped.size() > max_stamped_resources) {
    stamped.reset();
  }
}

struct EndEncodingPayload {
  NS::SharedPtr<MTL::Fence> fence;
  std::vector<array> temporaries;
  std::vector<const void*> all_outputs;
  std::vector<NS::SharedPtr<MTL::Fence>> waiting_on;
};

struct CommitPayload {
  Error* error{nullptr};
  std::shared_ptr<std::vector<std::shared_ptr<array::Data>>> retained;
  std::vector<NS::SharedPtr<MTL::Buffer>> retained_buffers;
  std::vector<Event> wait_events;
  std::vector<std::tuple<Event, uint64_t>> signal_events;
  std::shared_ptr<CommandTraceRecord> command_trace;
  std::function<void()> completion;
  bool committed{false};
};

} // namespace

CommandEncoder::CommandEncoder(
    Device& d,
    int index,
    ResidencySets& residency_sets)
    : device_(d), residency_sets_(residency_sets) {
  trace_level_ = command_trace_level();
  trace_stream_index_ = index;
  auto pool = new_scoped_memory_pool();
  queue_ = NS::TransferPtr(device_.mtl_device()->newCommandQueue());
  if (!queue_) {
    throw std::runtime_error(
        "[metal::CommandEncoder] Failed to make new command queue.");
  }
  // Sets created later are attached in commit().
  residency_sets_.attach_new_sets(queue_.get(), sets_attached_);
  debug_set_stream_queue_label(queue_.get(), index);
  buffer_ = NS::RetainPtr(queue_->commandBufferWithUnretainedReferences());
  if (!buffer_) {
    throw std::runtime_error(
        "[metal::CommandEncoder] Unable to make a command buffer.");
  }
}

CommandEncoder::~CommandEncoder() {
  exiting_ = true;
  try {
    synchronize();
  } catch (...) {
    // No next buffer is needed here, so still run the encoded work.
    if (!encoder_ && buffer_) {
      buffer_->commit();
      buffer_->waitUntilCompleted();
    }
  }
  auto pool = new_scoped_memory_pool();
  buffer_.reset();
  queue_.reset();
}

void CommandEncoder::set_buffer(
    const MTL::Buffer* buf,
    int idx,
    int64_t offset /* = 0 */) {
  if (trace_level_) {
    trace_resource(buf);
  }
  // Record as both input and output to ensure synchronization between command
  // buffers
  restore_input_budget(buf);
  all_inputs_.insert((void*)buf);
  all_outputs_.insert((void*)buf);
  get_command_encoder()->setBuffer(buf, offset, idx);
}

void CommandEncoder::restore_input_budget(const void* buffer) {
  if (!input_budget_discounts_.empty()) {
    if (size_t* discount = input_budget_discounts_.find(buffer)) {
      buffer_sizes_ += *discount;
      input_budget_discounts_.erase(buffer);
    }
  }
}

void CommandEncoder::set_input_array(
    const array& a,
    int idx,
    int64_t offset /* = 0 */) {
  if (trace_level_) {
    trace_resource(static_cast<const MTL::Buffer*>(a.buffer().ptr()));
  }
  // A shared allocation may be rebound through another view or operation.
  // Restore the first binding's complete charge rather than assuming that
  // both bindings touch the same selected rows. This also covers a later
  // ordinary input/output binding after a budgeted sparse input.
  restore_input_budget(a.buffer().ptr());
  if (all_inputs_.insert(a.buffer().ptr())) {
    buffer_sizes_ += a.data_size();
  }
#ifndef NDEBUG
  if (a.data_shared_ptr()->is_owned()) {
    registered_data_ptrs_.push_back(a.buffer().raw_ptr());
  }
#endif

  auto r_buf = static_cast<MTL::Resource*>(const_cast<void*>(a.buffer().ptr()));
  next_inputs_.push_back(r_buf);
  needs_barrier_ =
      needs_barrier_ | in_epoch(prev_outputs_, r_buf, barrier_epoch_);
  auto a_buf = static_cast<const MTL::Buffer*>(a.buffer().ptr());
  get_command_encoder()->setBuffer(a_buf, a.offset() + offset, idx);
}

void CommandEncoder::set_input_array_with_budget(
    const array& a,
    int idx,
    size_t touched_units,
    int64_t offset) {
  const bool already_bound = all_inputs_.contains(a.buffer().ptr()) ||
      all_outputs_.contains(a.buffer().ptr());
  // The normal API performs ALL actual binding, tracing and hazard work.
  set_input_array(a, idx, offset);
  if (!already_bound && touched_units < a.data_size()) {
    const size_t discount = a.data_size() - touched_units;
    input_budget_discounts_.emplace(a.buffer().ptr(), discount);
    buffer_sizes_ -= discount;
  }
}

void CommandEncoder::set_output_array(
    array& a,
    int idx,
    int64_t offset /* = 0 */) {
  // Add barriers before adding the output to the output set
  set_input_array(a, idx, offset);
  register_output_array(a);
}

void CommandEncoder::register_output_array(const array& a) {
  restore_input_budget(a.buffer().ptr());
  all_outputs_.insert(a.buffer().ptr());
#ifndef NDEBUG
  if (a.data_shared_ptr()->is_owned()) {
    registered_data_ptrs_.push_back(a.buffer().raw_ptr());
  }
#endif

  auto buf = static_cast<MTL::Resource*>(const_cast<void*>(a.buffer().ptr()));
  if (concurrent_) {
    concurrent_outputs_.push_back(buf);
  } else {
    next_outputs_.push_back(buf);
    needs_barrier_ =
        needs_barrier_ | in_epoch(prev_inputs_, buf, barrier_epoch_);
  }
}

void CommandEncoder::add_temporary(array arr) {
  temporaries_.push_back(std::move(arr));
}

void CommandEncoder::retain_inputs(const array& arr) {
  const void* out_data = arr.data_shared_ptr().get();
  auto retain = [&](const std::shared_ptr<array::Data>& p) {
    if (p && p.get() != out_data && pending_retained_seen_.insert(p.get())) {
      try {
        if (!pending_retained_) {
          auto vec =
              std::make_shared<std::vector<std::shared_ptr<array::Data>>>();
          vec->reserve(64);
          pending_retained_ = std::move(vec);
        }
        pending_retained_->push_back(p);
      } catch (...) {
        pending_retained_seen_.erase(p.get());
        throw;
      }
    }
  };
  for (const auto& in : arr.inputs()) {
    retain(in.data_shared_ptr());
  }
  for (const auto& s : arr.siblings()) {
    retain(s.data_shared_ptr());
  }
}

void CommandEncoder::retain_buffer(MTL::Buffer* buf) {
  if (buf) {
    pending_retained_buffers_.push_back(NS::RetainPtr(buf));
  }
}

void CommandEncoder::add_temporaries(std::vector<array> arrays) {
  temporaries_.insert(
      temporaries_.end(),
      std::make_move_iterator(arrays.begin()),
      std::make_move_iterator(arrays.end()));
}

void CommandEncoder::maybeInsertBarrier() {
  if (needs_barrier_) {
    if (trace_level_) {
      ++trace_barriers_;
    }
    get_command_encoder()->memoryBarrier(MTL::BarrierScopeBuffers);
    needs_barrier_ = false;
    ++barrier_epoch_;
  }
  for (auto r : next_inputs_) {
    prev_inputs_[r] = barrier_epoch_;
  }
  for (auto r : next_outputs_) {
    prev_outputs_[r] = barrier_epoch_;
  }
  next_inputs_.clear();
  next_outputs_.clear();
}

void CommandEncoder::dispatch_threadgroups(
    MTL::Size grid_dims,
    MTL::Size group_dims) {
  maybeInsertBarrier();
  buffer_ops_++;
  get_command_encoder()->dispatchThreadgroups(grid_dims, group_dims);
}

void CommandEncoder::dispatch_threads(
    MTL::Size grid_dims,
    MTL::Size group_dims) {
  maybeInsertBarrier();
  buffer_ops_++;
  get_command_encoder()->dispatchThreads(grid_dims, group_dims);
}

void CommandEncoder::barrier() {
  if (trace_level_) {
    ++trace_barriers_;
  }
  get_command_encoder()->memoryBarrier(MTL::BarrierScopeBuffers);
}

void CommandEncoder::trace_resource(const MTL::Buffer* buffer) {
  if (buffer && trace_resources_.insert(buffer).second) {
    trace_resource_bytes_ += buffer->length();
  }
}

void CommandEncoder::end_encoding(bool wait_in_flight) {
  // Each command encoder has a unique fence. We also store a map of
  // all previous outputs of command encoders to their corresponding fence.
  // - The command encoder records its inputs and outputs.
  // - Wait on a fence if any inputs in the encoder are outputs of a previous
  //   encoder.
  // - Update the map of outputs to include this command encoder's outputs.
  // - Always signal this command encoders fence.
  // - Add a completion handler for this command encoder that removes outputs
  //   from the map to limit the growth of the map and avoid unnecessary waits
  // - Temporaries are a special case as they do not cross command encoder
  //   boundaries. These can be removed early from the encoders inputs and
  //   outputs since they don't need synchronization.
  if (!encoder_) {
    return;
  }

  // Remove temporaries from inputs and outputs.
  for (auto& t : temporaries_) {
    all_outputs_.erase(t.buffer().ptr());
    all_inputs_.erase(t.buffer().ptr());
  }

  // Phase 1 (fallible preparation): build the shared completion payload and
  // register the completion handler BEFORE taking outputs_mtx_, so there is
  // no unlock gap between reserve_for_inserts() and publishing
  // prev_ce_outputs_. Because buffer_ is not yet committed, the handler cannot
  // fire before commit(); if preparation throws before publication, the
  // handler finds no matching fence in prev_ce_outputs_ and is a no-op.
  auto payload = std::make_shared<EndEncodingPayload>();
  payload->all_outputs.reserve(all_outputs_.size());
  all_outputs_.for_each(
      [&](const void* out) { payload->all_outputs.push_back(out); });
  payload->fence = fence_;

  buffer_->addCompletedHandler([this, payload](MTL::CommandBuffer*) {
    std::lock_guard lk(outputs_mtx_);
    for (const void* o : payload->all_outputs) {
      if (auto* f = prev_ce_outputs_.find(o)) {
        if (*f == payload->fence) {
          prev_ce_outputs_.erase(o);
        }
      }
    }
    if (prev_ce_outputs_.empty()) {
      prev_ce_outputs_.clear();
    }
  });

  // Deduplicate wait fences in O(1): scan inline for small counts (zero heap
  // allocation on the common path) and spill to a hash set on wide fan-in.
  constexpr size_t kLinearDedupLimit = 8;
  FlatPtrSet waiting_on_seen;
  auto add_wait = [&](const NS::SharedPtr<MTL::Fence>& f) {
    const void* ptr = f.get();
    if (!waiting_on_seen.empty()) {
      if (waiting_on_seen.insert(ptr)) {
        payload->waiting_on.push_back(f);
      }
      return;
    }
    for (const auto& existing : payload->waiting_on) {
      if (existing.get() == ptr) {
        return;
      }
    }
    payload->waiting_on.push_back(f);
    if (payload->waiting_on.size() > kLinearDedupLimit) {
      for (const auto& existing : payload->waiting_on) {
        waiting_on_seen.insert(existing.get());
      }
    }
  };

  {
    std::lock_guard lk(outputs_mtx_);
    if (!prev_ce_outputs_.empty()) {
      // A failed earlier attempt may have mapped outputs to fence_ already.
      all_inputs_.for_each([&](const void* in) {
        if (auto* f = prev_ce_outputs_.find(in); f && *f != fence_) {
          add_wait(*f);
        }
      });
      // A spin wait must start after all earlier encoders, as it might block
      // earlier operations to be finished.
      // See https://github.com/ml-explore/mlx/pull/4689
      if (wait_in_flight) {
        prev_ce_outputs_.for_each(
            [&](const void*, const NS::SharedPtr<MTL::Fence>& fence) {
              if (fence != fence_) {
                add_wait(fence);
              }
            });
      }
    }
    prev_ce_outputs_.reserve_for_inserts(payload->all_outputs.size());

    // Phase 2 (noexcept commit under the same outputs_mtx_ hold): all fallible
    // allocations and handler registration have succeeded.
    for (const void* out : payload->all_outputs) {
      prev_ce_outputs_[out] = fence_;
    }
  }

  for (const auto& f : payload->waiting_on) {
    encoder_->waitForFence(f.get());
  }
  encoder_->updateFence(fence_.get());
  payload->temporaries = std::move(temporaries_);
  fence_.reset();

  encoder_->endEncoding();
  encoder_.reset();
  needs_barrier_ = false;
  concurrent_ = false;
  ++barrier_epoch_;
  forget_stale(prev_inputs_);
  forget_stale(prev_outputs_);
  next_inputs_.clear();
  next_outputs_.clear();
  concurrent_outputs_.clear();
  all_inputs_.clear();
  all_outputs_.clear();
  input_budget_discounts_.clear();
#ifndef NDEBUG
  registered_data_ptrs_.clear();
#endif
}

void CommandEncoder::signal_event(Event event, uint64_t value) {
  end_encoding();
  // The command buffer does not retain the event, so hold it before encoding.
  auto* mtl_event = event.cast<EventImpl>().mtl_event();
  signal_events_.push_back({std::move(event), value});
  buffer_->encodeSignalEvent(mtl_event, value);
}

void CommandEncoder::wait_event(Event event, uint64_t value) {
  end_encoding();
  auto* mtl_event = event.cast<EventImpl>().mtl_event();
  wait_events_.push_back(std::move(event));
  buffer_->encodeWait(mtl_event, value);
}

bool CommandEncoder::needs_commit() const {
  auto [max_ops, max_mb] = device_.get_default_max_ops_mb_per_buffer();
  max_ops = env::max_ops_per_buffer(max_ops);
  max_mb = env::max_mb_per_buffer(max_mb);
  return (buffer_ops_ > max_ops) ||
      ((buffer_sizes_ >> 20) > static_cast<size_t>(max_mb));
}

const char* CommandEncoder::commit_reason() const {
  auto [max_ops, max_mb] = device_.get_default_max_ops_mb_per_buffer();
  max_ops = env::max_ops_per_buffer(max_ops);
  max_mb = env::max_mb_per_buffer(max_mb);
  const bool ops = buffer_ops_ > max_ops;
  const bool size = (buffer_sizes_ >> 20) > static_cast<size_t>(max_mb);
  return ops ? (size ? "ops+size" : "ops") : (size ? "size" : "none");
}

void CommandEncoder::commit(
    std::function<void()> completion,
    const char* reason) {
  // Metal locks a command buffer's residency at commit time, so attach any
  // sets created since the last commit and flush pending residency commits.
  residency_sets_.prepare_for_commit(queue_.get(), sets_attached_);
  // Make the next buffer first, so buffer_ never points at a committed one.
  auto next = NS::RetainPtr(queue_->commandBufferWithUnretainedReferences());
  if (!next) {
    throw std::runtime_error(
        "[metal::CommandEncoder] Unable to make a command buffer.");
  }
  // Phase 1 (fallible preparation): allocate the shared completion payload and
  // register the completion handler BEFORE moving any encoder-owned state
  // (pending_retained_, pending_retained_buffers_, wait_events_,
  // signal_events_, trace counters). If any allocation throws here, the
  // encoder retains full ownership of all pending buffers and events for retry
  // (or destructor drain). With only payload captured, std::function keeps the
  // handler inline.
  auto payload = std::make_shared<CommitPayload>();
  payload->error = &error_;
  std::shared_ptr<CommandTraceRecord> command_trace;
  if (trace_level_) {
    static std::atomic<uint64_t> sequence{0};
    const CommandTraceRecord record{
        sequence.fetch_add(1, std::memory_order_relaxed),
        trace_stream_index_,
        buffer_ops_,
        trace_primitives_,
        trace_resources_.size(),
        trace_resource_bytes_,
        buffer_sizes_,
        trace_barriers_,
        trace_encoders_,
        wait_events_.size(),
        signal_events_.size(),
        trace_encode_start_,
        command_trace_seconds(),
        reason};
    command_trace = std::make_shared<CommandTraceRecord>(record);
  }
  // Flush accumulated buffer retention via a shared CommitPayload so ObjC
  // Block_copy copies a single pointer rather than deep-copying containers,
  // and encoder state is only moved once handler registration has succeeded.
  buffer_->addCompletedHandler([payload](MTL::CommandBuffer* cbuf) {
    if (!payload->committed) {
      return;
    }
    auto& error_ = *payload->error;
    // Release retained input/sibling/cross-stream buffers before notifying the
    // scheduler so reclaimed memory is immediately visible.
    payload->retained.reset();
    payload->retained_buffers.clear();
    if (payload->completion) {
      payload->completion();
    }
    // If any of the waited event has error in it, poison the encoder.
    for (auto& event : payload->wait_events) {
      if (error_.store_if_valid(event.load_error())) {
        break;
      }
    }
    // Set error only when no error happended before, to preserve the
    // earliest error.
    bool has_error = error_.valid();
    if (!has_error && cbuf->status() == MTL::CommandBufferStatusError) {
      error_.set_message(
          std::make_shared<std::string>(fmt::format(
              "[METAL] Command buffer execution failed: {}.",
              cbuf->error()->localizedDescription()->utf8String())));
      has_error = true;
    }
    // Poison all the signaled events when error happened.
    if (has_error) {
      for (auto& [event, value] : payload->signal_events) {
        event.set_error(error_);
      }
    }
    // Metal won't signal the events for us on error, manually signal them
    // to avoid infinite waiting.
    if (cbuf->status() == MTL::CommandBufferStatusError) {
      for (auto& [event, value] : payload->signal_events) {
        event.cast<EventImpl>().signal(value);
      }
    }
    // Notify the scheduler and propagate errors before diagnostic I/O.
    // Logging still perturbs a traced run; throughput uses tracing off.
    if (payload->command_trace) {
      write_command_trace(*payload->command_trace, cbuf);
    }
  });

  // Phase 2 (noexcept commit): addCompletedHandler succeeded and the handler
  // cannot fire until buffer_->commit() below. Transfer ownership now.
  payload->retained = std::move(pending_retained_);
  pending_retained_seen_.clear();
  payload->retained_buffers.swap(pending_retained_buffers_);
  payload->wait_events.swap(wait_events_);
  payload->signal_events.swap(signal_events_);
  payload->command_trace = std::move(command_trace);
  payload->completion.swap(completion);
  payload->committed = true;
  if (trace_level_) {
    trace_primitives_ = 0;
    trace_resources_.clear();
    trace_resource_bytes_ = 0;
    trace_barriers_ = 0;
    trace_encoders_ = 0;
    trace_encode_start_ = 0;
  }
  buffer_->commit();
  buffer_ = std::move(next);
  buffer_ops_ = 0;
  buffer_sizes_ = 0;
}

void CommandEncoder::synchronize() {
  auto pool = new_scoped_memory_pool();
  auto cbuf = buffer_; // retained
  end_encoding();
  commit(nullptr, "synchronize");
  cbuf->waitUntilCompleted();

  if (!exiting_) {
    error_.check();
  }
}

#ifndef NDEBUG
void CommandEncoder::verify_graph(
    const char* primitive_name,
    const std::vector<array>& inputs,
    const std::vector<array>& outputs) {
  if (exiting_) {
    return;
  }
  if (allocator::allocator().has_invalid_memory(registered_data_ptrs_)) {
    throw std::runtime_error(
        fmt::format(
            "There are invalid memory registered when calling {}::eval_gpu, "
            "which is a bug that corrupts the graph, and usually caused by "
            "temporary arrays not registered with \"add_temporary\" method.",
            primitive_name));
  }
  for (const auto& temp : temporaries_) {
    auto pred = [&temp](auto& arr) {
      return arr.data_shared_ptr() == temp.data_shared_ptr();
    };
    if (std::find_if(inputs.begin(), inputs.end(), pred) != inputs.end()) {
      throw std::runtime_error(
          fmt::format(
              "An input of array is registered as temporary when calling "
              "{}::eval_gpu, which is a bug that corrupts the graph.",
              primitive_name));
    }
    if (std::find_if(outputs.begin(), outputs.end(), pred) != outputs.end()) {
      throw std::runtime_error(
          fmt::format(
              "A output of array is registered as temporary when calling "
              "{}::eval_gpu, which is a bug that corrupts the graph.",
              primitive_name));
    }
  }
}
#endif

MTL::ComputeCommandEncoder* CommandEncoder::get_command_encoder() {
  if (!encoder_) {
    error_.check();
    if (trace_level_) {
      if (!trace_encode_start_) {
        trace_encode_start_ = command_trace_seconds();
      }
      ++trace_encoders_;
    }
    // Serial dispatch is an opt-in comparison with fixed-graph runtimes.
    // Keep the usual resource bookkeeping and cross-encoder fences.
    static const bool serial = config::get("MLX_METAL_SERIAL_ENCODER", 0) == 1;
    encoder_ = NS::RetainPtr(buffer_->computeCommandEncoder(
        serial ? MTL::DispatchTypeSerial : MTL::DispatchTypeConcurrent));
    fence_ = NS::TransferPtr(device_.mtl_device()->newFence());
  }
  return encoder_.get();
}

Device::Device() : device_(load_device()), residency_sets_(device_.get()) {
  auto pool = new_scoped_memory_pool();
  default_library_ = NS::TransferPtr(load_default_library(device_.get()));
  arch_ = metal_gpu_arch();
  if (arch_.empty()) {
    arch_ = std::string(device_->architecture()->name()->utf8String());
  }
  int ag_tens = 0;
  int ag_ones = 0;
  if (arch_.size() >= 3) {
    ag_tens = arch_[arch_.size() - 3] - '0';
    ag_ones = arch_[arch_.size() - 2] - '0';
    ag_tens = (ag_tens < 10 && ag_tens >= 0) ? ag_tens : 0;
    ag_ones = (ag_ones < 10 && ag_ones >= 0) ? ag_ones : 0;
  }
  arch_gen_ = ag_tens * 10 + ag_ones;
  auto arch = arch_.back();
  switch (arch) {
    case 'p': // phone
      max_ops_per_buffer_ = 20;
      max_mb_per_buffer_ = 40;
      break;
    case 'g': // base, pro
      max_ops_per_buffer_ = 40;
      max_mb_per_buffer_ = 40;
      break;
    case 's': // max
      max_ops_per_buffer_ = 150;
      max_mb_per_buffer_ = 50;
      break;
    case 'd': // ultra
      max_ops_per_buffer_ = 150;
      max_mb_per_buffer_ = 50;
      break;
    default: // default to medium
      max_ops_per_buffer_ = 40;
      max_mb_per_buffer_ = 40;
      break;
  }
}

Device::~Device() = default;

MTL::Library* Device::get_library(
    const std::string& name,
    const std::string& path /* = "" */) {
  {
    std::shared_lock rlock(library_mtx_);
    if (auto it = library_map_.find(name); it != library_map_.end()) {
      return it->second.get();
    }
  }

  std::unique_lock wlock(library_mtx_);
  if (auto it = library_map_.find(name); it != library_map_.end()) {
    return it->second.get();
  }

  auto new_lib = load_library(device_.get(), name, path.c_str());
  library_map_.insert({name, NS::TransferPtr(new_lib)});
  return new_lib;
}

NS::SharedPtr<MTL::Library> Device::build_library_(
    const std::string& source_string,
    const fast::CompileOptions& compile_options) {
  auto pool = new_scoped_memory_pool();

  auto ns_code =
      NS::String::string(source_string.c_str(), NS::ASCIIStringEncoding);

  NS::Error* error = nullptr;
  auto options = MTL::CompileOptions::alloc()->init()->autorelease();
  set_compile_options(options, compile_options);
  options->setLanguageVersion(get_metal_version());
#ifndef NDEBUG
  if (options->languageVersion() >= MTL::LanguageVersion3_2) {
    options->setEnableLogging(true);
  }
#endif
  auto mtl_lib = NS::TransferPtr(device_->newLibrary(ns_code, options, &error));

  // Throw error if unable to compile library
  if (!mtl_lib) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to build metal library from source\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    throw std::runtime_error(msg.str());
  }

  return mtl_lib;
}

NS::SharedPtr<MTL::Function> Device::get_function_(
    const std::string& name,
    MTL::Library* mtl_lib) {
  auto pool = new_scoped_memory_pool();
  // Pull kernel from library
  auto ns_name = NS::String::string(name.c_str(), NS::ASCIIStringEncoding);
  return NS::TransferPtr(mtl_lib->newFunction(ns_name));
}

NS::SharedPtr<MTL::Function> Device::get_function_(
    const std::string& name,
    const std::string& specialized_name,
    const MTLFCList& func_consts,
    MTL::Library* mtl_lib) {
  if (func_consts.empty() && (specialized_name == name)) {
    return get_function_(name, mtl_lib);
  }

  auto pool = new_scoped_memory_pool();

  // Prepare function constants
  auto mtl_func_consts =
      MTL::FunctionConstantValues::alloc()->init()->autorelease();

  for (auto [value, type, index] : func_consts) {
    mtl_func_consts->setConstantValue(value, type, index);
  }

  // Prepare function desc
  auto desc = MTL::FunctionDescriptor::functionDescriptor();
  desc->setName(NS::String::string(name.c_str(), NS::ASCIIStringEncoding));
  desc->setSpecializedName(
      NS::String::string(specialized_name.c_str(), NS::ASCIIStringEncoding));
  desc->setConstantValues(mtl_func_consts);

  // Pull kernel from library
  NS::Error* error = nullptr;
  auto mtl_function = NS::TransferPtr(mtl_lib->newFunction(desc, &error));

  // Throw error if unable to build metal function
  if (!mtl_function) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load function " << name << "\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    throw std::runtime_error(msg.str());
  }

  return mtl_function;
}

NS::SharedPtr<MTL::ComputePipelineState> Device::get_kernel_(
    const std::string& name,
    const MTL::Function* mtl_function) {
  // Compile kernel to compute pipeline
  NS::Error* error = nullptr;
  NS::SharedPtr<MTL::ComputePipelineState> kernel;

  if (mtl_function) {
    kernel =
        NS::TransferPtr(device_->newComputePipelineState(mtl_function, &error));
  }

  // Throw error if unable to compile metal function
  if (!mtl_function || !kernel) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load kernel " << name << "\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    throw std::runtime_error(msg.str());
  }

  return kernel;
}

NS::SharedPtr<MTL::ComputePipelineState> Device::get_kernel_(
    const std::string& name,
    const MTL::Function* mtl_function,
    const MTL::LinkedFunctions* linked_functions) {
  // Check inputs
  if (!linked_functions) {
    return get_kernel_(name, mtl_function);
  }

  if (!mtl_function) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load kernel " << name << "\n";
    throw std::runtime_error(msg.str());
  }

  auto pool = new_scoped_memory_pool();

  // Prepare compute pipeline state descriptor
  auto desc = MTL::ComputePipelineDescriptor::alloc()->init()->autorelease();
  desc->setComputeFunction(mtl_function);
  desc->setLinkedFunctions(linked_functions);

  // Compile kernel to compute pipeline
  NS::Error* error = nullptr;
  auto kernel = NS::TransferPtr(device_->newComputePipelineState(
      desc, MTL::PipelineOptionNone, nullptr, &error));

  // Throw error if unable to compile metal function
  if (!kernel) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load kernel " << name << "\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    throw std::runtime_error(msg.str());
  }

  return kernel;
}

MTL::Library* Device::get_library(
    const std::string& name,
    const fast::CompileOptions& compile_options,
    const std::function<std::string(void)>& builder) {
  {
    std::shared_lock rlock(library_mtx_);
    if (auto it = library_map_.find(name); it != library_map_.end()) {
      return it->second.get();
    }
  }

  std::unique_lock wlock(library_mtx_);
  if (auto it = library_map_.find(name); it != library_map_.end()) {
    return it->second.get();
  }

  if (!config::get("MLX_METAL_RUNTIME_COMPILE", 1)) {
    throw std::runtime_error(
        "[metal::Device] Library " + name +
        " is not loaded and runtime compilation is disabled.");
  }

  auto mtl_lib = build_library_(builder(), compile_options);
  library_map_.insert({name, mtl_lib});
  return mtl_lib.get();
}

void Device::clear_library(const std::string& name) {
  std::unique_lock wlock(library_mtx_);
  if (auto it = library_map_.find(name); it != library_map_.end()) {
    library_kernels_.erase(it->second.get());
    library_map_.erase(it);
  }
}

NS::SharedPtr<MTL::LinkedFunctions> Device::get_linked_functions_(
    const std::vector<MTL::Function*>& funcs) {
  if (funcs.empty()) {
    return nullptr;
  }

  auto pool = new_scoped_memory_pool();
  auto lfuncs = NS::TransferPtr(MTL::LinkedFunctions::linkedFunctions());
  NS::Array* funcs_arr = NS::Array::array(
      reinterpret_cast<const NS::Object* const*>(funcs.data()), funcs.size());
  lfuncs->setPrivateFunctions(funcs_arr);
  return lfuncs;
}

MTL::ComputePipelineState* Device::get_kernel_(
    const std::string& base_name,
    MTL::Library* mtl_lib,
    const std::string& hash_name,
    const MTLFCList& func_consts /* = {} */,
    const std::vector<MTL::Function*>& linked_functions /* = {} */) {
  // Single writer allowed
  std::unique_lock wlock(kernel_mtx_);

  // Try loading again to avoid loading twice
  auto& kernel_map_ = library_kernels_[mtl_lib];
  if (auto it = kernel_map_.find(hash_name); it != kernel_map_.end()) {
    return it->second.get();
  }

  auto pool = new_scoped_memory_pool();

  // Pull kernel from library
  auto mtl_function = get_function_(base_name, hash_name, func_consts, mtl_lib);

  // Compile kernel to compute pipeline
  auto mtl_linked_funcs = get_linked_functions_(linked_functions);
  auto kernel =
      get_kernel_(hash_name, mtl_function.get(), mtl_linked_funcs.get());

  // Add kernel to cache
  kernel_map_.insert({hash_name, kernel});

  return kernel.get();
}

MTL::ComputePipelineState* Device::get_kernel(
    const std::string& base_name,
    MTL::Library* mtl_lib,
    const std::string& hash_name /* = "" */,
    const MTLFCList& func_consts /* = {} */,
    const std::vector<MTL::Function*>& linked_functions /* = {} */) {
  const auto& kname = hash_name.empty() ? base_name : hash_name;
  {
    // Multiple readers allowed
    std::shared_lock lock(kernel_mtx_);

    // Look for cached kernel
    auto library_it = library_kernels_.find(mtl_lib);
    if (library_it != library_kernels_.end()) {
      auto kernel_it = library_it->second.find(kname);
      if (kernel_it != library_it->second.end()) {
        return kernel_it->second.get();
      }
    }
  }
  return get_kernel_(base_name, mtl_lib, kname, func_consts, linked_functions);
}

MTL::ComputePipelineState* Device::get_kernel(
    const std::string& base_name,
    const std::string& hash_name /*  = "" */,
    const MTLFCList& func_consts /*  = {} */,
    const std::vector<MTL::Function*>& linked_functions /*  = {} */) {
  return get_kernel(
      base_name,
      default_library_.get(),
      hash_name,
      func_consts,
      linked_functions);
}

Device& device(mlx::core::Device) {
  // Leak singleton device intentionally, to avoid cases where a compute kernel
  // returns and tries to access the object after it has been freed by the main
  // thread teardown.
  static Device* metal_device = new Device;
  return *metal_device;
}

CommandEncoder& get_command_encoder(Stream s) {
  auto& encoders = get_command_encoders();
  auto it = encoders.find(s.index);
  if (it == encoders.end()) {
    auto& global_encoders = get_global_command_encoders();
    it = global_encoders.find(s.index);
    if (it == global_encoders.end()) {
      throw std::runtime_error(
          fmt::format(
              "There is no Stream(gpu, {}) in current thread.", s.index));
    }
  }
  return it->second;
}

std::unordered_map<int, CommandEncoder>& get_command_encoders() {
  if (is_main_thread()) {
    static auto* encoders = new std::unordered_map<int, CommandEncoder>();
    return *encoders;
  } else {
    static thread_local std::unordered_map<int, CommandEncoder> encoders;
    return encoders;
  }
}

std::unordered_map<int, CommandEncoder>& get_global_command_encoders() {
  static std::unordered_map<int, CommandEncoder> encoders;
  return encoders;
}

NS::SharedPtr<NS::AutoreleasePool> new_scoped_memory_pool() {
  return NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
}

bool is_nax_available() {
#ifdef MLX_METAL_NO_NAX
  return false;
#else
  auto _check_nax = []() {
    bool can_use_nax = false;
    if (__builtin_available(
            macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *)) {
      can_use_nax = true;
    }
    auto& d = metal::device(mlx::core::Device::gpu);
    auto arch = d.get_architecture().back();
    auto gen = d.get_architecture_gen();
    can_use_nax &= gen >= (arch == 'p' ? 18 : 17);
    return can_use_nax;
  };
  static bool is_nax_available_ = _check_nax();
  return is_nax_available_;
#endif
}

int gpu_core_count() {
  static int count = []() {
    int count = 0;
#if TARGET_OS_OSX
    io_iterator_t it;
    if (IOServiceGetMatchingServices(
            kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) !=
        KERN_SUCCESS) {
      return count;
    }
    while (io_object_t entry = IOIteratorNext(it)) {
      CFTypeRef prop = IORegistryEntryCreateCFProperty(
          entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
      if (prop) {
        if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
          CFNumberGetValue(
              static_cast<CFNumberRef>(prop), kCFNumberIntType, &count);
        }
        CFRelease(prop);
      }
      IOObjectRelease(entry);
      if (count > 0) {
        break;
      }
    }
    IOObjectRelease(it);
#endif // TARGET_OS_OSX
    return count;
  }();
  return count;
}

} // namespace mlx::core::metal
