// Copyright © 2023-2024 Apple Inc.
#include <cstdio>
#include <memory>
#include <sstream>

#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/primitives.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

namespace mlx::core::gpu {

void init() {}

void new_stream(Stream s) {
  assert(s.device == Device::gpu);
  auto& encoders = metal::get_command_encoders();
  auto& d = metal::device(s.device);
  encoders.try_emplace(s.index, d, s.index, d.residency_sets());
}

void new_thread_unsafe_stream(Stream s) {
  assert(s.device == Device::gpu);
  auto& encoders = metal::get_global_command_encoders();
  auto& d = metal::device(s.device);
  encoders.try_emplace(s.index, d, s.index, d.residency_sets());
}

void eval(array& arr, bool needs_fence) {
  auto pool = metal::new_scoped_memory_pool();
  auto s = arr.primitive().stream();
  auto& encoder = metal::get_command_encoder(s);
  auto* command_buffer = encoder.get_command_buffer();
  if (const int trace = encoder.trace_level()) {
    encoder.trace_primitive();
    if (trace >= 2) {
      if (trace >= 3) {
        std::ostringstream os;
        os << "n" << arr.inputs().size() << ":";
        for (auto& in : arr.inputs()) {
          os << in.dtype() << ",";
        }
        os << ">" << arr.dtype();
        fprintf(
            stderr,
            "[metal-op] %s %s commandBuffer=%p stream=%d\n",
            arr.primitive().name(),
            os.str().c_str(),
            static_cast<void*>(command_buffer),
            s.index);
      } else {
        fprintf(
            stderr,
            "[metal-op] %s commandBuffer=%p stream=%d\n",
            arr.primitive().name(),
            static_cast<void*>(command_buffer),
            s.index);
      }
    }
  }

  auto outputs = arr.outputs();
  {
    // If the array is a tracer hold a reference
    // to its inputs so they don't get donated
    std::vector<array> inputs;
    if (arr.is_tracer()) {
      inputs = arr.inputs();
    }

    debug_set_primitive_buffer_label(command_buffer, arr.primitive());
    arr.primitive().eval_gpu(arr.inputs(), outputs);
  }
  // The kernel is queued, so a later failure must not run it again.
  arr.set_status(array::Status::evaluated);
  for (auto& sib : arr.siblings()) {
    sib.set_status(array::Status::evaluated);
  }

  // Accumulate into the encoder — one completed-handler per commit retains
  // all input/sibling storage (previously each eval built a set and
  // attached its own ObjC block).
  encoder.retain_inputs(arr);

#ifndef NDEBUG
  encoder.verify_graph(arr.primitive().name(), arr.inputs(), outputs);
#endif

  // Retain the raw buffer of output when it is passed to another stream, see
  // test_gpu_output_read_on_other_stream_lifetime for the test case.
  if (needs_fence) {
    if (auto* ptr = arr.buffer().ptr(); ptr) {
      encoder.retain_buffer(static_cast<MTL::Buffer*>(ptr));
    }
  }

  if (encoder.needs_commit()) {
    encoder.end_encoding();
    auto active = std::make_shared<scheduler::ActiveTask>(s);
    encoder.commit(
        [active]() { active->done(); },
        encoder.commit_reason());
  }
}

void finalize(Stream s) {
  auto pool = metal::new_scoped_memory_pool();
  auto& encoder = metal::get_command_encoder(s);
  encoder.end_encoding();
  encoder.commit(nullptr, "finalize");
}

void synchronize(Stream s) {
  metal::get_command_encoder(s).synchronize();
}

void clear_streams() {
  metal::get_command_encoders().clear();
  if (is_main_thread()) {
    metal::get_global_command_encoders().clear();
  }
}

} // namespace mlx::core::gpu
