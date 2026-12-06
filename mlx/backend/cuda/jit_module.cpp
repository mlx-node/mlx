// Copyright © 2025-2026 Apple Inc.

#include "mlx/backend/cuda/jit_module.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/io/load.h"
#include "mlx/version.h"

#include "cuda_jit_sources.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <shared_mutex>

#include <fmt/format.h>
#include <nvrtc.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace mlx::core::cu {

// Defined in dirs.cpp to avoid invalidating compile cache.
const char* cccl_dir();

namespace {

#define CHECK_NVRTC_ERROR(cmd) check_nvrtc_error(#cmd, (cmd))

void check_nvrtc_error(const char* name, nvrtcResult err) {
  if (err != NVRTC_SUCCESS) {
    throw std::runtime_error(
        fmt::format("{} failed: {}", name, nvrtcGetErrorString(err)));
  }
}

// Return the default path to CUDA toolkit.
const std::filesystem::path& default_cuda_toolkit_path() {
#if defined(_WIN32)
  static auto cached_path = []() -> std::filesystem::path {
    std::filesystem::path root(
        LR"(C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA)");
    std::error_code ec;
    if (std::filesystem::exists(root, ec)) {
      for (auto& file : std::filesystem::directory_iterator(root, ec)) {
        if (std::filesystem::exists(file.path() / "include" / "cuda.h", ec)) {
          return file.path();
        }
      }
    }
    return {};
  }();
#else
  static std::filesystem::path cached_path = "/usr/local/cuda";
#endif
  return cached_path;
}

// Get the dirname of nvidia python package that contains CUDA headers.
inline const char* cudart_dirname() {
#if CUDART_VERSION == 0
#error "CUDART_VERSION not defined"
#elif CUDART_VERSION < 13000
  return "cuda_runtime";
#elif CUDART_VERSION < 14000
  return "cu13";
#else
  return "cu14";
#endif
}

#if defined(_WIN32)
// current_binary_dir() reads the module name in the ANSI code page, which
// drops characters outside it.
std::filesystem::path module_dir() {
  HMODULE module = nullptr;
  if (GetModuleHandleExW(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
          reinterpret_cast<LPCWSTR>(&module_dir),
          &module)) {
    std::wstring name(MAX_PATH, L'\0');
    while (DWORD size = GetModuleFileNameW(
               module, name.data(), static_cast<DWORD>(name.size()))) {
      if (size < name.size()) {
        name.resize(size);
        return std::filesystem::path(name).parent_path();
      }
      name.resize(name.size() * 2);
    }
  }
  return current_binary_dir();
}

std::string narrow(UINT code_page, const std::wstring& wide) {
  int size = WideCharToMultiByte(
      code_page,
      0,
      wide.data(),
      static_cast<int>(wide.size()),
      nullptr,
      0,
      nullptr,
      nullptr);
  std::string out(std::max(size, 0), '\0');
  WideCharToMultiByte(
      code_page,
      0,
      wide.data(),
      static_cast<int>(wide.size()),
      out.data(),
      size,
      nullptr,
      nullptr);
  return out;
}

std::wstring widen(const std::string& ansi) {
  int size = MultiByteToWideChar(
      CP_ACP, 0, ansi.data(), static_cast<int>(ansi.size()), nullptr, 0);
  std::wstring out(std::max(size, 0), L'\0');
  MultiByteToWideChar(
      CP_ACP, 0, ansi.data(), static_cast<int>(ansi.size()), out.data(), size);
  return out;
}

std::wstring strip_prefix(const std::wstring& path) {
  if (path.starts_with(LR"(\\?\UNC\)")) {
    return LR"(\\)" + path.substr(8);
  }
  if (path.starts_with(LR"(\\?\)") && path.size() > 5 && path[5] == L':') {
    return path.substr(4);
  }
  return path;
}

// `path` as an absolute extended-length path, so folders past MAX_PATH open.
std::wstring extended(const std::filesystem::path& path) {
  std::wstring out = path.wstring();
  if (!out.starts_with(LR"(\\?\)")) {
    std::error_code ec;
    auto full = std::filesystem::absolute(path, ec);
    if (!ec) {
      out = full.wstring();
    }
    out = out.starts_with(LR"(\\)") ? LR"(\\?\UNC\)" + out.substr(2)
                                    : LR"(\\?\)" + out;
  }
  while (out.size() > 7 && (out.back() == L'\\' || out.back() == L'/')) {
    out.pop_back();
  }
  return out;
}

// The longest file path under `dir`, relative to it, or nullopt when the walk
// fails or finds no file. A walk also records each direct subfolder, so a CCCL
// folder inside a walked include folder is not walked again.
std::optional<std::wstring> deepest_file(
    const std::wstring& dir,
    std::map<std::wstring, std::optional<std::wstring>>& walked) {
  if (auto it = walked.find(dir); it != walked.end()) {
    return it->second;
  }
  namespace fs = std::filesystem;
  std::map<std::wstring, std::wstring> found{{dir, L""}};
  std::error_code ec;
  for (fs::recursive_directory_iterator
           it(dir, fs::directory_options::skip_permission_denied, ec),
       end;
       !ec && it != end;
       it.increment(ec)) {
    std::error_code file_ec;
    if (!it->is_regular_file(file_ec)) {
      continue;
    }
    std::wstring rel = it->path().wstring().substr(dir.size());
    if (rel.size() > found[dir].size()) {
      found[dir] = rel;
    }
    if (size_t sub = rel.find(L'\\', 1); sub != std::wstring::npos) {
      auto& child = found[dir + rel.substr(0, sub)];
      if (rel.size() - sub > child.size()) {
        child = rel.substr(sub);
      }
    }
  }
  if (ec || found[dir].empty()) {
    return walked[dir] = std::nullopt;
  }
  for (auto& [folder, file] : found) {
    walked.emplace(folder, file);
  }
  return walked[dir];
}
#endif

// The path in environment variable `name`, or nullopt when it is not set.
// Windows reads it wide: the narrow copy loses characters outside the ANSI
// code page.
std::optional<std::filesystem::path> env_path(const char* name) {
#if defined(_WIN32)
  std::wstring key = std::filesystem::path(name).wstring();
  std::wstring value;
  for (DWORD size = 0;;) {
    SetLastError(ERROR_SUCCESS);
    DWORD got = GetEnvironmentVariableW(key.c_str(), value.data(), size);
    if (got == 0 && GetLastError() == ERROR_ENVVAR_NOT_FOUND) {
      return std::nullopt;
    }
    if (got < size) {
      value.resize(got);
      break;
    }
    if (got == 0) {
      return std::nullopt;
    }
    // The value grew since the last call.
    size = got;
    value.resize(size);
  }
  if (value.empty()) {
    return std::filesystem::path();
  }
  return std::filesystem::path(extended(value));
#else
  const char* value = std::getenv(name);
  if (!value) {
    return std::nullopt;
  }
  return std::filesystem::path(value);
#endif
}

// The --include-path value for `dir`, or nullopt when there is none; `why`
// says why there is none, or why a header may not open under the value
// returned. NVRTC reads it in the ANSI code page and appends `/<header>`
// without normalizing `\\?\` paths, so on Windows it must be a plain drive or
// UNC path in that code page: the first one under which the deepest header
// opens, else the shortest.
std::optional<std::string> nvrtc_path(
    const std::filesystem::path& dir,
    [[maybe_unused]] std::string& why,
    [[maybe_unused]] std::map<std::wstring, std::optional<std::wstring>>&
        walked) {
#if defined(_WIN32)
  namespace fs = std::filesystem;
  const std::wstring ext = extended(dir);
  std::optional<std::wstring> header = deepest_file(ext, walked);
  if (header) {
    std::replace(header->begin(), header->end(), L'\\', L'/');
  }

  std::wstring dos = ext;
  if (strip_prefix(dos) == dos) {
    // A volume GUID path: ask for its drive-letter or UNC form.
    dos.clear();
    HANDLE file = CreateFileW(
        ext.c_str(),
        0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS,
        nullptr);
    if (file != INVALID_HANDLE_VALUE) {
      std::wstring final_path(32768, L'\0');
      DWORD size = GetFinalPathNameByHandleW(
          file,
          final_path.data(),
          static_cast<DWORD>(final_path.size()),
          FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
      CloseHandle(file);
      if (size > 0 && size < final_path.size()) {
        dos = final_path.substr(0, size);
      }
    }
  }
  std::vector<std::wstring> forms;
  if (!dos.empty()) {
    forms.push_back(strip_prefix(dos));
    if (DWORD size = GetShortPathNameW(dos.c_str(), nullptr, 0)) {
      std::wstring alias(size, L'\0');
      alias.resize(GetShortPathNameW(dos.c_str(), alias.data(), size));
      alias = strip_prefix(alias);
      if (!alias.empty() && alias != forms[0]) {
        forms.push_back(alias);
      }
    }
  }

  std::vector<std::string> reasons;
  std::optional<std::wstring> shortest;
  for (const auto& form : forms) {
    std::error_code ec;
    if (widen(narrow(CP_ACP, form)) != form) {
      reasons.push_back(
          fmt::format(
              "{} is not representable in code page {}",
              narrow(CP_UTF8, form),
              GetACP()));
    } else if (!fs::equivalent(ext, fs::path(form), ec)) {
      reasons.push_back(
          fmt::format(
              "{} ({} characters) is not the same folder (error {})",
              narrow(CP_UTF8, form),
              form.size(),
              ec.value()));
    } else if (
        header &&
        GetFileAttributesW((form + *header).c_str()) !=
            INVALID_FILE_ATTRIBUTES) {
      return narrow(CP_ACP, form);
    } else {
      if (header) {
        reasons.push_back(
            fmt::format(
                "{}{} ({} characters) does not open",
                narrow(CP_UTF8, form),
                narrow(CP_UTF8, *header),
                form.size() + header->size()));
      }
      if (!shortest || form.size() < shortest->size()) {
        shortest = form;
      }
    }
  }
  if (forms.empty()) {
    reasons.push_back("it has no drive-letter or UNC path");
  } else if (forms.size() == 1) {
    reasons.push_back("there is no shorter 8.3 name");
  }
  if (!header) {
    reasons.push_back("its files cannot be listed");
  }
  why = (shortest ? "NVRTC may not open every header in "
                  : "NVRTC cannot open the headers in ") +
      narrow(CP_UTF8, dir.wstring()) + ": ";
  for (size_t i = 0; i < reasons.size(); ++i) {
    why += (i ? "; " : "") + reasons[i];
  }
  if (shortest) {
    return narrow(CP_ACP, *shortest);
  }
  return std::nullopt;
#else
  return dir.string();
#endif
}

struct IncludePaths {
  std::vector<std::string> args;
  // Why a header may not open under an include path; added to compile errors.
  std::string why;
};

// Return the --include-path args used for invoking NVRTC.
const IncludePaths& include_paths() {
  static IncludePaths cached_paths = []() {
    IncludePaths paths;
    std::error_code ec;
    std::map<std::wstring, std::optional<std::wstring>> walked;
    // A folder NVRTC cannot open throws, except a CCCL root, which falls
    // through to the next one.
    auto add = [&paths, &walked](
                   const std::filesystem::path& dir, bool required) {
      std::string why;
      auto path = nvrtc_path(dir, why, walked);
      if (path) {
        paths.args.push_back(fmt::format("--include-path={}", *path));
      } else if (required) {
        throw std::runtime_error(why);
      }
      if (!why.empty()) {
        paths.why += (paths.why.empty() ? "" : ". ") + why;
      }
      return path.has_value();
    };
    // Add path to bundled headers.
    auto has_bundled_headers = [](const std::filesystem::path& include_dir) {
      std::error_code check_ec;
      return std::filesystem::exists(include_dir / "cccl", check_ec) ||
          std::filesystem::exists(include_dir / "cutlass", check_ec);
    };
#if defined(_WIN32)
    auto binary_dir = module_dir();
#else
    auto binary_dir = current_binary_dir();
#endif
    auto root_dir = binary_dir;
    std::filesystem::path path;
    // 1. Colocated `<binary_dir>/include` (flat npm addon layout, local dev).
    // 2. `<binary_dir>/../include` (Python wheels `mlx/lib/libmlx.so`, Cargo <
    //    1.100 `target/<profile>/deps/<bin>`).
    // 3. Cargo >= 1.100 `target/<profile>/build/<pkg>/<hash>/out/<bin>` ->
    //    `target/<profile>/include`.
    // 4. Explicit `MLX_CUDA_INCLUDE_DIR` override.
    if (has_bundled_headers(binary_dir / "include")) {
      path = binary_dir / "include";
    } else if (has_bundled_headers(binary_dir.parent_path() / "include")) {
      root_dir = binary_dir.parent_path();
      path = root_dir / "include";
    } else if (
        binary_dir.filename() == "out" &&
        binary_dir.parent_path().parent_path().parent_path().filename() ==
            "build" &&
        has_bundled_headers(
            binary_dir.parent_path()
                .parent_path()
                .parent_path()
                .parent_path() /
            "include")) {
      root_dir = binary_dir.parent_path()
                     .parent_path()
                     .parent_path()
                     .parent_path();
      path = root_dir / "include";
    } else if (auto env_inc = env_path("MLX_CUDA_INCLUDE_DIR"); env_inc &&
               !env_inc->empty() && std::filesystem::exists(*env_inc, ec)) {
      path = *env_inc;
    } else {
#if !defined(_WIN32)
      root_dir = binary_dir.parent_path();
#endif
      path = root_dir / "include";
    }
    if (std::filesystem::exists(path, ec)) {
      add(path, true);
    }
    // Add path to CCCL headers.
    bool has_cccl = false;
    path = path / "cccl";
    if (!std::filesystem::exists(path, ec) && cccl_dir()) {
      path = cccl_dir();
    }
    if (std::filesystem::exists(path, ec)) {
      has_cccl = add(path, false);
    }
    // Add path to CUDA runtime headers, try local-installed python package
    // first and then system-installed headers.
    path = root_dir.parent_path() / "nvidia" / cudart_dirname() / "include";
    if (!std::filesystem::exists(path, ec)) {
      auto home = env_path("CUDA_HOME");
      if (!home) {
        home = env_path("CUDA_PATH");
      }
      path = home ? *home : default_cuda_toolkit_path();
      if (!path.empty()) {
        path = path / "include";
      }
      if (path.empty() || !std::filesystem::exists(path, ec)) {
        throw std::runtime_error(
            "Can not find locations of CUDA headers, please set environment "
            "variable CUDA_HOME or CUDA_PATH.");
      }
    }
    add(path, true);
    if (!has_cccl && std::filesystem::exists(path / "cccl", ec)) {
      add(path / "cccl", false);
    }
    return paths;
  }();
  return cached_paths;
}

// Get the cache directory for storing compiled results.
const std::filesystem::path& ptx_cache_dir() {
  static std::filesystem::path cache = []() -> std::filesystem::path {
    std::filesystem::path cache;
#if defined(_WIN32)
    auto dir = _wgetenv(L"MLX_PTX_CACHE_DIR");
#else
    auto dir = std::getenv("MLX_PTX_CACHE_DIR");
#endif
    if (dir) {
      cache = dir;
    } else {
      cache =
          std::filesystem::temp_directory_path() / "mlx" / version() / "ptx";
    }

#if defined(_WIN32)
    // Add "\\?\" prefix to support long file path.
    const wchar_t* long_path_prefix = L"\\\\?\\";
    if (cache.is_relative()) {
      cache = std::filesystem::absolute(cache);
    }
    if (!cache.native().starts_with(long_path_prefix)) {
      cache = long_path_prefix + cache.native();
    }
#endif

    return cache;
  }();
  return cache;
}

std::filesystem::path get_ptx_path(
    const std::filesystem::path& cache_dir,
    const std::string& module_name) {
#if defined(_WIN32)
  std::string safe_name = module_name;
  for (char& c : safe_name) {
    switch (c) {
      case '<':
      case '>':
      case ':':
      case '"':
      case '/':
      case '\\':
      case '|':
      case '?':
      case '*':
        c = '_';
        break;
      default:
        break;
    }
  }
  const std::string& name = safe_name;
#else
  const std::string& name = module_name;
#endif
  // Headroom below the 255-byte limit for the signature suffix and ".ptx".
  constexpr int max_file_name_length = 220;
  if (name.size() <= max_file_name_length) {
    return cache_dir / (name + ".ptx");
  }

  auto ptx_path = cache_dir;
  int offset = 0;
  while (name.size() - offset > max_file_name_length) {
    ptx_path /= name.substr(offset, max_file_name_length);
    offset += max_file_name_length;
  }
  ptx_path /= name.substr(offset) + ".ptx";

  return ptx_path;
}

// Try to read the cached |ptx| and |ptx_kernels| from |cache_dir|.
bool read_cached_ptx(
    const std::filesystem::path& cache_dir,
    const std::string& module_name,
    std::string& ptx,
    std::vector<std::pair<std::string, std::string>>& ptx_kernels) {
  if (cache_dir.empty()) {
    return false;
  }

  auto ptx_path = get_ptx_path(cache_dir, module_name);
  std::ifstream ptx_file(ptx_path, std::ios::binary | std::ios::ate);
  std::streamoff ptx_size = ptx_file.tellg();
  if (ptx_size <= 0 || !ptx_file.seekg(0)) {
    return false;
  }
  std::ifstream txt_file(ptx_path.replace_extension(".txt"), std::ios::binary);
  std::string line;
  // The CUDA loader takes a pointer without a size. Reject a short image first.
  if (!std::getline(txt_file, line) || line != std::to_string(ptx_size)) {
    return false;
  }
  std::string cached_ptx(ptx_size, '\0');
  if (!ptx_file.read(cached_ptx.data(), ptx_size)) {
    return false;
  }

  std::vector<std::pair<std::string, std::string>> cached_kernels;
  while (std::getline(txt_file, line)) {
    auto tab = line.find('\t');
    if (tab == std::string::npos || tab == 0 || tab + 1 == line.size()) {
      return false;
    }
    cached_kernels.emplace_back(line.substr(0, tab), line.substr(tab + 1));
  }
  if (txt_file.bad() || cached_kernels.empty()) {
    return false;
  }
  ptx = std::move(cached_ptx);
  ptx_kernels = std::move(cached_kernels);
  return true;
}

// Write the |ptx| and |ptx_kernels| to |cache_dir| with |name|.
void write_cached_ptx(
    const std::filesystem::path& cache_dir,
    const std::string& module_name,
    const std::string& ptx,
    const std::vector<std::pair<std::string, std::string>>& ptx_kernels,
    const std::string& source_code) {
  if (cache_dir.empty()) {
    return;
  }

  auto ptx_path = get_ptx_path(cache_dir, module_name);

  std::ostringstream names;
  names << ptx.size() << '\n';
  for (const auto& [name, mangled] : ptx_kernels) {
    names << name << "\t" << mangled << '\n';
  }

  try {
    std::filesystem::create_directories(ptx_path.parent_path());
    auto write = [](const std::filesystem::path& path,
                    const std::string& data) {
      io::write_and_replace(path, [&](const std::filesystem::path& tmp) {
        std::ofstream file;
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(tmp, std::ios::binary);
        file.write(data.data(), data.size());
        file.close();
      });
    };
    // Publish the executable last, after its names and diagnostic source.
    auto path = ptx_path;
    write(path.replace_extension(".txt"), names.str());
    write(path.replace_extension(".cu"), source_code);
    write(ptx_path, ptx);
  } catch (const std::filesystem::filesystem_error&) {
    // A cache write failure does not prevent using the compiled kernel.
  } catch (const std::ios_base::failure&) {
  }
}

// Return if |device|'s version is not newer than |major|.|minor| version.
inline bool version_lower_equal(Device& device, int major, int minor) {
  if (device.compute_capability_major() < major) {
    return true;
  } else if (device.compute_capability_major() == major) {
    return device.compute_capability_minor() <= minor;
  } else {
    return false;
  }
}

// Return whether NVRTC supports compiling to |device|'s SASS code.
bool compiler_supports_device_sass(Device& device) {
  int nvrtc_major, nvrtc_minor;
  CHECK_NVRTC_ERROR(nvrtcVersion(&nvrtc_major, &nvrtc_minor));
  if (nvrtc_major < 9) {
    return false;
  } else if (nvrtc_major == 9) {
    return version_lower_equal(device, 7, 2);
  } else if (nvrtc_major == 10) {
    return version_lower_equal(device, 7, 5);
  } else if (nvrtc_major == 11 && nvrtc_minor == 0) {
    return version_lower_equal(device, 8, 0);
  } else if (nvrtc_major == 11 && nvrtc_minor < 8) {
    return version_lower_equal(device, 8, 6);
  } else {
    return true;
  }
}

#define INCLUDE_PREFIX "mlx/backend/cuda/device/"

constexpr const char* g_include_names[] = {
    INCLUDE_PREFIX "atomic_ops.cuh",
    INCLUDE_PREFIX "binary_ops.cuh",
    INCLUDE_PREFIX "cast_op.cuh",
    INCLUDE_PREFIX "config.h",
    INCLUDE_PREFIX "complex.cuh",
    INCLUDE_PREFIX "cute_dequant.cuh",
    INCLUDE_PREFIX "fp16_math.cuh",
    INCLUDE_PREFIX "gemm_sm70.cuh",
    INCLUDE_PREFIX "hadamard.cuh",
    INCLUDE_PREFIX "indexing.cuh",
    INCLUDE_PREFIX "qmm_naive.cuh",
    INCLUDE_PREFIX "qmm_sm80.cuh",
    INCLUDE_PREFIX "qmm_sm90.cuh",
    INCLUDE_PREFIX "scatter_ops.cuh",
    INCLUDE_PREFIX "unary_ops.cuh",
    INCLUDE_PREFIX "ternary_ops.cuh",
    INCLUDE_PREFIX "utils.cuh",
};

#undef INCLUDE_PREFIX

constexpr const char* g_headers[] = {
    jit_source_atomic_ops,
    jit_source_binary_ops,
    jit_source_cast_op,
    jit_source_config,
    jit_source_complex,
    jit_source_cute_dequant,
    jit_source_fp16_math,
    jit_source_gemm_sm70,
    jit_source_hadamard,
    jit_source_indexing,
    jit_source_qmm_naive,
    jit_source_qmm_sm80,
    jit_source_qmm_sm90,
    jit_source_scatter_ops,
    jit_source_unary_ops,
    jit_source_ternary_ops,
    jit_source_utils,
};

void compile(
    Device& device,
    const std::string& module_name,
    const std::string& source,
    const std::vector<std::string>& kernel_names,
    std::string& ptx,
    std::vector<std::pair<std::string, std::string>>& ptx_kernels) {
  // Create the program
  nvrtcProgram prog;
  CHECK_NVRTC_ERROR(nvrtcCreateProgram(
      &prog,
      source.c_str(),
      (module_name + ".cu").c_str(),
      std::size(g_headers),
      g_headers,
      g_include_names));
  std::unique_ptr<nvrtcProgram, void (*)(nvrtcProgram*)> prog_freer(
      &prog,
      [](nvrtcProgram* p) { CHECK_NVRTC_ERROR(nvrtcDestroyProgram(p)); });
  for (const auto& name : kernel_names) {
    CHECK_NVRTC_ERROR(nvrtcAddNameExpression(prog, name.c_str()));
  }

  // Required for compiling CUTLASS code.
  std::vector<const char*> args;
  args.push_back("--device-as-default-execution-space");

  // Target current device.
  bool use_sass = compiler_supports_device_sass(device);
  auto cc = device.compute_capability_major();
  std::string arch_tag = (cc >= 9) ? "a" : "";
  std::string compute = fmt::format(
      "--gpu-architecture={}_{}{}{}",
      use_sass ? "sm" : "compute",
      cc,
      device.compute_capability_minor(),
      arch_tag);
  args.push_back(compute.c_str());
  const auto& includes = include_paths();
  for (const auto& include : includes.args) {
    args.push_back(include.c_str());
  }

  // Compile program.
  nvrtcResult compile_result =
      nvrtcCompileProgram(prog, args.size(), args.data());
  if (compile_result != NVRTC_SUCCESS) {
    size_t log_size;
    CHECK_NVRTC_ERROR(nvrtcGetProgramLogSize(prog, &log_size));
    std::vector<char> log(log_size + 1, 0);
    CHECK_NVRTC_ERROR(nvrtcGetProgramLog(prog, log.data()));
    throw std::runtime_error(
        fmt::format(
            "Failed to compile kernel: {}.{}{}",
            log.data(),
            includes.why.empty() ? "" : " ",
            includes.why));
  }

  // Get mangled names of kernel names.
  for (const auto& name : kernel_names) {
    const char* mangled;
    CHECK_NVRTC_ERROR(nvrtcGetLoweredName(prog, name.c_str(), &mangled));
    ptx_kernels.emplace_back(name, mangled);
  }

  // Get ptx data.
  size_t ptx_size;
  if (use_sass) {
    CHECK_NVRTC_ERROR(nvrtcGetCUBINSize(prog, &ptx_size));
  } else {
    CHECK_NVRTC_ERROR(nvrtcGetPTXSize(prog, &ptx_size));
  }
  ptx.resize(ptx_size);
  if (use_sass) {
    CHECK_NVRTC_ERROR(nvrtcGetCUBIN(prog, ptx.data()));
  } else {
    CHECK_NVRTC_ERROR(nvrtcGetPTX(prog, ptx.data()));
  }
}

} // namespace

bool JitModule::load(
    const std::string& module_name,
    const std::string& ptx,
    const std::vector<std::pair<std::string, std::string>>& ptx_kernels,
    bool from_cache) {
  // Load module.
  char jit_log[4089] = {};
  CUjit_option options[] = {
      CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
  void* values[] = {jit_log, reinterpret_cast<void*>(std::size(jit_log) - 1)};
  CUmodule module;
  CUresult jit_result = cuModuleLoadDataEx(
      &module, ptx.data(), std::size(options), options, values);
  if (jit_result != CUDA_SUCCESS) {
    if (from_cache &&
        (jit_result == CUDA_ERROR_INVALID_IMAGE ||
         jit_result == CUDA_ERROR_INVALID_PTX ||
         jit_result == CUDA_ERROR_UNSUPPORTED_PTX_VERSION ||
         jit_result == CUDA_ERROR_NO_BINARY_FOR_GPU)) {
      return false;
    }
    throw std::runtime_error(
        fmt::format(
            "Failed to load compiled {} kernel: {}.", module_name, jit_log));
  }
  module_.reset(module);

  // Load kernels.
  for (const auto& [name, mangled] : ptx_kernels) {
    CUfunction kernel;
    auto result = cuModuleGetFunction(&kernel, module, mangled.c_str());
    if (from_cache && result == CUDA_ERROR_NOT_FOUND) {
      kernels_.clear();
      module_.reset();
      return false;
    }
    check_cuda_error("cuModuleGetFunction", result);
    kernels_[name] = std::make_tuple(kernel, false, 0);
  }
  return true;
}

JitModule::JitModule(
    Device& device,
    const std::string& module_name,
    const KernelBuilder& builder,
    bool use_disk_cache) {
  // Will hold the actual device executable source code and kernel names
  std::string ptx;
  std::vector<std::pair<std::string, std::string>> ptx_kernels;

  if (use_disk_cache &&
      read_cached_ptx(ptx_cache_dir(), module_name, ptx, ptx_kernels)) {
    if (load(module_name, ptx, ptx_kernels, true)) {
      return;
    }
    ptx_kernels.clear();
  }

  auto [precompiled, source_code, kernel_names] = builder();
  if (precompiled) {
    ptx = std::move(source_code);
    for (auto& name : kernel_names) {
      ptx_kernels.emplace_back(name, name);
    }
  } else {
    compile(device, module_name, source_code, kernel_names, ptx, ptx_kernels);
  }
  load(module_name, ptx, ptx_kernels, false);
  if (use_disk_cache) {
    write_cached_ptx(
        ptx_cache_dir(), module_name, ptx, ptx_kernels, source_code);
  }
}

std::pair<CUfunction, uint32_t> JitModule::get_kernel_and_dims(
    const std::string& kernel_name,
    std::function<void(CUfunction)> configure_kernel) {
  auto it = kernels_.find(kernel_name);
  if (it == kernels_.end()) {
    throw std::runtime_error(
        fmt::format("There is no kernel named {}.", kernel_name));
  }

  // If it is the first time we run this kernel then configure it. Do it only
  // once!
  auto kernel = std::get<0>(it->second);
  if (!std::get<1>(it->second)) {
    if (configure_kernel) {
      configure_kernel(kernel);
    }
    std::get<1>(it->second) = true;
    std::get<2>(it->second) = max_occupancy_block_dim(kernel);
  }

  return {kernel, std::get<2>(it->second)};
}

CUfunction JitModule::get_kernel(
    const std::string& kernel_name,
    std::function<void(CUfunction)> configure_kernel) {
  return get_kernel_and_dims(kernel_name, std::move(configure_kernel)).first;
}

std::string jit_cache_signature(Device& device) {
  static auto signature = [] {
    int major, minor;
    CHECK_NVRTC_ERROR(nvrtcVersion(&major, &minor));
    std::string inputs =
        fmt::format("{}_{}_{}_{}", version(), major, minor, CUDART_VERSION);
    for (const auto* header : g_headers) {
      inputs += header;
    }
    for (const auto& path : include_paths().args) {
      inputs += path;
    }
    return std::hash<std::string>{}(inputs);
  }();
  return fmt::format(
      "sm{}{}_{:x}",
      device.compute_capability_major(),
      device.compute_capability_minor(),
      signature);
}

JitModule& get_jit_module(
    Device& device,
    const std::string& name,
    const KernelBuilder& builder,
    bool use_disk_cache) {
  // The cache are leak intentionally as user code may still be running JIT
  // compiled code after main thread teardown.
  static auto* cache = new std::unordered_map<std::string, JitModule>;
  static auto* mtx = new std::shared_mutex;

  {
    std::shared_lock rlock(*mtx);
    if (auto it = cache->find(name); it != cache->end()) {
      return it->second;
    }
  }

  std::unique_lock wlock(*mtx);
  auto it = cache->find(name);
  if (it == cache->end()) {
    it = cache->try_emplace(name, device, name, builder, use_disk_cache).first;
  }
  return it->second;
}

} // namespace mlx::core::cu
