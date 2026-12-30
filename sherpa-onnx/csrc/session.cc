// sherpa-onnx/csrc/session.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/session.h"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/provider.h"
#include "sherpa-onnx/csrc/text-utils.h"
#if defined(__APPLE__) && (ORT_API_VERSION >= 15) && \
    !defined(SHERPA_ONNX_DISABLE_COREML)
#include "coreml_provider_factory.h"  // NOLINT
#endif

#if __ANDROID_API__ >= 27
#include "nnapi_provider_factory.h"  // NOLINT
#endif

#if defined(_WIN32) && SHERPA_ONNX_ENABLE_DIRECTML == 1
#include "dml_provider_factory.h"  // NOLINT
#endif

#if defined(SHERPA_ONNX_ENABLE_SPACEMIT)
#include "spacemit_ort_env.h"  // NOLINT
#endif

namespace sherpa_onnx {

static void OrtStatusFailure(OrtStatus *status, const char *s) {
  const auto &api = Ort::GetApi();
  const char *msg = api.GetErrorMessage(status);
  SHERPA_ONNX_LOGE(
      "Failed to enable TensorRT : %s."
      "Available providers: %s. Fallback to cuda",
      msg, s);
  api.ReleaseStatus(status);
}

enum class ConfigMode { kLegacy, kSpeaker, kProbe };

// 仅影响缓存资格。真正创建会话时仍按原规则处理整数默认值及透传项。
static bool ValidProviderOption(const std::string &key,
                                const std::string &value) {
  if (value.empty()) return false;
  // ORT 规定透传键最多 1024 字节，值最多 8192 字节。
  constexpr size_t prefix = sizeof("SessionConfig.") - 1;
  if (key.compare(0, prefix, "SessionConfig.") == 0) {
    return key.size() > prefix && key.size() - prefix <= 1024 &&
           value.size() <= 8192;
  }
  if (key == "GraphOptimizationLevel") {
    int32_t n = ToIntOrDefault(value, -1);
    return (n >= 0 && n <= 3) || n == 99;
  }
  if (key == "LogSeverityLevel") {
    int32_t n = ToIntOrDefault(value, -1);
    return n >= 0 && n <= 4;
  }
  if (key == "EnableMemPattern" || key == "EnableCpuMemArena" ||
      key == "DEBUG") {
    int32_t n = ToIntOrDefault(value, -1);
    return n == 0 || n == 1;
  }
  return true;
}

static bool SplitProviderAndConfig(
    const std::string &s, std::string &provider_str,
    std::unordered_map<std::string, std::string> &config, ConfigMode mode) {
  // 只按首个冒号拆分。路径中可能含 Windows 盘符。
  provider_str = Trim(s);
  config.clear();
  auto pos = provider_str.find(':');
  if (pos == std::string::npos) return true;

  std::string config_path = Trim(provider_str.substr(pos + 1));
  provider_str = Trim(provider_str.substr(0, pos));
  const bool probe = mode == ConfigMode::kProbe;
  if (mode != ConfigMode::kLegacy &&
      (config_path.empty() || !FileExists(config_path))) {
    if (probe) return false;
    throw std::runtime_error("Missing or non-regular provider config file");
  }
  if (config_path.empty()) {
    SHERPA_ONNX_LOGE("Provider config path is empty: %s", s.c_str());
    throw std::invalid_argument("Invalid provider config path");
  }
  auto is = OpenInputFile(config_path);
  if (!is.is_open()) {
    if (probe) return false;
    if (mode == ConfigMode::kSpeaker) {
      throw std::runtime_error("Failed to open provider config file");
    }
    SHERPA_ONNX_LOGE("Failed to open provider config file: %s",
                     config_path.c_str());
    throw std::invalid_argument("Invalid provider config path");
  }

  // 每行 key=value，忽略空行和 # 注释。错误行及 DEBUG 诊断不打印配置正文。
  std::string line;
  int32_t line_num = 0;
  bool valid = true;
  while (std::getline(is, line)) {
    ++line_num;
    if (line.find('\0') != std::string::npos) valid = false;
    line = Trim(line);
    if (line.empty() || line[0] == '#') continue;

    auto sep_pos = line.find('=');
    std::string key = Trim(line.substr(0, sep_pos));
    if (sep_pos == std::string::npos || key.empty()) {
      if (!probe) {
        SHERPA_ONNX_LOGE("Ignore invalid provider config line %d in %s",
                         line_num, config_path.c_str());
      }
      valid = false;
      continue;
    }
    std::string value = Trim(line.substr(sep_pos + 1));
    if (!ValidProviderOption(key, value)) valid = false;
    config[std::move(key)] = std::move(value);
  }
  if (is.bad() || !is.eof()) {
    if (mode == ConfigMode::kSpeaker) {
      throw std::runtime_error("Failed to read provider config file");
    }
    return false;
  }
  const auto debug = config.find("DEBUG");
  if (!probe && debug != config.end() && ToIntOrDefault(debug->second, 0) == 1) {
    SHERPA_ONNX_LOGE("Provider string: %s. Config path: %s. Entries: %d",
                     provider_str.c_str(), config_path.c_str(),
                     static_cast<int32_t>(config.size()));
  }
  return valid;
}

bool SpeakerProviderSupported(const std::string &provider) {
#if SHERPA_ONNX_ENABLE_ASCEND_NPU
  // Ascend 走专用工厂，只有未经 Trim 且无配置后缀的名称才会被识别。
  if (ToLowerAscii(provider) == "ascend") return true;
#endif
  std::string name;
  std::unordered_map<std::string, std::string> config;
  if (!SplitProviderAndConfig(provider, name, config, ConfigMode::kProbe)) {
    return false;
  }
  name = ToLowerAscii(name);
  if (name == "cpu") return true;
#if defined(SHERPA_ONNX_ENABLE_SPACEMIT)
  // SpacemiT 由独立初始化函数注册，不依赖 ORT 的静态枚举。
  if (name == "spacemit") return true;
#endif
  const char *ep = nullptr;
  if (name == "cuda") ep = "CUDAExecutionProvider";
#if ORT_API_VERSION >= 12
  if (name == "xnnpack") ep = "XnnpackExecutionProvider";
#endif
#if defined(_WIN32) && SHERPA_ONNX_ENABLE_DIRECTML == 1
  if (name == "directml") ep = "DmlExecutionProvider";
#endif
#if defined(__APPLE__) && (ORT_API_VERSION >= 15) && \
    !defined(SHERPA_ONNX_DISABLE_COREML)
  if (name == "coreml") ep = "CoreMLExecutionProvider";
#endif
#if __ANDROID_API__ >= 27
  if (name == "nnapi") ep = "NnapiExecutionProvider";
#endif
#if ORT_API_VERSION >= 17
  if (name == "openvino") ep = "OpenVINOExecutionProvider";
#endif
  // TRT 仅支持在线模型。未知名称也不能复用默认 CPU 的结果。
  if (!ep) return false;
  const auto providers = Ort::GetAvailableProviders();
  return std::find(providers.begin(), providers.end(), ep) != providers.end();
}

static Ort::SessionOptions ConfigureSessionOptions(
    int32_t num_threads, const std::string &provider_str,
    const ProviderConfig *provider_config,
    const SessionOptionsConfig *session_config,
    std::atomic<bool> *provider_fallback) {
  std::unordered_map<std::string, std::string> config;
  std::string new_provider_str;
  const bool valid = SplitProviderAndConfig(
      provider_str, new_provider_str, config,
      provider_fallback ? ConfigMode::kSpeaker : ConfigMode::kLegacy);

  Provider p = StringToProvider(new_provider_str);
  // 只有原本就请求 CPU，或相应注册函数成功，才未观察到 provider 回退。
  bool accepted = false;
  Ort::SessionOptions sess_opts;
  sess_opts.SetIntraOpNumThreads(num_threads);

  sess_opts.SetInterOpNumThreads(num_threads);

  std::vector<std::string> available_providers = Ort::GetAvailableProviders();
  std::ostringstream os;
  for (const auto &ep : available_providers) {
    os << ep << ", ";
  }

  // Other possible options
  bool has_graph_optimization_level =
      config.find("GraphOptimizationLevel") != config.end();
  if (has_graph_optimization_level) {
    int32_t graph_optimization_level = ToIntOrDefault(
        config["GraphOptimizationLevel"],
        static_cast<int32_t>(GraphOptimizationLevel::ORT_ENABLE_ALL));
    sess_opts.SetGraphOptimizationLevel(
        static_cast<GraphOptimizationLevel>(graph_optimization_level));
    config.erase("GraphOptimizationLevel");
  }

  if (config.find("LogSeverityLevel") != config.end()) {
    int32_t log_severity_level = ToIntOrDefault(
        config["LogSeverityLevel"],
        static_cast<int32_t>(OrtLoggingLevel::ORT_LOGGING_LEVEL_WARNING));
    sess_opts.SetLogSeverityLevel(
        static_cast<OrtLoggingLevel>(log_severity_level));
    config.erase("LogSeverityLevel");
  }

  if (config.find("ProfilingFilePrefix") != config.end()) {
    sess_opts.EnableProfiling(
        SHERPA_ONNX_TO_ORT_PATH(config["ProfilingFilePrefix"]));
    config.erase("ProfilingFilePrefix");
  }

  if (config.find("EnableMemPattern") != config.end()) {
    int32_t enable_mem_pattern =
        ToIntOrDefault(config["EnableMemPattern"], 1);
    if (enable_mem_pattern == 0) {
      sess_opts.DisableMemPattern();
    }
    config.erase("EnableMemPattern");
  } else if (session_config && session_config->enable_mem_pattern == 0) {
    sess_opts.DisableMemPattern();
  }

  if (config.find("EnableCpuMemArena") != config.end()) {
    int32_t enable_cpu_mem_arena =
        ToIntOrDefault(config["EnableCpuMemArena"], 1);
    if (enable_cpu_mem_arena == 0) {
      sess_opts.DisableCpuMemArena();
    }
    config.erase("EnableCpuMemArena");
  }

  // Keys prefixed with "SessionConfig." are forwarded verbatim (prefix
  // stripped) to Ort::SessionOptions::AddConfigEntry, e.g.,
  //   SessionConfig.mlas.disable_kleidiai=1
  // becomes AddConfigEntry("mlas.disable_kleidiai", "1"). This exposes
  // onnxruntime session configuration entries
  // (see onnxruntime_session_options_config_keys.h) without requiring a
  // dedicated sherpa-onnx option for each of them. Only this explicit
  // namespace is forwarded, so provider-specific and other un-prefixed keys
  // retain their current behavior.
  {
    static constexpr const char kSessionConfigPrefix[] = "SessionConfig.";
    static constexpr size_t kSessionConfigPrefixLen =
        sizeof(kSessionConfigPrefix) - 1;
    for (auto it = config.begin(); it != config.end();) {
      if (it->first.compare(0, kSessionConfigPrefixLen, kSessionConfigPrefix) ==
          0) {
        std::string key = it->first.substr(kSessionConfigPrefixLen);
        if (key.empty()) {
          SHERPA_ONNX_LOGE("Ignore empty session config key");
        } else {
          sess_opts.AddConfigEntry(key.c_str(), it->second.c_str());
        }
        it = config.erase(it);
      } else {
        ++it;
      }
    }
  }

  // If you want to speed up initialization, please uncomment the following line
  // sess_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);

  switch (p) {
    case Provider::kCPU:
      accepted = ToLowerAscii(new_provider_str) == "cpu";
      break;
    case Provider::kXnnpack: {
#if ORT_API_VERSION >= 12
      if (std::find(available_providers.begin(), available_providers.end(),
                    "XnnpackExecutionProvider") != available_providers.end()) {
        sess_opts.AppendExecutionProvider("XNNPACK");
        accepted = true;
      } else {
        SHERPA_ONNX_LOGE("Available providers: %s. Fallback to cpu!",
                         os.str().c_str());
      }
#else
      SHERPA_ONNX_LOGE(
          "Does not support xnnpack for onnxruntime: %d. Fallback to cpu!",
          static_cast<int32_t>(ORT_API_VERSION));
#endif
      break;
    }
    case Provider::kTRT: {
      if (provider_config == nullptr) {
        if (provider_fallback) {
          throw std::runtime_error("TensorRT only supports online models");
        }
        SHERPA_ONNX_LOGE(
            "Tensorrt support for Online models only,"
            "Must be extended for offline and others");
        throw std::invalid_argument("TensorRT requires online models");
      }
      auto trt_config = provider_config->trt_config;
      struct TrtPairs {
        const char *op_keys;
        const char *op_values;
      };

      auto device_id = std::to_string(provider_config->device);
      auto trt_max_workspace_size =
          std::to_string(trt_config.trt_max_workspace_size);
      auto trt_max_partition_iterations =
          std::to_string(trt_config.trt_max_partition_iterations);
      auto trt_min_subgraph_size =
          std::to_string(trt_config.trt_min_subgraph_size);
      auto trt_fp16_enable = std::to_string(trt_config.trt_fp16_enable);
      auto trt_detailed_build_log =
          std::to_string(trt_config.trt_detailed_build_log);
      auto trt_engine_cache_enable =
          std::to_string(trt_config.trt_engine_cache_enable);
      auto trt_timing_cache_enable =
          std::to_string(trt_config.trt_timing_cache_enable);
      auto trt_dump_subgraphs = std::to_string(trt_config.trt_dump_subgraphs);
      std::vector<TrtPairs> trt_options = {
          {"device_id", device_id.c_str()},
          {"trt_max_workspace_size", trt_max_workspace_size.c_str()},
          {"trt_max_partition_iterations",
           trt_max_partition_iterations.c_str()},
          {"trt_min_subgraph_size", trt_min_subgraph_size.c_str()},
          {"trt_fp16_enable", trt_fp16_enable.c_str()},
          {"trt_detailed_build_log", trt_detailed_build_log.c_str()},
          {"trt_engine_cache_enable", trt_engine_cache_enable.c_str()},
          {"trt_engine_cache_path", trt_config.trt_engine_cache_path.c_str()},
          {"trt_timing_cache_enable", trt_timing_cache_enable.c_str()},
          {"trt_timing_cache_path", trt_config.trt_timing_cache_path.c_str()},
          {"trt_dump_subgraphs", trt_dump_subgraphs.c_str()}};
      // ToDo : Trt configs
      // "trt_int8_enable"
      // "trt_int8_use_native_calibration_table"

      std::vector<const char *> option_keys, option_values;
      for (const TrtPairs &pair : trt_options) {
        option_keys.emplace_back(pair.op_keys);
        option_values.emplace_back(pair.op_values);
      }

      std::vector<std::string> available_providers =
          Ort::GetAvailableProviders();
      if (std::find(available_providers.begin(), available_providers.end(),
                    "TensorrtExecutionProvider") != available_providers.end()) {
        const auto &api = Ort::GetApi();

        OrtTensorRTProviderOptionsV2 *tensorrt_options = nullptr;
        OrtStatus *statusC =
            api.CreateTensorRTProviderOptions(&tensorrt_options);
        OrtStatus *statusU = api.UpdateTensorRTProviderOptions(
            tensorrt_options, option_keys.data(), option_values.data(),
            option_keys.size());
        sess_opts.AppendExecutionProvider_TensorRT_V2(*tensorrt_options);

        if (statusC) {
          OrtStatusFailure(statusC, os.str().c_str());
        }
        if (statusU) {
          OrtStatusFailure(statusU, os.str().c_str());
        }

        api.ReleaseTensorRTProviderOptions(tensorrt_options);
      }
      // break; is omitted here intentionally so that
      // if TRT not available, CUDA will be used
    }
    case Provider::kCUDA: {
      if (std::find(available_providers.begin(), available_providers.end(),
                    "CUDAExecutionProvider") != available_providers.end()) {
        // The CUDA provider is available, proceed with setting the options
        OrtCUDAProviderOptions options;

        if (provider_config != nullptr) {
          options.device_id = provider_config->device;
          options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearch(
              provider_config->cuda_config.cudnn_conv_algo_search);
        } else {
          options.device_id = 0;
          // Default OrtCudnnConvAlgoSearchExhaustive is extremely slow
          options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
          // set more options on need
        }
        if (session_config != nullptr) {
          options.arena_extend_strategy =
              session_config->cuda_arena_extend_strategy;
          if (session_config->cuda_gpu_mem_limit > 0) {
            options.gpu_mem_limit = static_cast<size_t>(
                session_config->cuda_gpu_mem_limit);
          }
        }
        sess_opts.AppendExecutionProvider_CUDA(options);
        accepted = true;
      } else {
        SHERPA_ONNX_LOGE(
            "Please compile with -DSHERPA_ONNX_ENABLE_GPU=ON. Available "
            "providers: %s. Fallback to cpu!",
            os.str().c_str());
      }
      break;
    }
    case Provider::kDirectML: {
#if defined(_WIN32) && SHERPA_ONNX_ENABLE_DIRECTML == 1
      sess_opts.DisableMemPattern();
      sess_opts.SetExecutionMode(ORT_SEQUENTIAL);
      int32_t device_id = 0;
      OrtStatus *status =
          OrtSessionOptionsAppendExecutionProvider_DML(sess_opts, device_id);
      accepted = status == nullptr;
      if (status) {
        const auto &api = Ort::GetApi();
        const char *msg = api.GetErrorMessage(status);
        SHERPA_ONNX_LOGE("Failed to enable DirectML: %s. Fallback to cpu", msg);
        api.ReleaseStatus(status);
      }
#else
      SHERPA_ONNX_LOGE("DirectML is for Windows only. Fallback to cpu!");
#endif
      break;
    }
    case Provider::kCoreML: {
#if defined(__APPLE__) && (ORT_API_VERSION >= 15) && \
    !defined(SHERPA_ONNX_DISABLE_COREML)
      uint32_t coreml_flags = 0;
      OrtStatus *status = OrtSessionOptionsAppendExecutionProvider_CoreML(
          sess_opts, coreml_flags);
      accepted = status == nullptr;
      if (status) {
        const auto &api = Ort::GetApi();
        SHERPA_ONNX_LOGE(
            "CoreML registration failed: %s. Available providers: %s. "
            "Fallback to cpu",
            api.GetErrorMessage(status), os.str().c_str());
        api.ReleaseStatus(status);
      }
#elif defined(__APPLE__) && TARGET_OS_OSX && defined(SHERPA_ONNX_DISABLE_COREML)
      SHERPA_ONNX_LOGE(
          "CoreML disabled at build time (SHERPA_ONNX_DISABLE_COREML). "
          "Fallback to cpu");
#else
      SHERPA_ONNX_LOGE(
          "CoreML is for Apple only since onnxruntime>=1.15. Fallback to cpu!");
#endif
      break;
    }
    case Provider::kNNAPI: {
#if __ANDROID_API__ >= 27
      SHERPA_ONNX_LOGE("Current API level %d ", (int32_t)__ANDROID_API__);

      // Please see
      // https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider.html#usage
      // to enable different flags
      uint32_t nnapi_flags = 0;
      // nnapi_flags |= NNAPI_FLAG_USE_FP16;
      // nnapi_flags |= NNAPI_FLAG_CPU_DISABLED;
      OrtStatus *status = OrtSessionOptionsAppendExecutionProvider_Nnapi(
          sess_opts, nnapi_flags);

      if (status) {
        const auto &api = Ort::GetApi();
        const char *msg = api.GetErrorMessage(status);
        SHERPA_ONNX_LOGE(
            "Failed to enable NNAPI: %s. Available providers: %s. Fallback to "
            "cpu",
            msg, os.str().c_str());
        api.ReleaseStatus(status);
      } else {
        accepted = true;
        SHERPA_ONNX_LOGE("Use nnapi");
      }
#elif defined(__ANDROID_API__)
      SHERPA_ONNX_LOGE(
          "Android NNAPI requires API level >= 27. Current API level %d "
          "Fallback to cpu!",
          (int32_t)__ANDROID_API__);
#else
      SHERPA_ONNX_LOGE("NNAPI is for Android only. Fallback to cpu");
#endif
      break;
    }
    case Provider::kSpacemiT: {
#if defined(SHERPA_ONNX_ENABLE_SPACEMIT)
      SHERPA_ONNX_LOGE("Use SpacemiT Execution Provider");
      // when using SpacemiT Execution Provider, set intra_op_num_threads and
      // inter_op_num_threads to 1 can improve performance.
      // all ops run on ep, no need to create multiple threads in onnxruntime.
      // ep will create SPACEMIT_EP_INTRA_THREAD_NUM threads as intra threads.
      std::unordered_map<std::string, std::string> provider_options(config);
      SHERPA_ONNX_LOGE("Set IntraOpNumThreads to 1");
      sess_opts.SetIntraOpNumThreads(1);
      SHERPA_ONNX_LOGE("Set InterOpNumThreads to 1");
      sess_opts.SetInterOpNumThreads(1);

      if (provider_options.find("SPACEMIT_EP_INTRA_THREAD_NUM") ==
          provider_options.end()) {
        SHERPA_ONNX_LOGE("Set SPACEMIT_EP_INTRA_THREAD_NUM to %d", num_threads);
        provider_options.emplace("SPACEMIT_EP_INTRA_THREAD_NUM",
                                 std::to_string(num_threads));
      }
      OrtStatus *sts =
          Ort::SessionOptionsSpaceMITEnvInit(sess_opts, provider_options);
      accepted = sts == nullptr;
      if (sts) {
        const auto &api = Ort::GetApi();
        if (provider_str.find(':') != std::string::npos) {
          SHERPA_ONNX_LOGE(
              "Failed to enable SpacemiT Execution Provider (ORT error %d). "
              "Fallback to cpu",
              static_cast<int>(api.GetErrorCode(sts)));
        } else {
          SHERPA_ONNX_LOGE(
              "Failed to enable SpacemiT Execution Provider: %s. Fallback to cpu",
              api.GetErrorMessage(sts));
        }
        api.ReleaseStatus(sts);
      }
#else
      SHERPA_ONNX_LOGE(
          "SpacemiT Execution Provider is for SpacemiT AI-CPUs only. Fallback "
          "to cpu!");
#endif
      break;
    }
    case Provider::kOpenVINO: {
#if ORT_API_VERSION >= 17
      if (std::find(available_providers.begin(), available_providers.end(),
                    "OpenVINOExecutionProvider") == available_providers.end()) {
        SHERPA_ONNX_LOGE(
            "OpenVINOExecutionProvider is not available. Install an "
            "OpenVINO-enabled ONNX Runtime. Available providers: %s. "
            "Fallback to cpu!",
            os.str().c_str());
        break;
      }

      std::unordered_map<std::string, std::string> provider_options(config);
      provider_options.erase("DEBUG");
      if (provider_options.find("device_type") == provider_options.end()) {
        provider_options.emplace("device_type", "NPU");
      }

      std::vector<const char *> option_keys;
      std::vector<const char *> option_values;
      option_keys.reserve(provider_options.size());
      option_values.reserve(provider_options.size());
      for (const auto &kv : provider_options) {
        option_keys.push_back(kv.first.c_str());
        option_values.push_back(kv.second.c_str());
      }

      const auto &api = Ort::GetApi();
      OrtStatus *status = api.SessionOptionsAppendExecutionProvider_OpenVINO_V2(
          sess_opts, option_keys.data(), option_values.data(),
          option_keys.size());
      accepted = status == nullptr;
      if (status) {
        if (provider_str.find(':') != std::string::npos) {
          SHERPA_ONNX_LOGE(
              "Failed to enable OpenVINO Execution Provider (ORT error %d). "
              "Available providers: %s. Fallback to cpu",
              static_cast<int>(api.GetErrorCode(status)), os.str().c_str());
        } else {
          SHERPA_ONNX_LOGE(
              "Failed to enable OpenVINO Execution Provider: %s. Available "
              "providers: %s. Fallback to cpu",
              api.GetErrorMessage(status), os.str().c_str());
        }
        api.ReleaseStatus(status);
      } else if (!has_graph_optimization_level) {
        // OpenVINO performs its own graph optimizations and recommends
        // receiving the original ONNX graph. Only disable ORT optimizations
        // after successfully enabling OpenVINO so that a CPU fallback keeps
        // its normal optimization level. Users can override this in the
        // config file.
        sess_opts.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_DISABLE_ALL);
      }
#else
      SHERPA_ONNX_LOGE(
          "OpenVINO requires ONNX Runtime 1.17 or newer. Current API version: "
          "%d. Fallback to cpu!",
          static_cast<int32_t>(ORT_API_VERSION));
#endif
      break;
    }
  }
  if (provider_fallback && (!accepted || !valid)) {
    provider_fallback->store(true);
  }
  return sess_opts;
}

Ort::SessionOptions GetSpeakerSessionOptions(
    int32_t num_threads, const std::string &provider,
    std::atomic<bool> *provider_fallback) try {
  return ConfigureSessionOptions(num_threads, provider, nullptr, nullptr,
                                 provider_fallback);
} catch (const Ort::Exception &e) {
  if (provider.find(':') == std::string::npos) throw;
  // 透传键值可能出现在 ORT 异常正文中。保留错误码，仍让调用方按失败处理。
  throw std::runtime_error(
      "Failed to configure speaker session (ORT error " +
      std::to_string(static_cast<int>(e.GetOrtErrorCode())) + ")");
}

Ort::SessionOptions GetSessionOptionsImpl(
    int32_t num_threads, const std::string &provider_str,
    const ProviderConfig *provider_config,
    const SessionOptionsConfig *session_config) {
  return ConfigureSessionOptions(num_threads, provider_str, provider_config,
                                 session_config, nullptr);
}

Ort::SessionOptions GetSessionOptions(const OnlineModelConfig &config) {
  return GetSessionOptionsImpl(config.num_threads,
                               config.provider_config.provider,
                               &config.provider_config);
}

Ort::SessionOptions GetSessionOptions(const OnlineModelConfig &config,
                                      const std::string &model_type) {
  /*
    Transducer models : Only encoder will run with tensorrt,
                        decoder and joiner will run with cuda
  */
  if (config.provider_config.provider == "trt" &&
      (model_type == "decoder" || model_type == "joiner")) {
    return GetSessionOptionsImpl(config.num_threads, "cuda",
                                 &config.provider_config);
  }

  // The transducer decoder and joiner are tiny, latency-sensitive graphs.
  // Keep them on CPU for OpenVINO: the encoder contains nearly all of the
  // compute and is the graph that benefits from NPU acceleration.
  std::string provider_name = config.provider_config.provider.substr(
      0, config.provider_config.provider.find(':'));
  if (ToLowerAscii(provider_name) == "openvino" &&
      (model_type == "decoder" || model_type == "joiner")) {
    return GetSessionOptionsImpl(config.num_threads, "cpu",
                                 &config.provider_config);
  }
  return GetSessionOptionsImpl(config.num_threads,
                               config.provider_config.provider,
                               &config.provider_config);
}

Ort::SessionOptions GetSessionOptions(const OfflineLMConfig &config) {
  return GetSessionOptionsImpl(config.lm_num_threads, config.lm_provider);
}

Ort::SessionOptions GetSessionOptions(const OnlineLMConfig &config) {
  return GetSessionOptionsImpl(config.lm_num_threads, config.lm_provider);
}

Ort::SessionOptions GetSessionOptions(int32_t num_threads,
                                      const std::string &provider_str) {
  return GetSessionOptionsImpl(num_threads, provider_str);
}

}  // namespace sherpa_onnx
