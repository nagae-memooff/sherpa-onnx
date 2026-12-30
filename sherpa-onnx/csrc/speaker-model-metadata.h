// sherpa-onnx/csrc/speaker-model-metadata.h
#ifndef SHERPA_ONNX_CSRC_SPEAKER_MODEL_METADATA_H_
#define SHERPA_ONNX_CSRC_SPEAKER_MODEL_METADATA_H_

#include <cstdint>
#include <stdexcept>
#include <string>

#include "sherpa-onnx/csrc/onnx-utils.h"

namespace sherpa_onnx {

// 分段和声纹模型可能被误配。读取失败时交由已有 C API 返回错误，
// 不使用缺少字段时会退出进程的通用元数据宏。
class SpeakerModelMetadata {
 public:
  explicit SpeakerModelMetadata(const Ort::ModelMetadata &data) : data_(data) {}

  std::string Optional(const char *key, const char *fallback) {
    auto value = LookupCustomModelMetaData(data_, key, allocator_);
    return value.empty() ? fallback : value;
  }

  std::string Required(const char *key) {
    auto value = Optional(key, "");
    if (value.empty()) {
      throw std::invalid_argument(std::string("Missing speaker metadata: ") + key);
    }
    return value;
  }

  int32_t Integer(const char *key, int32_t minimum = 1) {
    auto value = Required(key);
    size_t end = 0;
    const int n = std::stoi(value, &end);
    if (end != value.size() || n < minimum) {
      throw std::invalid_argument(std::string("Invalid speaker metadata: ") + key);
    }
    return n;
  }

 private:
  const Ort::ModelMetadata &data_;
  Ort::AllocatorWithDefaultOptions allocator_;
};

}  // namespace sherpa_onnx
#endif  // SHERPA_ONNX_CSRC_SPEAKER_MODEL_METADATA_H_
