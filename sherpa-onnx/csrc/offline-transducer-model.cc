// sherpa-onnx/csrc/offline-transducer-model.cc
//
// Copyright (c)  2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-transducer-model.h"

#include <algorithm>
#include <charconv>
#include <stdexcept>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-transducer-decoder.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/session.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

Ort::Value CastIntTensor(Ort::Value tensor,
                         ONNXTensorElementDataType target_type,
                         OrtAllocator *allocator) {
  auto info = tensor.GetTensorTypeAndShapeInfo();
  auto source_type = info.GetElementType();
  auto shape = info.GetShape();
  if (source_type == target_type) {
    return tensor;
  }

  switch (source_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      break;
    default:
      SHERPA_ONNX_LOGE("Expected int32 or int64 source tensor. Given %d",
                       static_cast<int32_t>(source_type));
      SHERPA_ONNX_EXIT(-1);
  }

  size_t n = info.GetElementCount();
  switch (target_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: {
      Ort::Value ans =
          Ort::Value::CreateTensor<int32_t>(allocator, shape.data(), shape.size());
      int32_t *dst = ans.GetTensorMutableData<int32_t>();
      const int64_t *src = tensor.GetTensorData<int64_t>();
      for (size_t i = 0; i != n; ++i) {
        dst[i] = static_cast<int32_t>(src[i]);
      }
      return ans;
    }
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {
      Ort::Value ans =
          Ort::Value::CreateTensor<int64_t>(allocator, shape.data(), shape.size());
      int64_t *dst = ans.GetTensorMutableData<int64_t>();
      const int32_t *src = tensor.GetTensorData<int32_t>();
      for (size_t i = 0; i != n; ++i) {
        dst[i] = src[i];
      }
      return ans;
    }
    default:
      SHERPA_ONNX_LOGE("Expected int32 or int64 target tensor. Given %d",
                       static_cast<int32_t>(target_type));
      SHERPA_ONNX_EXIT(-1);
      return Ort::Value{nullptr};  // unreachable
  }
}

void ValidateIntTensorType(ONNXTensorElementDataType type, const char *name) {
  if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 &&
      type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    throw std::runtime_error(std::string(name) + " should be int32 or int64");
  }
}

void ValidateModelIO(const Ort::Session &session, size_t inputs,
                     size_t min_outputs, const char *name) {
  if (session.GetInputCount() != inputs ||
      session.GetOutputCount() < min_outputs) {
    throw std::runtime_error(std::string("Invalid ") + name +
                             " inputs or outputs for an offline transducer");
  }
}

int32_t ReadPositiveModelMetadata(const Ort::ModelMetadata &metadata,
                                  const char *key) {
  Ort::AllocatorWithDefaultOptions allocator;
  const auto value = LookupCustomModelMetaData(metadata, key, allocator);
  int32_t result = 0;
  const auto* end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, result);
  if (parsed.ec != std::errc{} || parsed.ptr != end || result <= 0) {
    throw std::runtime_error(
        std::string("Missing or invalid offline transducer metadata: ") + key);
  }
  return result;
}

}  // namespace

class OfflineTransducerModel::Impl {
 public:
  explicit Impl(const OfflineModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)),
        allocator_{} {
    encoder_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.transducer.encoder_filename),
        sess_opts_);
    InitEncoder(nullptr, 0);

    decoder_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.transducer.decoder_filename),
        sess_opts_);
    InitDecoder(nullptr, 0);

    joiner_sess_ = std::make_unique<Ort::Session>(
        env_, SHERPA_ONNX_TO_ORT_PATH(config.transducer.joiner_filename),
        sess_opts_);
    InitJoiner(nullptr, 0);
  }

  template <typename Manager>
  Impl(Manager *mgr, const OfflineModelConfig &config)
      : config_(config),
        env_(ORT_LOGGING_LEVEL_ERROR),
        sess_opts_(GetSessionOptions(config)),
        allocator_{} {
    {
      auto buf = ReadFile(mgr, config.transducer.encoder_filename);
      InitEncoder(buf.data(), buf.size());
    }

    {
      auto buf = ReadFile(mgr, config.transducer.decoder_filename);
      InitDecoder(buf.data(), buf.size());
    }

    {
      auto buf = ReadFile(mgr, config.transducer.joiner_filename);
      InitJoiner(buf.data(), buf.size());
    }
  }

  std::pair<Ort::Value, Ort::Value> RunEncoder(Ort::Value features,
                                               Ort::Value features_length) {
    features_length =
        CastIntTensor(std::move(features_length), encoder_input_length_type_,
                      Allocator());
    std::array<Ort::Value, 2> encoder_inputs = {std::move(features),
                                                std::move(features_length)};

    auto encoder_out = encoder_sess_->Run(
        {}, encoder_input_names_ptr_.data(), encoder_inputs.data(),
        encoder_inputs.size(), encoder_output_names_ptr_.data(),
        encoder_output_names_ptr_.size());
    return {std::move(encoder_out[0]),
            CastIntTensor(std::move(encoder_out[1]),
                          ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, Allocator())};
  }

  Ort::Value RunDecoder(Ort::Value decoder_input) {
    decoder_input =
        CastIntTensor(std::move(decoder_input), decoder_input_type_, Allocator());
    auto decoder_out = decoder_sess_->Run(
        {}, decoder_input_names_ptr_.data(), &decoder_input, 1,
        decoder_output_names_ptr_.data(), decoder_output_names_ptr_.size());
    return std::move(decoder_out[0]);
  }

  Ort::Value RunJoiner(Ort::Value encoder_out, Ort::Value decoder_out) {
    const auto input_shape =
        encoder_out.GetTensorTypeAndShapeInfo().GetShape();
    std::array<Ort::Value, 2> joiner_input = {std::move(encoder_out),
                                              std::move(decoder_out)};
    auto logit = joiner_sess_->Run({}, joiner_input_names_ptr_.data(),
                                   joiner_input.data(), joiner_input.size(),
                                   joiner_output_names_ptr_.data(),
                                   joiner_output_names_ptr_.size());

    const auto info = logit[0].GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        shape.size() != 2 || input_shape.empty() ||
        shape[0] != input_shape[0] || shape[1] != vocab_size_) {
      throw std::runtime_error("Offline transducer joiner output does not match decoder vocabulary");
    }
    return std::move(logit[0]);
  }

  int32_t VocabSize() const { return vocab_size_; }
  int32_t ContextSize() const { return context_size_; }
  int32_t SubsamplingFactor() const { return 4; }
  OrtAllocator *Allocator() { return allocator_; }

  Ort::Value BuildDecoderInput(
      const std::vector<OfflineTransducerDecoderResult> &results,
      int32_t end_index) {
    assert(end_index <= results.size());

    int32_t batch_size = end_index;
    int32_t context_size = ContextSize();
    std::array<int64_t, 2> shape{batch_size, context_size};

    Ort::Value decoder_input = Ort::Value::CreateTensor<int64_t>(
        Allocator(), shape.data(), shape.size());
    int64_t *p = decoder_input.GetTensorMutableData<int64_t>();

    for (int32_t i = 0; i != batch_size; ++i) {
      const auto &r = results[i];
      const int64_t *begin = r.tokens.data() + r.tokens.size() - context_size;
      const int64_t *end = r.tokens.data() + r.tokens.size();
      std::copy(begin, end, p);
      p += context_size;
    }

    return decoder_input;
  }

  Ort::Value BuildDecoderInput(const std::vector<Hypothesis> &results,
                               int32_t end_index) {
    assert(end_index <= results.size());

    int32_t batch_size = end_index;
    int32_t context_size = ContextSize();
    std::array<int64_t, 2> shape{batch_size, context_size};

    Ort::Value decoder_input = Ort::Value::CreateTensor<int64_t>(
        Allocator(), shape.data(), shape.size());
    int64_t *p = decoder_input.GetTensorMutableData<int64_t>();

    for (int32_t i = 0; i != batch_size; ++i) {
      const auto &r = results[i];
      const int64_t *begin = r.ys.data() + r.ys.size() - context_size;
      const int64_t *end = r.ys.data() + r.ys.size();
      std::copy(begin, end, p);
      p += context_size;
    }

    return decoder_input;
  }

 private:
  void InitEncoder(void *model_data, size_t model_data_length) {
    if (model_data) {
      encoder_sess_ = std::make_unique<Ort::Session>(
          env_, model_data, model_data_length, sess_opts_);
    } else if (!encoder_sess_) {
      SHERPA_ONNX_LOGE(
          "Please pass model data or initialize the encoder session outside of "
          "this function");
      SHERPA_ONNX_EXIT(-1);
    }

    ValidateModelIO(*encoder_sess_, 2, 2, "encoder");
    GetInputNames(encoder_sess_.get(), &encoder_input_names_,
                  &encoder_input_names_ptr_);

    GetOutputNames(encoder_sess_.get(), &encoder_output_names_,
                   &encoder_output_names_ptr_);

    encoder_input_length_type_ = encoder_sess_->GetInputTypeInfo(1)
                                     .GetTensorTypeAndShapeInfo()
                                     .GetElementType();
    ValidateIntTensorType(encoder_input_length_type_,
        "offline transducer encoder input 1");

    ValidateIntTensorType(
        encoder_sess_->GetOutputTypeInfo(1).GetTensorTypeAndShapeInfo().GetElementType(),
        "offline transducer encoder output 1");

    // get meta data
    Ort::ModelMetadata meta_data = encoder_sess_->GetModelMetadata();
    if (config_.debug) {
      std::ostringstream os;
      os << "---encoder---\n";
      PrintModelMetadata(os, meta_data);
#if __OHOS__
      SHERPA_ONNX_LOGE("%{public}s\n", os.str().c_str());
#else
      SHERPA_ONNX_LOGE("%s\n", os.str().c_str());
#endif
    }
  }

  void InitDecoder(void *model_data, size_t model_data_length) {
    if (model_data) {
      decoder_sess_ = std::make_unique<Ort::Session>(
          env_, model_data, model_data_length, sess_opts_);
    } else if (!decoder_sess_) {
      SHERPA_ONNX_LOGE(
          "Please pass model data or initialize the decoder session outside of "
          "this function");
      SHERPA_ONNX_EXIT(-1);
    }

    ValidateModelIO(*decoder_sess_, 1, 1, "decoder");
    GetInputNames(decoder_sess_.get(), &decoder_input_names_,
                  &decoder_input_names_ptr_);

    GetOutputNames(decoder_sess_.get(), &decoder_output_names_,
                   &decoder_output_names_ptr_);

    decoder_input_type_ = decoder_sess_->GetInputTypeInfo(0)
                              .GetTensorTypeAndShapeInfo()
                              .GetElementType();
    ValidateIntTensorType(decoder_input_type_,
                          "offline transducer decoder input 0");

    // get meta data
    Ort::ModelMetadata meta_data = decoder_sess_->GetModelMetadata();
    if (config_.debug) {
      std::ostringstream os;
      os << "---decoder---\n";
      PrintModelMetadata(os, meta_data);
      SHERPA_ONNX_LOGE("%s\n", os.str().c_str());
    }

    vocab_size_ = ReadPositiveModelMetadata(meta_data, "vocab_size");
    context_size_ = ReadPositiveModelMetadata(meta_data, "context_size");
  }

  void InitJoiner(void *model_data, size_t model_data_length) {
    if (model_data) {
      joiner_sess_ = std::make_unique<Ort::Session>(
          env_, model_data, model_data_length, sess_opts_);
    } else if (!joiner_sess_) {
      SHERPA_ONNX_LOGE(
          "Please pass model data or initialize the joiner session outside of "
          "this function");
      SHERPA_ONNX_EXIT(-1);
    }

    ValidateModelIO(*joiner_sess_, 2, 1, "joiner");
    // #4378 (Siddartha Reddy): check the logits against decoder metadata.
    // Keep TypeInfo alive while reading its borrowed tensor description.
    const auto output = joiner_sess_->GetOutputTypeInfo(0);
    if (output.GetONNXType() != ONNX_TYPE_TENSOR) {
      throw std::runtime_error("Expected a tensor for joiner output 0");
    }
    const auto info = output.GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    // Older ORT versions cannot distinguish a scalar from unknown rank.
    // Unknown dimensions are still checked in RunJoiner.
#if ORT_API_VERSION >= 24
    const bool known_rank = info.HasShape();
#else
    const bool known_rank = !shape.empty();
#endif
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        (known_rank && (shape.size() != 2 ||
                        (shape[1] >= 0 && shape[1] != vocab_size_)))) {
      throw std::runtime_error(
          "Expected float joiner output 0 with shape [N, vocab_size=" +
          std::to_string(vocab_size_) + "]");
    }

    GetInputNames(joiner_sess_.get(), &joiner_input_names_,
                  &joiner_input_names_ptr_);

    GetOutputNames(joiner_sess_.get(), &joiner_output_names_,
                   &joiner_output_names_ptr_);

    // get meta data
    Ort::ModelMetadata meta_data = joiner_sess_->GetModelMetadata();
    if (config_.debug) {
      std::ostringstream os;
      os << "---joiner---\n";
      PrintModelMetadata(os, meta_data);
      SHERPA_ONNX_LOGE("%s\n", os.str().c_str());
    }
  }

 private:
  OfflineModelConfig config_;
  Ort::Env env_;
  Ort::SessionOptions sess_opts_;
  Ort::AllocatorWithDefaultOptions allocator_;

  std::unique_ptr<Ort::Session> encoder_sess_;
  std::unique_ptr<Ort::Session> decoder_sess_;
  std::unique_ptr<Ort::Session> joiner_sess_;

  std::vector<std::string> encoder_input_names_;
  std::vector<const char *> encoder_input_names_ptr_;

  std::vector<std::string> encoder_output_names_;
  std::vector<const char *> encoder_output_names_ptr_;

  std::vector<std::string> decoder_input_names_;
  std::vector<const char *> decoder_input_names_ptr_;

  std::vector<std::string> decoder_output_names_;
  std::vector<const char *> decoder_output_names_ptr_;

  std::vector<std::string> joiner_input_names_;
  std::vector<const char *> joiner_input_names_ptr_;

  std::vector<std::string> joiner_output_names_;
  std::vector<const char *> joiner_output_names_ptr_;

  ONNXTensorElementDataType encoder_input_length_type_ =
      ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  ONNXTensorElementDataType decoder_input_type_ =
      ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;

  int32_t vocab_size_ = 0;    // initialized in InitDecoder
  int32_t context_size_ = 0;  // initialized in InitDecoder
};

OfflineTransducerModel::OfflineTransducerModel(const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
OfflineTransducerModel::OfflineTransducerModel(Manager *mgr,
                                               const OfflineModelConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

OfflineTransducerModel::~OfflineTransducerModel() = default;

std::pair<Ort::Value, Ort::Value> OfflineTransducerModel::RunEncoder(
    Ort::Value features, Ort::Value features_length) {
  return impl_->RunEncoder(std::move(features), std::move(features_length));
}

Ort::Value OfflineTransducerModel::RunDecoder(Ort::Value decoder_input) {
  return impl_->RunDecoder(std::move(decoder_input));
}

Ort::Value OfflineTransducerModel::RunJoiner(Ort::Value encoder_out,
                                             Ort::Value decoder_out) {
  return impl_->RunJoiner(std::move(encoder_out), std::move(decoder_out));
}

int32_t OfflineTransducerModel::VocabSize() const { return impl_->VocabSize(); }

int32_t OfflineTransducerModel::ContextSize() const {
  return impl_->ContextSize();
}

int32_t OfflineTransducerModel::SubsamplingFactor() const {
  return impl_->SubsamplingFactor();
}

OrtAllocator *OfflineTransducerModel::Allocator() const {
  return impl_->Allocator();
}

Ort::Value OfflineTransducerModel::BuildDecoderInput(
    const std::vector<OfflineTransducerDecoderResult> &results,
    int32_t end_index) const {
  return impl_->BuildDecoderInput(results, end_index);
}

Ort::Value OfflineTransducerModel::BuildDecoderInput(
    const std::vector<Hypothesis> &results, int32_t end_index) const {
  return impl_->BuildDecoderInput(results, end_index);
}

#if __ANDROID_API__ >= 9
template OfflineTransducerModel::OfflineTransducerModel(
    AAssetManager *mgr, const OfflineModelConfig &config);
#endif

#if __OHOS__
template OfflineTransducerModel::OfflineTransducerModel(
    NativeResourceManager *mgr, const OfflineModelConfig &config);
#endif

}  // namespace sherpa_onnx
