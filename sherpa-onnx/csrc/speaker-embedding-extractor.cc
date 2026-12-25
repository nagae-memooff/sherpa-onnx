// sherpa-onnx/csrc/speaker-embedding-extractor.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/speaker-embedding-extractor.h"

#include <memory>
#include <stdexcept>
#include <string>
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
#include "sherpa-onnx/csrc/speaker-embedding-extractor-impl.h"

namespace sherpa_onnx {

void SpeakerEmbeddingExtractorConfig::Register(ParseOptions *po) {
  po->Register("model", &model, "Path to the speaker embedding model.");
  po->Register("num-threads", &num_threads,
               "Number of threads to run the neural network");

  po->Register("debug", &debug,
               "true to print model information while loading it.");

  po->Register("provider", &provider,
               "Specify a provider to use: cpu, cuda, coreml, ascend");

  po->Register("device", &device,
               "Accelerator device index for the Ascend provider");
}

bool SpeakerEmbeddingExtractorConfig::Validate() const {
  if (device < 0) {
    SHERPA_ONNX_LOGE("device should be >= 0. Given %d", device);
    return false;
  }

  if (model.empty()) {
    SHERPA_ONNX_LOGE("Please provide a speaker embedding extractor model");
    return false;
  }

  if (!FileExists(model)) {
    SHERPA_ONNX_LOGE("speaker embedding extractor model: '%s' does not exist",
                     model.c_str());
    return false;
  }

  return true;
}

std::string SpeakerEmbeddingExtractorConfig::ToString() const {
  std::ostringstream os;

  os << "SpeakerEmbeddingExtractorConfig(";
  os << "model=\"" << model << "\", ";
  os << "num_threads=" << num_threads << ", ";
  os << "debug=" << (debug ? "True" : "False") << ", ";
  os << "provider=\"" << provider << "\", ";
  os << "device=" << device << ")";

  return os.str();
}

SpeakerEmbeddingExtractor::SpeakerEmbeddingExtractor(
    const SpeakerEmbeddingExtractorConfig &config)
    : impl_(SpeakerEmbeddingExtractorImpl::Create(config)) {
  if (!impl_) {
    throw std::runtime_error("Failed to create SpeakerEmbeddingExtractor");
  }
}

template <typename Manager>
SpeakerEmbeddingExtractor::SpeakerEmbeddingExtractor(
    Manager *mgr, const SpeakerEmbeddingExtractorConfig &config)
    : impl_(SpeakerEmbeddingExtractorImpl::Create(mgr, config)) {
  if (!impl_) {
    throw std::runtime_error("Failed to create SpeakerEmbeddingExtractor");
  }
}

SpeakerEmbeddingExtractor::~SpeakerEmbeddingExtractor() = default;

int32_t SpeakerEmbeddingExtractor::Dim() const { return impl_->Dim(); }

std::unique_ptr<OnlineStream> SpeakerEmbeddingExtractor::CreateStream() const {
  return impl_->CreateStream();
}

bool SpeakerEmbeddingExtractor::IsReady(OnlineStream *s) const {
  return impl_->IsReady(s);
}

int32_t SpeakerEmbeddingExtractor::NumFramesForSamples(
    int64_t num_samples) const {
  return impl_->NumFramesForSamples(num_samples);
}

std::vector<float> SpeakerEmbeddingExtractor::Compute(OnlineStream *s) const {
  return impl_->Compute(s);
}

std::vector<float> SpeakerEmbeddingExtractor::ComputeWithProfiling(
    OnlineStream *s,
    SpeakerEmbeddingExtractorProfilingInfo *profiling) const {
  return impl_->ComputeWithProfiling(s, profiling);
}

std::vector<std::vector<float>> SpeakerEmbeddingExtractor::ComputeBatch(
    const std::vector<OnlineStream *> &streams) const {
  return impl_->ComputeBatch(streams);
}

std::vector<std::vector<float>>
SpeakerEmbeddingExtractor::ComputeBatchWithProfiling(
    const std::vector<OnlineStream *> &streams,
    std::vector<SpeakerEmbeddingExtractorProfilingInfo> *stream_profiling,
    SpeakerEmbeddingExtractorBatchProfilingInfo *batch_profiling) const {
  return impl_->ComputeBatchWithProfiling(streams, stream_profiling,
                                          batch_profiling);
}

#if __ANDROID_API__ >= 9
template SpeakerEmbeddingExtractor::SpeakerEmbeddingExtractor(
    AAssetManager *mgr, const SpeakerEmbeddingExtractorConfig &config);
#endif

#if __OHOS__
template SpeakerEmbeddingExtractor::SpeakerEmbeddingExtractor(
    NativeResourceManager *mgr, const SpeakerEmbeddingExtractorConfig &config);
#endif

}  // namespace sherpa_onnx
