// sherpa-onnx/csrc/speaker-embedding-extractor.h
//
// Copyright (c)  2024  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_SPEAKER_EMBEDDING_EXTRACTOR_H_
#define SHERPA_ONNX_CSRC_SPEAKER_EMBEDDING_EXTRACTOR_H_

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/online-stream.h"
#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

struct SpeakerEmbeddingExtractorConfig {
  std::string model;
  int32_t num_threads = 1;
  bool debug = false;
  std::string provider = "cpu";
  int32_t device = 0;

  // 仅在内部构造时传递。生命周期由持有模型的 C 句柄管理，配置副本不拥有它。
  std::atomic<bool> *provider_fallback = nullptr;

  SpeakerEmbeddingExtractorConfig() = default;
  SpeakerEmbeddingExtractorConfig(const std::string &model, int32_t num_threads,
                                  bool debug, const std::string &provider)
      : model(model),
        num_threads(num_threads),
        debug(debug),
        provider(provider) {}

  void Register(ParseOptions *po);
  bool Validate() const;
  std::string ToString() const;
};

struct SpeakerEmbeddingExtractorProfilingInfo {
  int32_t num_frames = 0;
  int32_t feature_dim = 0;
  double get_frames_seconds = 0;
  double normalize_seconds = 0;
  double prepare_tensor_seconds = 0;
  double inference_seconds = 0;
  double output_copy_seconds = 0;
};

struct SpeakerEmbeddingExtractorBatchProfilingInfo {
  int32_t batch_size = 0;
  double prepare_tensor_seconds = 0;
  double inference_seconds = 0;
  double output_copy_seconds = 0;
};

class SpeakerEmbeddingExtractorImpl;

class SpeakerEmbeddingExtractor {
 public:
  explicit SpeakerEmbeddingExtractor(
      const SpeakerEmbeddingExtractorConfig &config);

  template <typename Manager>
  SpeakerEmbeddingExtractor(Manager *mgr,
                            const SpeakerEmbeddingExtractorConfig &config);

  ~SpeakerEmbeddingExtractor();

  // Return the dimension of the embedding
  int32_t Dim() const;

  // Create a stream to accept audio samples and compute features
  std::unique_ptr<OnlineStream> CreateStream() const;

  // Return true if there are feature frames in OnlineStream that
  // can be used to compute embeddings.
  bool IsReady(OnlineStream *s) const;

  int32_t NumFramesForSamples(int64_t num_samples) const;

  // Compute the speaker embedding from the available unprocessed features
  // of the given stream
  //
  // You have to ensure IsReady(s) returns true before you call this method.
  std::vector<float> Compute(OnlineStream *s) const;

  std::vector<float> ComputeWithProfiling(
      OnlineStream *s, SpeakerEmbeddingExtractorProfilingInfo *profiling) const;

  std::vector<std::vector<float>> ComputeBatch(
      const std::vector<OnlineStream *> &streams) const;

  std::vector<std::vector<float>> ComputeBatchWithProfiling(
      const std::vector<OnlineStream *> &streams,
      std::vector<SpeakerEmbeddingExtractorProfilingInfo> *stream_profiling,
      SpeakerEmbeddingExtractorBatchProfilingInfo *batch_profiling) const;

 private:
  std::unique_ptr<SpeakerEmbeddingExtractorImpl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_SPEAKER_EMBEDDING_EXTRACTOR_H_
