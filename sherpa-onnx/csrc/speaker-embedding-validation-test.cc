// Minimal regression adapted from the 2026-12-24 B1_tensor synthetic fixture.
// Exercise the production template with real ORT tensors, without model files.
#include "sherpa-onnx/csrc/speaker-embedding-extractor-general-impl.h"

#include <array>
#include <limits>
#include <string>

#include "gtest/gtest.h"

namespace sherpa_onnx {
namespace {

class TensorModel {
 public:
  explicit TensorModel(const SpeakerEmbeddingExtractorConfig &config)
      : fault_(config.model) {
    metadata_.output_dim = fault_ == "dim0" ? 0 : 3;
    metadata_.sample_rate = 16000;
    metadata_.normalize_samples = 0;
    metadata_.feature_normalize_type = "global-mean";
  }

  const SpeakerEmbeddingExtractorModelMetaData &GetMetaData() const {
    return metadata_;
  }

  Ort::Value Compute(Ort::Value x) const {
    const auto input_shape = x.GetTensorTypeAndShapeInfo().GetShape();
    const int64_t rows = input_shape.at(0);
    EXPECT_EQ(input_shape.size(), 3u);
    EXPECT_EQ(input_shape.at(2), 80);
    if (fault_ == "null") return Ort::Value(nullptr);
    if (fault_ == "throw") throw std::runtime_error("speaker embedding failure");
    if (fault_ == "sequence") {
      std::vector<Ort::Value> values;
      values.push_back(std::move(x));
      return Ort::Value::CreateSequence(values);
    }
    std::vector<int64_t> shape{rows, 3};
    if (fault_ == "scalar") shape = {};
    if (fault_ == "rank1") shape = {3};
    if (fault_ == "rank3") shape = {rows, 3, 2};
    if (fault_ == "few") shape = {rows - 1, 3};
    if (fault_ == "many") shape = {rows + 1, 3};
    if (fault_ == "zero") shape = {rows, 0};
    if (fault_ == "wide") shape = {rows, 4};
    if (fault_ == "narrow") shape = {rows, 2};
    Ort::AllocatorWithDefaultOptions allocator;
    if (fault_ == "dtype") {
      return Ort::Value::CreateTensor<int64_t>(allocator, shape.data(),
                                               shape.size());
    }
    auto result =
        Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());
    auto *data = result.GetTensorMutableData<float>();
    const auto count = result.GetTensorTypeAndShapeInfo().GetElementCount();
    for (size_t i = 0; i != count; ++i) data[i] = i + 1;
    if (fault_ == "nan" && count) {
      data[0] = std::numeric_limits<float>::quiet_NaN();
    }
    return result;
  }

 private:
  std::string fault_;
  SpeakerEmbeddingExtractorModelMetaData metadata_;
};

TEST(SpeakerEmbeddingValidation, TensorContractSingleBatchAndProfiling) {
  for (const auto *fault : {"ok", "nan", "scalar", "rank1", "rank3", "few",
                            "many", "zero", "wide", "narrow", "dim0", "dtype",
                            "null", "sequence", "throw"}) {
    for (bool batch : {false, true}) {
      for (bool profiling : {false, true}) {
        SCOPED_TRACE(std::string(fault) + (batch ? " batch" : " single") +
                     (profiling ? " profiling" : ""));
        SpeakerEmbeddingExtractorConfig config;
        config.model = fault;
        SpeakerEmbeddingExtractorGeneralImplTpl<TensorModel> extractor(config);
        auto a = extractor.CreateStream(), b = extractor.CreateStream();
        std::array<float, 640> samples{};
        for (auto *stream : {a.get(), b.get()}) {
          stream->AcceptWaveform(16000, samples.data(), samples.size());
          stream->InputFinished();
          ASSERT_TRUE(extractor.IsReady(stream));
        }
        auto compute = [&]() {
          if (batch) {
            std::vector<SpeakerEmbeddingExtractorProfilingInfo> profiles;
            SpeakerEmbeddingExtractorBatchProfilingInfo profile;
            const std::vector<OnlineStream *> streams{a.get(), b.get()};
            auto result = profiling
                ? extractor.ComputeBatchWithProfiling(streams, &profiles,
                                                       &profile)
                : extractor.ComputeBatch(streams);
            EXPECT_EQ(result.size(), 2u);
            EXPECT_EQ(result.at(1), (std::vector<float>{4, 5, 6}));
            if (profiling) EXPECT_EQ(profiles.size(), 2u);
            return result.at(0);
          }
          SpeakerEmbeddingExtractorProfilingInfo profile;
          return profiling ? extractor.ComputeWithProfiling(a.get(), &profile)
                           : extractor.Compute(a.get());
        };
        if (std::string(fault) == "ok" || std::string(fault) == "nan") {
          const auto result = compute();
          ASSERT_EQ(result.size(), 3u);
          EXPECT_EQ(result[2], 3);
          if (std::string(fault) == "nan") EXPECT_TRUE(std::isnan(result[0]));
          else EXPECT_EQ(result[0], 1);
        } else {
          EXPECT_THROW(compute(), std::runtime_error);
        }
      }
    }
  }
}

TEST(SpeakerEmbeddingValidation, EmptyBatchAndEmptyStream) {
  SpeakerEmbeddingExtractorConfig config;
  config.model = "ok";
  SpeakerEmbeddingExtractorGeneralImplTpl<TensorModel> extractor(config);
  EXPECT_TRUE(extractor.ComputeBatch({}).empty());
  auto stream = extractor.CreateStream();
  stream->InputFinished();
  EXPECT_FALSE(extractor.IsReady(stream.get()));
  EXPECT_TRUE(extractor.Compute(stream.get()).empty());
  EXPECT_THROW(extractor.ComputeBatch({stream.get()}), std::runtime_error);
}

}  // namespace
}  // namespace sherpa_onnx
