#include "sherpa-onnx/csrc/qwen3-compression.h"
// sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl-test.cc
//
// Copyright (c)  2026  fra-shipper

#include "sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl.h"

#include <array>
#include <cstring>
#include <future>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/onnx-utils.h"
#include "sherpa-onnx/csrc/qwen3-repetition.h"

namespace sherpa_onnx {

TEST(Qwen3StopTokens, PerStreamIsolation) {
  OfflineStream legacy, dual;
  dual.SetOption("qwen3_endoftext_as_eos", "1");
  auto check = [](const OfflineStream &s, bool enabled) {
    Qwen3StopTokens stop(s, 45, 43, 43);
    return stop.RetryFirst(45) && !stop.RetryFirst(43) && stop.IsEos(45) &&
           stop.IsEos(43) == enabled && stop.IsUnexpected(43) != enabled &&
           !stop.IsUnexpected(45) && !stop.IsEos(7);
  };
  EXPECT_TRUE(check(legacy, false));
  EXPECT_TRUE(check(dual, true));
  auto task = std::async(std::launch::async, [&] {
    for (int i = 0; i != 1000; ++i) {
      if (!check(dual, true)) return false;
    }
    return true;
  });
  for (int i = 0; i != 1000; ++i) ASSERT_TRUE(check(legacy, false));
  EXPECT_TRUE(task.get());
  dual.SetOption("qwen3_endoftext_as_eos", "0");
  EXPECT_TRUE(check(dual, false));
  legacy.SetOption("qwen3_endoftext_as_eos", "2");
  EXPECT_TRUE(check(legacy, false));
}

TEST(Qwen3StopTokens, OnlyRecognizedEndMarkersTerminateNormally) {
  OfflineStream stream;
  stream.SetOption("qwen3_endoftext_as_eos", "1");
  Qwen3StopTokens distinct(stream, 45, 40, 43);
  EXPECT_TRUE(distinct.IsUnexpected(40));
  EXPECT_FALSE(distinct.IsEos(40));
  EXPECT_TRUE(distinct.IsEos(43));
  EXPECT_FALSE(distinct.IsUnexpected(43));
  Qwen3StopTokens missing(stream, 45, 43, -1);
  EXPECT_TRUE(missing.IsUnexpected(43));
  EXPECT_FALSE(missing.IsEos(43));
  EXPECT_FALSE(missing.IsEos(-1));
  EXPECT_FALSE(missing.IsUnexpected(-1));
  Qwen3StopTokens invalid(stream, -1, -1, -1);
  EXPECT_FALSE(invalid.IsEos(-1));
  EXPECT_FALSE(invalid.RetryFirst(-1));
}

// Regression test for https://github.com/k2-fsa/sherpa-onnx/issues/3509
//
// When every frame of audio_features is silence, TrimAudioFeatures() must
// report that via |all_silent| so that GenerateText() can short-circuit to
// an empty result before any hotwords/language prompt tokens are built.
// Previously the all-silent case was indistinguishable from "nothing needed
// trimming", so decoding proceeded and the hotwords/language prompt could
// bias the LLM decoder into hallucinating text for silent audio.
TEST(TrimAudioFeatures, AllSilentSetsFlag) {
  Ort::AllocatorWithDefaultOptions allocator;

  constexpr int32_t kFrames = 5;
  constexpr int32_t kDim = 4;
  std::array<int64_t, 3> shape{1, kFrames, kDim};
  Ort::Value audio_features =
      Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());

  float *p = audio_features.GetTensorMutableData<float>();
  std::memset(p, 0, sizeof(float) * kFrames * kDim);

  bool all_silent = false;
  Ort::Value trimmed =
      TrimAudioFeatures(std::move(audio_features), allocator, &all_silent);

  EXPECT_TRUE(all_silent);

  auto trimmed_shape = trimmed.GetTensorTypeAndShapeInfo().GetShape();
  ASSERT_EQ(trimmed_shape.size(), 3u);
  EXPECT_EQ(trimmed_shape[1], kFrames);
}

TEST(TrimAudioFeatures, TrailingSilenceIsTrimmedAndFlagStaysFalse) {
  Ort::AllocatorWithDefaultOptions allocator;

  constexpr int32_t kFrames = 5;
  constexpr int32_t kValidFrames = 3;
  constexpr int32_t kDim = 4;
  std::array<int64_t, 3> shape{1, kFrames, kDim};
  Ort::Value audio_features =
      Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());

  float *p = audio_features.GetTensorMutableData<float>();
  std::memset(p, 0, sizeof(float) * kFrames * kDim);
  for (int32_t a = 0; a < kValidFrames; ++a) {
    p[a * kDim] = 1.0f;
  }

  bool all_silent = false;
  Ort::Value trimmed =
      TrimAudioFeatures(std::move(audio_features), allocator, &all_silent);

  EXPECT_FALSE(all_silent);

  auto trimmed_shape = trimmed.GetTensorTypeAndShapeInfo().GetShape();
  ASSERT_EQ(trimmed_shape.size(), 3u);
  EXPECT_EQ(trimmed_shape[1], kValidFrames);
}

TEST(TrimAudioFeatures, NoTrailingSilenceFlagStaysFalse) {
  Ort::AllocatorWithDefaultOptions allocator;

  constexpr int32_t kFrames = 3;
  constexpr int32_t kDim = 4;
  std::array<int64_t, 3> shape{1, kFrames, kDim};
  Ort::Value audio_features =
      Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());

  float *p = audio_features.GetTensorMutableData<float>();
  for (int32_t i = 0; i < kFrames * kDim; ++i) {
    p[i] = 1.0f;
  }

  bool all_silent = false;
  Ort::Value trimmed =
      TrimAudioFeatures(std::move(audio_features), allocator, &all_silent);

  EXPECT_FALSE(all_silent);

  auto trimmed_shape = trimmed.GetTensorTypeAndShapeInfo().GetShape();
  ASSERT_EQ(trimmed_shape.size(), 3u);
  EXPECT_EQ(trimmed_shape[1], kFrames);
}

}  // namespace sherpa_onnx


namespace sherpa_onnx {
TEST(QwenPeriodicRepetition, PhrasePeriodsAndThresholdBoundaries) {
  for (int period : {1, 4, 5, 7, 17, 32}) {
    const int span = std::max(8, (64 + period - 1) / period) * period;
    std::vector<int64_t> ids = {90001, 90002, 90003};
    for (int i = 0; i < span - 1; ++i) ids.push_back(100 + i % period);
    EXPECT_EQ(FindQwen3PeriodicRepetition(ids).period, 0);
    ids.push_back(100 + (span - 1) % period);
    auto hit = FindQwen3PeriodicRepetition(ids);
    EXPECT_EQ(hit.period, period);
    EXPECT_EQ(hit.span, span);
  }
}

TEST(QwenPeriodicRepetition, FiniteRepeatedPhrasesAndInterruptedCycles) {
  std::vector<int64_t> ids;
  // 自然强调、口吃和歌词中少量重复不应触发新增规则。
  for (int repeat = 0; repeat < 7; ++repeat) {
    for (int token = 0; token < 17; ++token) ids.push_back(token);
  }
  EXPECT_EQ(FindQwen3PeriodicRepetition(ids).period, 0);
  for (int token = 0; token < 17; ++token) ids.push_back(token);
  ids[ids.size()-20] = 999;
  EXPECT_EQ(FindQwen3PeriodicRepetition(ids).period, 0);
  EXPECT_EQ(FindQwen3PeriodicRepetition({}).period, 0);
}
}  // namespace sherpa_onnx

namespace sherpa_onnx {
TEST(Qwen3Compression, ZlibReferenceAndTailPreservation) {
  EXPECT_DOUBLE_EQ(Qwen3TextCompressionRatio(""), 0);
  EXPECT_NEAR(Qwen3TextCompressionRatio(std::string(1000, 'a')), 1000.0 / 17, 1e-9);
  std::vector<int64_t> ids{99, 98};
  for (int i = 0; i < 20; ++i) { ids.push_back(3); ids.push_back(4); }
  auto folded = CollapseQwen3RepeatedTail(&ids);
  EXPECT_EQ(folded.period, 2);
  EXPECT_EQ(ids, (std::vector<int64_t>{99, 98, 3, 4}));
  const auto original = ids;
  EXPECT_EQ(CollapseQwen3RepeatedTail(&ids).span, 0);
  EXPECT_EQ(ids, original);
  Qwen3CompressionConfig config;
  EXPECT_TRUE(config.Valid());
  config.threshold = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(config.Valid());
}
}  // namespace sherpa_onnx
