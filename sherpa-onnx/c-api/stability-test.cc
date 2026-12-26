// Public C/C++ regression, adapted from the 2026-12-24 B1/B2/B3/B4 fixture.
// Links the current candidate libraries. No production models or recordings.
#include "sherpa-onnx/c-api/c-api.h"
#include "sherpa-onnx/c-api/cxx-api.h"

#include <cstring>
#include <fstream>
#include <future>
#include <sstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
size_t checks = 0;
void Check(bool condition, int line) {
  ++checks;
  if (!condition) throw std::runtime_error("check at line " + std::to_string(line));
}
#define CHECK(expr) Check(bool(expr), __LINE__)
template <class T, class D>
auto Own(const T *value, D deleter) {
  return std::unique_ptr<const T, D>(value, deleter);
}
const std::vector<float> samples(17600, 0);

void Embedding(const char *model, bool good, bool empty = false) {
  SherpaOnnxSpeakerEmbeddingExtractorConfig config{};
  config.model = model;
  config.num_threads = 1;
  config.provider = "cpu";
  auto extractor = Own(SherpaOnnxCreateSpeakerEmbeddingExtractor(&config),
                       SherpaOnnxDestroySpeakerEmbeddingExtractor);
  CHECK(extractor);
  auto stream = Own(SherpaOnnxSpeakerEmbeddingExtractorCreateStream(extractor.get()),
                    SherpaOnnxDestroyOnlineStream);
  CHECK(stream);
  if (!empty) {
    SherpaOnnxOnlineStreamAcceptWaveform(stream.get(), 16000, samples.data(), 640);
  }
  SherpaOnnxOnlineStreamInputFinished(stream.get());
  CHECK(bool(SherpaOnnxSpeakerEmbeddingExtractorIsReady(
            extractor.get(), stream.get())) == !empty);
  auto result = Own(SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(
                        extractor.get(), stream.get()),
                    SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding);
  CHECK(bool(result) == good);
  if (good) {
    CHECK(SherpaOnnxSpeakerEmbeddingExtractorDim(extractor.get()) == 3);
    CHECK(result.get()[0] == 1 && result.get()[1] == 2 && result.get()[2] == 3);
  }
}

void EmbeddingProviders() {
  CHECK(!SherpaOnnxSpeakerProviderSupported(nullptr));
  for (const char *name : {"", "trt", "not-a-provider", "cpu:", "cpu:.",
                           "cpu:missing.conf", "cpu:speaker-malformed.conf",
                           "cpu:speaker-bad-value.conf"}) {
    CHECK(!SherpaOnnxSpeakerProviderSupported(name));
  }
  CHECK(SherpaOnnxSpeakerProviderSupported(" CPU "));
  CHECK(SherpaOnnxSpeakerProviderSupported(" Cpu : speaker-good.conf "));
  CHECK(SherpaOnnxSpeakerEmbeddingExtractorHasProviderFallback(nullptr));
  CHECK(!SherpaOnnxSpeakerEmbeddingExtractorCreateStream(nullptr));

  auto create = [](const char *provider) {
    SherpaOnnxSpeakerEmbeddingExtractorConfig c{};
    c.model = "emb-ok.onnx";
    c.num_threads = 1;
    c.provider = provider;
    return Own(SherpaOnnxCreateSpeakerEmbeddingExtractor(&c),
               SherpaOnnxDestroySpeakerEmbeddingExtractor);
  };
  // 这些错误过去能触发 _Exit，应由 C 接口返回 NULL。
  CHECK(!create("trt"));
  CHECK(!create("cpu:"));
  CHECK(!create("cpu:missing.conf"));
#if !defined(__OHOS__) && !defined(__EMSCRIPTEN__)
  CHECK(SherpaOnnxSetRunLogFilePath("provider-status.log"));
#endif
  CHECK(!SherpaOnnxSpeakerProviderSupported("cpu:speaker-oversized.conf"));
  CHECK(!create("cpu:speaker-oversized.conf"));
  auto good = create("Cpu:speaker-good.conf");
  CHECK(good);
  CHECK(!SherpaOnnxSpeakerEmbeddingExtractorIsReady(good.get(), nullptr));
  CHECK(!SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(good.get(), nullptr));
  for (const char *name : {"not-a-provider", "cpu:speaker-malformed.conf",
                           "cpu:speaker-bad-value.conf"}) {
    auto other = create(name);
    CHECK(other);
    CHECK(SherpaOnnxSpeakerEmbeddingExtractorHasProviderFallback(other.get()));
    CHECK(!SherpaOnnxSpeakerEmbeddingExtractorHasProviderFallback(good.get()));
  }
#if !defined(__OHOS__) && !defined(__EMSCRIPTEN__)
  SherpaOnnxClearRunLogFilePath();
  std::ifstream stream("provider-status.log");
  std::ostringstream output;
  output << stream.rdbuf();
  CHECK(output.str().find("Ignore invalid provider config line") !=
        std::string::npos);
  CHECK(output.str().find("Entries:") != std::string::npos);
  CHECK(output.str().find("Failed to configure speaker session (ORT error ") !=
        std::string::npos);
  CHECK(output.str().find("not-for-debug-output") == std::string::npos);
#endif
}

void DiarizationProviders() {
  CHECK(SherpaOnnxOfflineSpeakerDiarizationHasProviderFallback(nullptr));
  auto create = [](const char *seg, const char *emb, bool lazy) {
    SherpaOnnxOfflineSpeakerDiarizationConfig c{};
    c.segmentation.pyannote.model = "seg-voice.onnx";
    c.embedding.model = "emb-ok.onnx";
    c.segmentation.num_threads = c.embedding.num_threads = 1;
    c.segmentation.provider = seg;
    c.embedding.provider = emb;
    c.clustering.threshold = 0.40f;
    c.embedding_num_workers = 2;
    c.release_model_resources_after_use = lazy;
    return Own(SherpaOnnxCreateOfflineSpeakerDiarization(&c),
               SherpaOnnxDestroyOfflineSpeakerDiarization);
  };
  auto run = [](const SherpaOnnxOfflineSpeakerDiarization *sd) {
    return Own(SherpaOnnxOfflineSpeakerDiarizationProcess(
                   sd, samples.data(), static_cast<int32_t>(samples.size())),
               SherpaOnnxOfflineSpeakerDiarizationDestroyResult);
  };
  auto fallback = SherpaOnnxOfflineSpeakerDiarizationHasProviderFallback;
  CHECK(!create("cpu:missing.conf", "cpu", true));
  auto missing = create("cpu", "cpu:missing.conf", true);
  CHECK(missing && !run(missing.get()));
  auto seg = create("invalid-seg", "cpu", true);
  CHECK(seg && fallback(seg.get()));
  CHECK(run(seg.get()) && fallback(seg.get()));
  auto eager = create("cpu", "invalid-emb", false);
  CHECK(eager && fallback(eager.get()));

  auto late = create("cpu", "invalid-emb", true);
  auto good = create("cpu", "CPU:speaker-good.conf", true);
  CHECK(late && !fallback(late.get()));
  CHECK(good && !fallback(good.get()));
  // 不同工作线程并行处理两个句柄。只有第一个延迟创建的嵌入 session 回退。
  auto task = std::async(std::launch::async, run, late.get());
  auto a = run(good.get());
  auto b = task.get();
  CHECK(a && b);
  CHECK(SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(a.get()) == 1);
  CHECK(SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(b.get()) == 1);
  CHECK(fallback(late.get()));
  CHECK(!fallback(good.get()));
}

void NullDiarizationResult() {
  CHECK(SherpaOnnxOfflineSpeakerDiarizationResultGetNumSpeakers(nullptr) == 0);
  CHECK(SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(nullptr) == 0);
  CHECK(SherpaOnnxOfflineSpeakerDiarizationResultGetSegmentationDurationSeconds(
            nullptr) == -1);
  CHECK(SherpaOnnxOfflineSpeakerDiarizationResultGetEmbeddingDurationSeconds(
            nullptr) == -1);
  CHECK(!SherpaOnnxOfflineSpeakerDiarizationResultIsStopped(nullptr));
  CHECK(!SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(nullptr));
  SherpaOnnxOfflineSpeakerDiarizationDestroyResult(nullptr);
  SherpaOnnxOfflineSpeakerDiarizationDestroySegment(nullptr);
}
int32_t Stop(int32_t, int32_t, void *) { return 1; }
int32_t Continue(int32_t, int32_t) { return 0; }

void Diarization(int api, const std::string &kind, int batch = 1) {
  SherpaOnnxOfflineSpeakerDiarizationConfig config{};
  config.segmentation.pyannote.model = kind == "silence" ? "seg-silence.onnx"
      : kind == "powerset" ? "seg-excess.onnx" : "seg-voice.onnx";
  config.segmentation.pyannote.window_shift_ratio = 0.1f;
  config.embedding.model = kind == "failure" ? "emb-type.onnx" : "emb-ok.onnx";
  config.segmentation.num_threads = config.embedding.num_threads = 1;
  config.segmentation.provider = config.embedding.provider = "cpu";
  config.clustering.threshold = 0.40f;
  config.embedding_batch_size = batch;
  config.release_model_resources_after_use = 1;
  auto sd = Own(SherpaOnnxCreateOfflineSpeakerDiarization(&config),
                SherpaOnnxDestroyOfflineSpeakerDiarization);
  if (kind == "powerset") {
    CHECK(!sd);
    return;
  }
  CHECK(sd);
  auto run = [&]() {
    const int32_t n = samples.size();
    return api == 0 ? SherpaOnnxOfflineSpeakerDiarizationProcess(sd.get(), samples.data(), n)
        : api == 1 ? SherpaOnnxOfflineSpeakerDiarizationProcessWithCallback(
              sd.get(), samples.data(), n, kind == "stop" ? Stop : nullptr, nullptr)
        : SherpaOnnxOfflineSpeakerDiarizationProcessWithCallbackNoArg(
              sd.get(), samples.data(), n, api == 2 ? Continue : nullptr);
  };
  auto result = Own(run(), SherpaOnnxOfflineSpeakerDiarizationDestroyResult);
  if (kind == "failure") {
    CHECK(!result);
    return;
  }
  CHECK(result);
  CHECK(bool(SherpaOnnxOfflineSpeakerDiarizationResultIsStopped(result.get())) ==
        (kind == "stop"));
  const int count =
      SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(result.get());
  CHECK(count == (kind == "ok" ? 1 : 0));
  CHECK(SherpaOnnxOfflineSpeakerDiarizationResultGetNumSpeakers(result.get()) == count);
  auto segments = Own(
      SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(result.get()),
      SherpaOnnxOfflineSpeakerDiarizationDestroySegment);
  CHECK(bool(segments) == (count > 0));
  if (segments) CHECK(segments->speaker == 0 && segments->end > segments->start);
  CHECK(SherpaOnnxOfflineSpeakerDiarizationResultGetSegmentationDurationSeconds(
            result.get()) >= 0);
  CHECK((SherpaOnnxOfflineSpeakerDiarizationResultGetEmbeddingDurationSeconds(
             result.get()) >= 0) == (kind == "ok"));
  // Explicit one-shot resource release is distinguishable from valid silence.
  auto second = Own(run(), SherpaOnnxOfflineSpeakerDiarizationDestroyResult);
  CHECK(!second);
}

auto Recognizer(const char *joiner) {
  SherpaOnnxOfflineRecognizerConfig config{};
  config.model_config.tokens = "tokens.txt";
  config.model_config.model_type = "transducer";
  config.model_config.transducer.encoder = "encoder.onnx";
  config.model_config.transducer.decoder = "decoder.onnx";
  config.model_config.transducer.joiner = joiner;
  config.model_config.num_threads = 1;
  config.model_config.provider = "cpu";
  config.feat_config.sample_rate = 16000;
  config.feat_config.feature_dim = 80;
  config.decoding_method = "greedy_search";
  return Own(SherpaOnnxCreateOfflineRecognizer(&config),
              SherpaOnnxDestroyOfflineRecognizer);
}
void Result(const SherpaOnnxOfflineStream *stream, int outcome) {
  auto result = Own(SherpaOnnxGetOfflineStreamResult(stream),
                    SherpaOnnxDestroyOfflineRecognizerResult);
  auto json = Own(SherpaOnnxGetOfflineStreamResultAsJson(stream),
                  SherpaOnnxDestroyOfflineStreamResultJson);
  if (outcome < 0) {
    CHECK(!result && !json);
    return;
  }
  CHECK(result && json && result->text && result->json);
  CHECK(!std::strcmp(result->json, json.get()));
  if (outcome) {
    const std::string text = result->text;
    CHECK(!text.empty() && text.find_first_not_of('A') == std::string::npos);
    CHECK(result->count == static_cast<int32_t>(text.size()));
  } else {
    CHECK(!*result->text && result->count == 0);
  }
}
void Decode(int bad) {
  auto recognizer = Recognizer(bad == 1 ? "join-bad1.onnx"
      : bad == 2 ? "join-bad2.onnx" : bad == 3 ? "join-rows.onnx" : "join-ok.onnx");
  CHECK(recognizer);
  auto make = [&](int n) {
    auto stream = Own(SherpaOnnxCreateOfflineStream(recognizer.get()),
                      SherpaOnnxDestroyOfflineStream);
    CHECK(stream);
    if (n) SherpaOnnxAcceptWaveformOffline(stream.get(), 16000, samples.data(), n);
    return stream;
  };
  auto a = make(480), b = make(480);
  const SherpaOnnxOfflineStream *pair[] = {a.get(), b.get()};
  auto decode = [&](int n) {
    if (n == 1) SherpaOnnxDecodeOfflineStream(recognizer.get(), a.get());
    else SherpaOnnxDecodeMultipleOfflineStreams(recognizer.get(), pair, 2);
  };
  const int valid = bad == 1 ? 2 : 1;
  decode(valid);
  Result(a.get(), 1);
  if (valid == 2) Result(b.get(), 1);
  if (bad) {
    if (bad != 1) {
      SherpaOnnxDecodeOfflineStream(recognizer.get(), b.get());
      Result(b.get(), 1);
    }
    decode(bad == 3 ? 2 : bad);
    Result(a.get(), -1);
    Result(b.get(), bad == 1 ? 1 : -1);
    decode(valid);
    Result(a.get(), 1);
    SherpaOnnxDecodeOfflineStream(recognizer.get(), b.get());
    if (bad == 1) {
      // This recognizer intentionally rejects batch 1.
      Result(b.get(), -1);
      decode(valid);
    }
    Result(b.get(), 1);
  } else {
    auto empty = make(0), short_input = make(16);
    const SherpaOnnxOfflineStream *mixed[] =
        {empty.get(), a.get(), short_input.get(), b.get()};
    SherpaOnnxDecodeMultipleOfflineStreams(recognizer.get(), mixed, 4);
    Result(empty.get(), 0);
    Result(short_input.get(), 0);
    Result(a.get(), 1);
    Result(b.get(), 1);
    for (int n : {0, -1}) {
      SherpaOnnxDecodeMultipleOfflineStreams(recognizer.get(), pair, n);
      SherpaOnnxDecodeMultipleOnlineStreams(nullptr, nullptr, n);
    }
    const SherpaOnnxOfflineStream *invalid[] = {a.get(), nullptr};
    SherpaOnnxDecodeMultipleOfflineStreams(recognizer.get(), invalid, 2);
    SherpaOnnxDecodeMultipleOfflineStreams(recognizer.get(), nullptr, 2);
    Result(a.get(), 1);
    Result(b.get(), 1);
    Result(nullptr, -1);
  }
}

void CxxFailure() {
  namespace cxx = sherpa_onnx::cxx;
  cxx::OfflineRecognizerConfig config;
  config.model_config.tokens = "tokens.txt";
  config.model_config.model_type = "transducer";
  config.model_config.transducer.encoder = "encoder.onnx";
  config.model_config.transducer.decoder = "decoder.onnx";
  config.model_config.transducer.joiner = "join-bad2.onnx";
  auto recognizer = cxx::OfflineRecognizer::Create(config);
  CHECK(recognizer.Get());
  // C++ 包装与 C 入口一样，分配批数组之前就应检查输入。
  recognizer.Decode(nullptr);
  cxx::OfflineStream empty(nullptr);
  auto online = cxx::OnlineRecognizer::Create({});
  CHECK(!online.Get());
  cxx::OnlineStream empty_online(nullptr);
  online.Decode(nullptr);
  for (int32_t n : {-1, 0, 1}) {
    recognizer.Decode(nullptr, n);
    recognizer.Decode(&empty, n);
    online.Decode(nullptr, n);
    online.Decode(&empty_online, n);
  }
  cxx::OfflineStream mixed[] = {recognizer.CreateStream(), cxx::OfflineStream(nullptr)};
  mixed[0].AcceptWaveform(16000, samples.data(), 480);
  recognizer.Decode(mixed, 2);
  recognizer.Decode(mixed, 1);
  CHECK(!recognizer.GetResult(&mixed[0]).text.empty());
  auto a = recognizer.CreateStream(), b = recognizer.CreateStream();
  a.AcceptWaveform(16000, samples.data(), 480);
  b.AcceptWaveform(16000, samples.data(), 480);
  recognizer.Decode(&a);
  CHECK(!recognizer.GetResult(&a).text.empty());
  const SherpaOnnxOfflineStream *pair[] = {a.Get(), b.Get()};
  SherpaOnnxDecodeMultipleOfflineStreams(recognizer.Get(), pair, 2);
  bool failed = false, pointer_failed = false;
  try { recognizer.GetResult(&a); }
  catch (const std::runtime_error &) { failed = true; }
  try { recognizer.GetResultPtr(&b); }
  catch (const std::runtime_error &) { pointer_failed = true; }
  CHECK(failed && pointer_failed);
  recognizer.Decode(&a);
  recognizer.Decode(&b);
  CHECK(!recognizer.GetResult(&a).text.empty());
  CHECK(!recognizer.GetResultPtr(&b)->text.empty());
}
}  // namespace

int main(int argc, char **argv) try {
  CHECK(argc == 2);
  const std::string mode = argv[1];
  if (mode == "embedding") {
    EmbeddingProviders();
    for (const auto *model : {"emb-wide.onnx", "emb-rows.onnx", "emb-rank3.onnx",
                              "emb-type.onnx", "emb-empty.onnx", "emb-rank.onnx",
                              "emb-zero-meta.onnx"}) Embedding(model, false);
    Embedding("emb-ok.onnx", false, true);
    Embedding("emb-ok.onnx", true);
    CHECK(!SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(nullptr, nullptr));
    SherpaOnnxSpeakerEmbeddingExtractorConfig config{};
    config.model = "emb-unknown.onnx";
    config.num_threads = 1;
    auto unknown = Own(SherpaOnnxCreateSpeakerEmbeddingExtractor(&config),
                       SherpaOnnxDestroySpeakerEmbeddingExtractor);
    CHECK(!unknown);
  } else if (mode == "diarization") {
    DiarizationProviders();
    NullDiarizationResult();
    Diarization(0, "powerset");
    for (int api = 0; api != 4; ++api) {
      Diarization(api, "failure");
      Diarization(api, "failure", 2);
      Diarization(api, "ok");
      Diarization(api, "silence");
    }
    Diarization(1, "stop");
    Diarization(0, "ok", 2);
  } else if (mode == "decode") {
    for (const auto *model : {"join-wide.onnx", "join-type.onnx"}) {
      CHECK(!Recognizer(model));
    }
    for (int bad : {0, 1, 2, 3}) Decode(bad);
  } else if (mode == "cxx") {
    CxxFailure();
  } else if (mode == "version") {
    const std::string source = SherpaOnnxGetGitSha1();
    CHECK(source.size() >= 40);
    CHECK(source == sherpa_onnx::cxx::GetGitSha1());
    CHECK(std::string(SherpaOnnxGetGitDate()) == sherpa_onnx::cxx::GetGitDate());
    std::cout << "source_identity=" << source << "\n";
  } else {
    return 2;
  }
  std::cout << mode << ": " << checks << " checks passed; ORT "
            << SherpaOnnxGetOnnxruntimeVersionStr() << "\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FAIL: " << e.what() << "\n";
  return 1;
}
