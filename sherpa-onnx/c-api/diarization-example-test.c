/* Exercise the shipped C example's six cleanup paths with synthetic inputs. */
#include "sherpa-onnx/c-api/c-api.h"

#include <stdio.h>
#include <stdlib.h>

static int scenario, live;
static const float zeros[25600] = {0};
static SherpaOnnxWave wave = {zeros, 16000, 25600};

static const SherpaOnnxWave *TestRead(const char *name) {
  (void)name;
  if (scenario == 1) return NULL;
  wave.sample_rate = scenario == 2 ? 8000 : 16000;
  ++live;
  return &wave;
}
static void TestFree(const SherpaOnnxWave *p) {
  if (p != &wave || live != 1) abort();
  --live;
}
static const SherpaOnnxOfflineSpeakerDiarization *TestCreate(
    const SherpaOnnxOfflineSpeakerDiarizationConfig *original) {
  SherpaOnnxOfflineSpeakerDiarizationConfig config = *original;
  config.segmentation.pyannote.model = scenario == 3 ? "seg-excess.onnx"
      : scenario == 4 ? "seg-silence.onnx" : "seg-voice.onnx";
  config.embedding.model = scenario == 5 ? "emb-type.onnx" : "emb-ok.onnx";
  config.segmentation.num_threads = config.embedding.num_threads = 1;
  config.segmentation.provider = config.embedding.provider = "cpu";
  return SherpaOnnxCreateOfflineSpeakerDiarization(&config);
}

/* Include the actual example, so the regression cannot silently test a copy. */
#define main DiarizationExample
#define SherpaOnnxReadWave TestRead
#define SherpaOnnxFreeWave TestFree
#define SherpaOnnxCreateOfflineSpeakerDiarization TestCreate
#include "c-api-examples/offline-speaker-diarization-c-api.c"
#undef main

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  scenario = atoi(argv[1]);
  const int rc = DiarizationExample();
  printf("scenario=%d rc=%d live=%d\n", scenario, rc, live);
  return live != 0 || rc != ((scenario == 0 || scenario == 4) ? 0 : -1);
}
