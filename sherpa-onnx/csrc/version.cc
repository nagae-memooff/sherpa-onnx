// sherpa-onnx/csrc/version.h
//
// Copyright      2025  Xiaomi Corporation

#include "sherpa-onnx/csrc/version.h"

#include "onnxruntime_c_api.h"  // NOLINT
#include "sherpa-onnx-build-version.h"

namespace sherpa_onnx {

const char *GetGitDate() {
  return SHERPA_ONNX_BUILD_GIT_DATE;
}

const char *GetGitSha1() {
  return SHERPA_ONNX_BUILD_GIT_SHA1;
}

const char *GetVersionStr() {
  static const char *version = "2.0.0";
  return version;
}

const char *GetOnnxruntimeVersionStr() {
  return OrtGetApiBase()->GetVersionString();
}

}  // namespace sherpa_onnx
