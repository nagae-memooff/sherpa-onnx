// sherpa-onnx/csrc/online-ctc-fst-decoder-config.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/online-ctc-fst-decoder-config.h"

#include <sstream>
#include <string>

// 精简构建可单独编译配置类，不强制依赖 FST。
#if __has_include("kaldi-decoder/csrc/faster-decoder.h") && __has_include("fst/fstlib.h")
#include "kaldi-decoder/csrc/faster-decoder.h"
#define SHERPA_ONNX_CHECK_CTC_MAX_ACTIVE 1
#endif
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {

std::string OnlineCtcFstDecoderConfig::ToString() const {
  std::ostringstream os;

  os << "OnlineCtcFstDecoderConfig(";
  os << "graph=\"" << graph << "\", ";
  os << "max_active=" << max_active << ")";

  return os.str();
}

void OnlineCtcFstDecoderConfig::Register(ParseOptions *po) {
  po->Register("ctc-graph", &graph, "Path to H.fst, HL.fst, or HLG.fst");

  po->Register("ctc-max-active", &max_active,
               "Decoder max active states.  Larger->slower; more accurate");
}

bool OnlineCtcFstDecoderConfig::Validate() const {
  if (!graph.empty() && !FileExists(graph)) {
    SHERPA_ONNX_LOGE("graph: '%s' does not exist", graph.c_str());
    return false;
  }
#if defined(SHERPA_ONNX_CHECK_CTC_MAX_ACTIVE)
  if (!graph.empty()) {
    const auto min_active = kaldi_decoder::FasterDecoderOptions().min_active;
    if (max_active <= min_active) {
      SHERPA_ONNX_LOGE("With a CTC graph max_active must exceed %d; got %d",
                       min_active, max_active);
      return false;
    }
  }
#endif
  return true;
}

}  // namespace sherpa_onnx
