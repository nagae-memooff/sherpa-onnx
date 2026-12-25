// C4348: CTC max_active is constrained only when a graph is requested.
#include "sherpa-onnx/csrc/offline-ctc-fst-decoder-config.h"
#include "sherpa-onnx/csrc/online-ctc-fst-decoder-config.h"

#include <cstdio>
#include <fstream>
#include <string>

#include "gtest/gtest.h"
#include "kaldi-decoder/csrc/faster-decoder.h"

namespace sherpa_onnx {

TEST(DecoderConfigValidation, CtcMaxActiveBoundaryAndNoGraph) {
  const std::string filename = "decoder-config-validation-test.fst";
  // Config validation checks existence, not FST parsing.
  std::ofstream(filename).put('\n');
  const auto minimum = kaldi_decoder::FasterDecoderOptions().min_active;
  EXPECT_EQ(minimum, 20);
  for (auto limit : {minimum - 1, minimum, minimum + 1}) {
    for (bool graph : {false, true}) {
      OnlineCtcFstDecoderConfig online;
      OfflineCtcFstDecoderConfig offline;
      online.max_active = offline.max_active = limit;
      online.graph = offline.graph = graph ? filename : "";
      EXPECT_EQ(online.Validate(), !graph || limit > minimum);
      EXPECT_EQ(offline.Validate(), !graph || limit > minimum);
    }
  }
  EXPECT_EQ(std::remove(filename.c_str()), 0);
}

}  // namespace sherpa_onnx
