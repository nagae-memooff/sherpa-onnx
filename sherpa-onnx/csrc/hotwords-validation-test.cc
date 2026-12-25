// C4224: only inputs which need BPE encoding require an encoder.
#include "sherpa-onnx/csrc/utils.h"

#include <sstream>

#include "gtest/gtest.h"

namespace sherpa_onnx {

TEST(HotwordsValidation, MissingEncoderClearsPartialResults) {
  SymbolTable table("<blk> 0\nA 1\n中 2\n文 3\n", false);
  for (const auto *unit : {"bpe", "cjkchar+bpe", "bbpe"}) {
    std::istringstream input("A");
    std::vector<std::vector<int32_t>> hotwords{{1}};
    std::vector<float> scores{2};
    EXPECT_FALSE(EncodeHotwords(input, unit, table, nullptr, &hotwords, &scores))
        << unit;
    EXPECT_TRUE(hotwords.empty());
    EXPECT_TRUE(scores.empty());
  }
}

TEST(HotwordsValidation, EmptyAndCharacterInputsDoNotNeedEncoder) {
  SymbolTable table("<blk> 0\nA 1\n中 2\n文 3\n", false);
  for (const auto *unit : {"bpe", "cjkchar+bpe", "bbpe"}) {
    std::istringstream input("");
    std::vector<std::vector<int32_t>> hotwords;
    EXPECT_TRUE(EncodeHotwords(input, unit, table, nullptr, &hotwords, nullptr));
    EXPECT_TRUE(hotwords.empty());
  }
  std::istringstream input("中文");
  std::vector<std::vector<int32_t>> hotwords;
  EXPECT_TRUE(EncodeHotwords(input, "cjkchar", table, nullptr, &hotwords, nullptr));
  EXPECT_EQ(hotwords, (std::vector<std::vector<int32_t>>{{2, 3}}));
}

TEST(HotwordsValidation, ValidEncoderPreservesTokensAndBoost) {
  std::istringstream vocabulary("<unk> 0\n▁ -1\n▁known 0\n");
  ssentencepiece::Ssentencepiece encoder(vocabulary);
  SymbolTable table("<unk> 0\n▁ 1\n▁known 2\n", false);
  std::istringstream input("known :2");
  std::vector<std::vector<int32_t>> hotwords;
  std::vector<float> scores;
  ASSERT_TRUE(EncodeHotwords(input, "bpe", table, &encoder, &hotwords, &scores));
  EXPECT_EQ(hotwords, (std::vector<std::vector<int32_t>>{{2}}));
  EXPECT_EQ(scores, (std::vector<float>{2}));
}

}  // namespace sherpa_onnx
