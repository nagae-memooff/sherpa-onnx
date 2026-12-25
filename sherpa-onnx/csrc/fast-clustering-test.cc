// sherpa-onnx/csrc/fast-clustering-test.cc
//
// Copyright (c)  2024  Xiaomi Corporation

#include "sherpa-onnx/csrc/fast-clustering.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

namespace {
class ScopedClusteringEnv {
 public:
  explicit ScopedClusteringEnv(bool postprocess) {
    Set("SHERPA_PYANNOTE_LIKE", postprocess ? "1" : "0");
    Set("SHERPA_CLUSTER_DEBUG_DIST", "0");
    Set("SHERPA_CLUSTER_MERGE_THRESHOLD", "0.25");
    Set("SHERPA_MIN_CLUSTER_SIZE", "24");
  }
  ~ScopedClusteringEnv() {
    for (const auto &entry : previous_) {
#ifdef _WIN32
      _putenv_s(entry.first.c_str(), entry.second.second.c_str());
#else
      if (entry.second.first) {
        setenv(entry.first.c_str(), entry.second.second.c_str(), 1);
      } else {
        unsetenv(entry.first.c_str());
      }
#endif
    }
  }

 private:
  void Set(const std::string &name, const char *value) {
    const auto *old = std::getenv(name.c_str());
    previous_[name] = {old != nullptr, old ? old : ""};
#ifdef _WIN32
    _putenv_s(name.c_str(), value);
#else
    setenv(name.c_str(), value, 1);
#endif
  }
  std::map<std::string, std::pair<bool, std::string>> previous_;
};

// Independent double-precision reference using the original (not normalized)
// rows. In particular it never uses the workspace modified by hclust.
double ReferenceDistance(const std::vector<float> &x, int32_t i, int32_t j,
                         int32_t dim) {
  double aa = 0, bb = 0, ab = 0;
  for (int32_t k = 0; k != dim; ++k) {
    const double a = x[i * dim + k], b = x[j * dim + k];
    aa += a * a;
    bb += b * b;
    ab += a * b;
  }
  return aa * bb ? std::max(1 - ab / std::sqrt(aa * bb), 0.) : 1.;
}

void CheckSilhouettes(const std::vector<float> &original, int32_t dim,
                      int32_t clusters, bool postprocess = false) {
  ScopedClusteringEnv env(postprocess);
  const int32_t rows = original.size() / dim;
  auto on = original, off = original;
  FastClusteringConfig config;
  config.num_clusters = clusters;
  config.threshold = 0.40f;
  std::vector<float> confidence;
  const auto labels =
      FastClustering(config).Cluster(on.data(), rows, dim, &confidence);
  const auto without = FastClustering(config).Cluster(off.data(), rows, dim);
  ASSERT_EQ(labels, without);
  ASSERT_EQ(on, off);
  ASSERT_EQ(confidence.size(), static_cast<size_t>(rows));
  for (int32_t i = 0; i != rows; ++i) {
    std::map<int32_t, std::pair<double, int32_t>> sums;
    for (int32_t j = 0; j != rows; ++j) {
      if (i == j) continue;
      sums[labels[j]].first += ReferenceDistance(original, i, j, dim);
      ++sums[labels[j]].second;
    }
    double expected = 0;
    if (sums[labels[i]].second) {
      const auto own = sums[labels[i]];
      const double a = own.first / own.second;
      double b = 3;
      for (const auto &entry : sums) {
        if (entry.first != labels[i] && entry.second.second) {
          b = std::min(b, entry.second.first / entry.second.second);
        }
      }
      expected = b == 3 ? -2 : std::max(a, b) ? (b - a) / std::max(a, b) : 0;
    }
    EXPECT_NEAR(confidence[i], expected, 1e-5) << "row " << i;
  }
}
}  // namespace

TEST(FastClustering, SilhouettesMatchIndependentReference45Cases) {
  // Fixed counterexamples and seed retained from the 2026-12-24 silhouette
  // review. Confidence off must preserve labels and normalized features.
  CheckSilhouettes({1, 0, .99f, .1f, 0, 1, .1f, .99f, -1, 0}, 2, 2);
  CheckSilhouettes({1, 0, .8f, .6f, 0, 1, -.6f, .8f, -1, 0, 0, -1}, 2, 2);
  CheckSilhouettes({1, 0, .99f, .1f, .98f, .2f, 0, 1, .1f, .99f,
                    .2f, .98f, 0, -1}, 2, 2);
  CheckSilhouettes({1, 0}, 2, 1);
  CheckSilhouettes({1, 0, 0, 1, -1, 0, 0, -1}, 2, 1);
  CheckSilhouettes({1, 0, 0, 1, -1, 0, 0, -1}, 2, 3);
  CheckSilhouettes({1, 0, 1, 0, 1, 0, 1, 0}, 2, -1);
  CheckSilhouettes({0, 0, 0, 1, 0, 1, -1, 0}, 2, 2);
  std::vector<float> mixed;
  for (int32_t i = 0; i != 15; ++i) {
    mixed.insert(mixed.end(), {float(i < 8), float(i >= 8)});
  }
  mixed.insert(mixed.end(), {-1, 0});
  CheckSilhouettes(mixed, 2, 3, true);
  std::mt19937 rng(20261224);
  for (int32_t i = 0; i != 36; ++i) {
    const int32_t dim = i % 2 ? 7 : 256;
    std::vector<float> features(dim * (4 + i % 9));
    for (auto &value : features) value = (int(rng() % 20001) - 10000) / 10000.f;
    CheckSilhouettes(features, dim, i % 3 ? 2 + i % 2 : -1, i % 2);
  }
}

TEST(FastClustering, TestTwoClusters) {
  std::vector<float> features = {
      // point 0
      0.1,
      0.1,
      // point 2
      0.4,
      -0.5,
      // point 3
      0.6,
      -0.7,
      // point 1
      0.2,
      0.3,
  };

  FastClusteringConfig config;
  config.num_clusters = 2;

  FastClustering clustering(config);
  auto labels = clustering.Cluster(features.data(), 4, 2);
  int32_t k = 0;
  for (auto i : labels) {
    std::cout << "point " << k << ": label " << i << "\n";
    ++k;
  }
}

TEST(FastClustering, TestClusteringWithThreshold) {
  std::vector<float> features = {
      // point 0
      0.1,
      0.1,
      // point 2
      0.4,
      -0.5,
      // point 3
      0.6,
      -0.7,
      // point 1
      0.2,
      0.3,
  };

  FastClusteringConfig config;
  config.threshold = 0.5;

  FastClustering clustering(config);
  auto labels = clustering.Cluster(features.data(), 4, 2);
  int32_t k = 0;
  for (auto i : labels) {
    std::cout << "point " << k << ": label " << i << "\n";
    ++k;
  }
}

TEST(FastClustering, TestSilhouetteTwoClusters) {
  std::vector<float> features = {
      // cluster A
      1.0, 0.0,
      0.99, 0.01,
      0.98, -0.02,
      // cluster B
      -1.0, 0.0,
      -0.99, 0.01,
      -0.98, -0.02,
  };
  const int32_t num_rows = 6;
  const int32_t num_cols = 2;

  FastClusteringConfig config;
  config.num_clusters = 2;

  FastClustering clustering(config);
  std::vector<float> silhouettes;
  auto labels = clustering.Cluster(features.data(), num_rows, num_cols,
                                   &silhouettes);

  ASSERT_EQ(labels.size(), static_cast<size_t>(num_rows));
  ASSERT_EQ(silhouettes.size(), static_cast<size_t>(num_rows));

  double sum = 0;
  for (float sil : silhouettes) {
    EXPECT_GE(sil, -1.0f);
    EXPECT_LE(sil, 1.0f);
    EXPECT_FALSE(std::isnan(sil));
    sum += sil;
  }
  EXPECT_GT(sum / num_rows, 0.5);
}

TEST(FastClustering, TestSilhouetteSingletonClusters) {
  // Two singleton clusters. Silhouette is undefined for
  // singletons, so we return 0 for those rows.
  std::vector<float> features = {
      1.0, 0.0,
      -1.0, 0.0,
  };
  const int32_t num_rows = 2;
  const int32_t num_cols = 2;

  FastClusteringConfig config;
  config.num_clusters = 2;

  FastClustering clustering(config);
  std::vector<float> silhouettes;
  auto labels = clustering.Cluster(features.data(), num_rows, num_cols,
                                   &silhouettes);

  ASSERT_EQ(labels.size(), static_cast<size_t>(num_rows));
  ASSERT_EQ(silhouettes.size(), static_cast<size_t>(num_rows));
  EXPECT_FLOAT_EQ(silhouettes[0], 0.0f);
  EXPECT_FLOAT_EQ(silhouettes[1], 0.0f);
}

TEST(FastClustering, TestSilhouetteSingleCluster) {
  // When we have only one cluster, we cannot calculate the
  // silhouette coefficient. So, we expect the unavailable
  // sentinel.
  std::vector<float> features = {
      1.0, 0.0,
      0.99, 0.01,
      0.98, -0.02,
  };
  const int32_t num_rows = 3;
  const int32_t num_cols = 2;

  FastClusteringConfig config;
  config.num_clusters = 1;

  FastClustering clustering(config);
  std::vector<float> silhouettes;
  auto labels = clustering.Cluster(features.data(), num_rows, num_cols,
                                   &silhouettes);

  ASSERT_EQ(labels.size(), static_cast<size_t>(num_rows));
  ASSERT_EQ(silhouettes.size(), static_cast<size_t>(num_rows));
  for (float sil : silhouettes) {
    EXPECT_FLOAT_EQ(sil, kSilhouetteUnavailable);
  }
}

TEST(FastClustering, TestSilhouetteAfterSmallClusterMerge) {
  // The fork's small-cluster pass merges the lone outlier into the large
  // cluster. Confidence must describe the final labels.
  std::vector<float> features;
  for (int32_t i = 0; i != 19; ++i) {
    features.push_back(1.0f);
    features.push_back(0.0f);
  }
  features.push_back(-1.0f);
  features.push_back(0.0f);

  FastClusteringConfig config;
  config.num_clusters = 2;

  FastClustering clustering(config);
  std::vector<float> silhouettes;
  auto labels = clustering.Cluster(features.data(), 20, 2, &silhouettes);

  ASSERT_EQ(labels.size(), 20);
  ASSERT_EQ(silhouettes.size(), labels.size());
  for (size_t i = 0; i != labels.size(); ++i) {
    EXPECT_EQ(labels[i], labels[0]);
    EXPECT_FLOAT_EQ(silhouettes[i], kSilhouetteUnavailable);
  }
}
}  // namespace sherpa_onnx
