/*
 * Copyright (c) 2018, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <cmath>
#include <tuple>

#include "gtest/gtest.h"

#include "aom/aom_integer.h"
#include "aom_ports/aom_timer.h"
#include "av1/encoder/ml.h"
#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"
#include "test/util.h"
#include "test/register_state_check.h"
#include "test/acm_random.h"

namespace {
using NnPredict_Func = void (*)(const float *const input_nodes,
                                const NN_CONFIG *const nn_config,
                                int reduce_prec, float *const output);

using NnPredictTestParam = std::tuple<const NnPredict_Func>;

const float epsilon = 1e-3f;  // Error threshold for functional equivalence

class NnPredictTest : public ::testing::TestWithParam<NnPredictTestParam> {
 public:
  void SetUp() override {
    const int MAX_NODES2 = NN_MAX_NODES_PER_LAYER * NN_MAX_NODES_PER_LAYER;
    // Allocate two massive buffers on the heap for edge weights and node bias
    // Then set-up the double-dimension arrays pointing into the big buffers
    weights_buf = (float *)aom_malloc(MAX_NODES2 * (NN_MAX_HIDDEN_LAYERS + 1) *
                                      sizeof(*weights_buf));
    bias_buf =
        (float *)aom_malloc(NN_MAX_NODES_PER_LAYER *
                            (NN_MAX_HIDDEN_LAYERS + 1) * sizeof(*bias_buf));
    ASSERT_NE(weights_buf, nullptr);
    ASSERT_NE(bias_buf, nullptr);
    for (int i = 0; i < NN_MAX_HIDDEN_LAYERS + 1; i++) {
      weights[i] = &weights_buf[i * MAX_NODES2];
      bias[i] = &bias_buf[i * NN_MAX_NODES_PER_LAYER];
    }
    target_func_ = GET_PARAM(0);
  }
  void TearDown() override {
    aom_free(weights_buf);
    aom_free(bias_buf);
  }
  void RunNnPredictTest(const NN_CONFIG *const shape, int num_iters = 10000);
  void RunNnPredictReducePrecTest(const NN_CONFIG *const shape);
  void RunNnPredictSpeedTest(const NN_CONFIG *const shape, const int run_times);
  void RunNnPredictTest_all(const NN_CONFIG *const shapes, const int num_shapes,
                            int num_iters = 10000);
  void RunNnPredictReducePrecTest_all(const NN_CONFIG *const shapes,
                                      const int num_shapes);
  void RunNnPredictReducePrecBoundaryTest();
  void RunNnPredictSpeedTest_all(const NN_CONFIG *const shapes,
                                 const int num_shapes, const int run_times);

 private:
  NnPredict_Func target_func_;
  libaom_test::ACMRandom rng_;
  float *weights[NN_MAX_HIDDEN_LAYERS + 1] = {};
  float *bias[NN_MAX_HIDDEN_LAYERS + 1] = {};
  float *weights_buf = nullptr, *bias_buf = nullptr;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(NnPredictTest);

void NnPredictTest::RunNnPredictTest(const NN_CONFIG *const shape,
                                     int num_iters) {
  float inputs[NN_MAX_NODES_PER_LAYER] = { 0 };
  float outputs_test[NN_MAX_NODES_PER_LAYER] = { 0 };
  float outputs_ref[NN_MAX_NODES_PER_LAYER] = { 0 };

  NN_CONFIG nn_config = *shape;

  char shape_str[32] = { 0 };
  snprintf(shape_str, sizeof(shape_str), "%d", shape->num_inputs);
  for (int layer = 0; layer < shape->num_hidden_layers; layer++)
    snprintf(&shape_str[strlen(shape_str)],
             sizeof(shape_str) - strlen(shape_str), "x%d",
             shape->num_hidden_nodes[layer]);
  snprintf(&shape_str[strlen(shape_str)], sizeof(shape_str) - strlen(shape_str),
           "x%d", shape->num_outputs);

  for (int i = 0; i < NN_MAX_HIDDEN_LAYERS + 1; i++) {
    nn_config.weights[i] = weights[i];
    nn_config.bias[i] = bias[i];
  }

  for (int iter = 0; iter < num_iters && !HasFatalFailure(); ++iter) {
    for (int node = 0; node < shape->num_inputs; node++) {
      inputs[node] = ((float)rng_.Rand31() - (1 << 30)) / (1u << 31);
    }
    int layer_in = shape->num_inputs;
    for (int layer = 0; layer < shape->num_hidden_layers; layer++) {
      const int layer_out = shape->num_hidden_nodes[layer];
      for (int node = 0; node < layer_out; node++) {
        bias[layer][node] = ((float)rng_.Rand31() - (1 << 30)) / (1u << 31);
      }
      const int num_w = layer_in * layer_out;
      for (int node = 0; node < num_w; node++) {
        weights[layer][node] = ((float)rng_.Rand31() - (1 << 30)) / (1u << 31);
      }
      layer_in = layer_out;
    }
    // Now the outputs:
    const int out_layer = shape->num_hidden_layers;
    for (int node = 0; node < shape->num_outputs; node++) {
      bias[out_layer][node] = ((float)rng_.Rand31() - (1 << 30)) / (1u << 31);
    }
    const int num_out_w = layer_in * shape->num_outputs;
    for (int node = 0; node < num_out_w; node++) {
      weights[out_layer][node] =
          ((float)rng_.Rand31() - (1 << 30)) / (1u << 31);
    }

    av1_nn_predict_c(inputs, &nn_config, 0, outputs_ref);
    target_func_(inputs, &nn_config, 0, outputs_test);

    for (int node = 0; node < shape->num_outputs; node++) {
      if (outputs_ref[node] < epsilon) {
        ASSERT_LE(outputs_test[node], epsilon)
            << "Reference output was near-zero, test output was not ("
            << shape_str << ")";
      } else {
        const float error = outputs_ref[node] - outputs_test[node];
        const float relative_error = fabsf(error / outputs_ref[node]);
        ASSERT_LE(relative_error, epsilon)
            << "Excessive relative error between reference and test ("
            << shape_str << ")";
      }
    }
  }
}

void NnPredictTest::RunNnPredictReducePrecTest(const NN_CONFIG *const shape) {
  float inputs[NN_MAX_NODES_PER_LAYER] = { 0 };
  float outputs_test[NN_MAX_NODES_PER_LAYER] = { 0 };
  float outputs_ref[NN_MAX_NODES_PER_LAYER] = { 0 };

  char shape_str[32] = { 0 };
  snprintf(shape_str, sizeof(shape_str), "%d", shape->num_inputs);
  for (int layer = 0; layer < shape->num_hidden_layers; layer++)
    snprintf(&shape_str[strlen(shape_str)],
             sizeof(shape_str) - strlen(shape_str), "x%d",
             shape->num_hidden_nodes[layer]);
  snprintf(&shape_str[strlen(shape_str)], sizeof(shape_str) - strlen(shape_str),
           "x%d", shape->num_outputs);

  NN_CONFIG nn_config = *shape;
  for (int i = 0; i < NN_MAX_HIDDEN_LAYERS + 1; i++) {
    nn_config.weights[i] = weights[i];
    nn_config.bias[i] = bias[i];
  }

  for (int iter = 0; iter < 500 && !HasFatalFailure(); ++iter) {
    for (int node = 0; node < shape->num_inputs; node++) {
      inputs[node] =
          static_cast<float>(static_cast<int>(rng_.Rand31() % 5) - 2) / 8.0f;
    }
    int layer_in = shape->num_inputs;
    for (int layer = 0; layer < shape->num_hidden_layers; layer++) {
      const int layer_out = shape->num_hidden_nodes[layer];
      for (int node = 0; node < layer_out; node++) {
        bias[layer][node] =
            static_cast<float>(static_cast<int>(rng_.Rand31() % 17) - 8) / 8.0f;
      }
      const int num_w = layer_in * layer_out;
      for (int node = 0; node < num_w; node++) {
        weights[layer][node] =
            static_cast<float>(static_cast<int>(rng_.Rand31() % 5) - 2) / 8.0f;
      }
      layer_in = layer_out;
    }
    const int out_layer = shape->num_hidden_layers;
    for (int node = 0; node < shape->num_outputs; node++) {
      bias[out_layer][node] =
          static_cast<float>(static_cast<int>(rng_.Rand31() % 65) - 32) /
          1024.0f;
    }
    const int num_out_w = layer_in * shape->num_outputs;
    for (int node = 0; node < num_out_w; node++) {
      weights[out_layer][node] =
          static_cast<float>(static_cast<int>(rng_.Rand31() % 5) - 2) / 8.0f;
    }

    av1_nn_predict_c(inputs, &nn_config, 1, outputs_ref);
    target_func_(inputs, &nn_config, 1, outputs_test);

    for (int node = 0; node < shape->num_outputs; node++) {
      ASSERT_EQ(outputs_ref[node], outputs_test[node])
          << "ReducePrec mismatch at node " << node << " (" << shape_str << ")";
    }
  }
}

void NnPredictTest::RunNnPredictSpeedTest(const NN_CONFIG *const shape,
                                          const int run_times) {
  float inputs[NN_MAX_NODES_PER_LAYER] = { 0 };
  float outputs_test[NN_MAX_NODES_PER_LAYER] = { 0 };
  float outputs_ref[NN_MAX_NODES_PER_LAYER] = { 0 };

  NN_CONFIG nn_config = *shape;

  for (int i = 0; i < NN_MAX_HIDDEN_LAYERS; i++) {
    nn_config.weights[i] = weights[i];
    nn_config.bias[i] = bias[i];
  }
  // Don't bother actually changing the values for inputs/weights/bias: it
  // shouldn't make any difference for a speed test.

  aom_usec_timer timer;
  aom_usec_timer_start(&timer);
  for (int i = 0; i < run_times; ++i) {
    av1_nn_predict_c(inputs, &nn_config, 0, outputs_ref);
  }
  aom_usec_timer_mark(&timer);
  const double time1 = static_cast<double>(aom_usec_timer_elapsed(&timer));
  aom_usec_timer_start(&timer);
  for (int i = 0; i < run_times; ++i) {
    target_func_(inputs, &nn_config, 0, outputs_test);
  }
  aom_usec_timer_mark(&timer);
  const double time2 = static_cast<double>(aom_usec_timer_elapsed(&timer));

  printf("%d", shape->num_inputs);
  for (int layer = 0; layer < shape->num_hidden_layers; layer++)
    printf("x%d", shape->num_hidden_nodes[layer]);
  printf("x%d: ", shape->num_outputs);
  printf("%7.2f/%7.2fns (%3.2f)\n", time1, time2, time1 / time2);
}

// Neural network shapes observed in the encoder, plus synthetic shapes
// covering every (num_inputs & 7) tail and clipping branch in the kernels.
static const NN_CONFIG kShapes[] = {
  { 37, 1, 2, { 16, 24 }, {}, {} }, { 24, 24, 1, { 12 }, {}, {} },
  { 10, 16, 1, { 64 }, {}, {} },    { 12, 1, 1, { 12 }, {}, {} },
  { 12, 1, 1, { 24 }, {}, {} },     { 12, 1, 1, { 32 }, {}, {} },
  { 18, 4, 1, { 24 }, {}, {} },     { 18, 4, 1, { 32 }, {}, {} },
  { 4, 1, 1, { 16 }, {}, {} },      { 8, 1, 0, { 0 }, {}, {} },
  { 8, 4, 1, { 16 }, {}, {} },      { 8, 1, 1, { 32 }, {}, {} },
  { 9, 3, 1, { 32 }, {}, {} },      { 8, 4, 0, { 0 }, {}, {} },
  { 8, 8, 0, { 0 }, {}, {} },       { 4, 4, 1, { 8 }, {}, {} },
  { 4, 3, 0, { 64 }, {}, {} },      { 9, 5, 0, { 0 }, {}, {} },
  { 6, 5, 0, { 0 }, {}, {} },       { 3, 2, 0, { 0 }, {}, {} },
  { 13, 13, 1, { 13 }, {}, {} },    { 6, 5, 1, { 5 }, {}, {} },
  { 32, 8, 0, { 0 }, {}, {} },      { 14, 1, 1, { 16 }, {}, {} },
  { 4, 1, 1, { 8 }, {}, {} },       { 8, 1, 1, { 16 }, {}, {} },
  { 8, 7, 0, { 0 }, {}, {} },       { 16, 5, 0, { 0 }, {}, {} },
  { 12, 5, 0, { 0 }, {}, {} },      { 9, 4, 0, { 0 }, {}, {} },
  { 9, 8, 0, { 0 }, {}, {} },       { 10, 4, 0, { 0 }, {}, {} },
  { 10, 8, 0, { 0 }, {}, {} },      { 11, 12, 1, { 12 }, {}, {} },
  { 11, 8, 0, { 0 }, {}, {} },      { 12, 4, 0, { 0 }, {}, {} },
  { 12, 8, 0, { 0 }, {}, {} },      { 13, 4, 0, { 0 }, {}, {} },
  { 13, 8, 0, { 0 }, {}, {} },      { 14, 4, 0, { 0 }, {}, {} },
  { 14, 12, 1, { 8 }, {}, {} },     { 15, 4, 0, { 0 }, {}, {} },
  { 15, 8, 0, { 0 }, {}, {} },      { 8, 1, 1, { 5 }, {}, {} },
  { 4, 4, 0, { 0 }, {}, {} },       { 4, 8, 0, { 0 }, {}, {} },
  { 3, 4, 0, { 0 }, {}, {} },       { 7, 8, 0, { 0 }, {}, {} },
};

static const NN_CONFIG kPartitionBranchShapes[] = {
  { 3, 1, 2, { 16, 24 }, {}, {} },  { 4, 1, 2, { 16, 24 }, {}, {} },
  { 6, 1, 2, { 16, 24 }, {}, {} },  { 7, 1, 2, { 16, 24 }, {}, {} },
  { 11, 1, 2, { 16, 24 }, {}, {} }, { 12, 1, 2, { 16, 24 }, {}, {} },
  { 13, 1, 2, { 16, 24 }, {}, {} }, { 18, 1, 2, { 16, 24 }, {}, {} },
  { 24, 1, 2, { 16, 24 }, {}, {} }, { 25, 1, 2, { 16, 24 }, {}, {} },
  { 41, 1, 2, { 16, 24 }, {}, {} },
};

void NnPredictTest::RunNnPredictTest_all(const NN_CONFIG *const shapes,
                                         const int num_shapes, int num_iters) {
  for (int i = 0; i < num_shapes; i++) RunNnPredictTest(&shapes[i], num_iters);
}

void NnPredictTest::RunNnPredictReducePrecTest_all(
    const NN_CONFIG *const shapes, const int num_shapes) {
  for (int i = 0; i < num_shapes; i++) RunNnPredictReducePrecTest(&shapes[i]);
}

void NnPredictTest::RunNnPredictSpeedTest_all(const NN_CONFIG *const shapes,
                                              const int num_shapes,
                                              const int run_times) {
  for (int i = 0; i < num_shapes; i++)
    NnPredictTest::RunNnPredictSpeedTest(&shapes[i], run_times);
}

TEST_P(NnPredictTest, RandomValues) {
  RunNnPredictTest_all(kShapes, sizeof(kShapes) / sizeof(kShapes[0]));
}

TEST_P(NnPredictTest, PartitionBranch) {
  RunNnPredictTest_all(
      kPartitionBranchShapes,
      sizeof(kPartitionBranchShapes) / sizeof(kPartitionBranchShapes[0]), 500);
}

void NnPredictTest::RunNnPredictReducePrecBoundaryTest() {
  // Verify 0-ULP double-promotion boundary in av1_nn_output_prec_reduce():
  // std::nextafter(0.5f, 0.0f) + 0.5f rounds to 1.0f in float, whereas
  // double(std::nextafter(0.5f, 0.0f)) + 0.5 stays < 1.0 across both 4-wide
  // SIMD lanes (0..3) and scalar tail (4).
  constexpr int kNodes = 5;
  float inputs[kNodes] = { 0 };
  float w_id[kNodes * kNodes] = { 0 };
  float b_zero[kNodes] = { 0 };
  float outputs_ref[kNodes] = { 0 };
  float outputs_test[kNodes] = { 0 };
  NN_CONFIG cfg = { kNodes, kNodes, 0, { 0 }, { w_id }, { b_zero } };
  for (int i = 0; i < kNodes; ++i) {
    w_id[i * kNodes + i] = 1.0f;
  }
  const float boundary_vals[] = {
    std::nextafter(0.5f, 0.0f) / 512.0f,
    -std::nextafter(1.5f, 0.0f) / 512.0f,
  };
  for (float val : boundary_vals) {
    for (int i = 0; i < kNodes; ++i) inputs[i] = val;
    av1_nn_predict_c(inputs, &cfg, 1, outputs_ref);
    target_func_(inputs, &cfg, 1, outputs_test);
    for (int i = 0; i < kNodes; ++i) {
      ASSERT_EQ(outputs_ref[i], outputs_test[i])
          << "Boundary ReducePrec mismatch at node " << i << " val=" << val;
    }
  }
}

TEST_P(NnPredictTest, ReducePrec) {
  RunNnPredictReducePrecTest_all(kShapes, sizeof(kShapes) / sizeof(kShapes[0]));
  RunNnPredictReducePrecTest_all(
      kPartitionBranchShapes,
      sizeof(kPartitionBranchShapes) / sizeof(kPartitionBranchShapes[0]));
  RunNnPredictReducePrecBoundaryTest();
}

TEST_P(NnPredictTest, DISABLED_Speed) {
  RunNnPredictSpeedTest_all(kShapes, sizeof(kShapes) / sizeof(kShapes[0]),
                            10000000);
}

#if !CONFIG_EXCLUDE_SIMD_MISMATCH
#if HAVE_SSE3
INSTANTIATE_TEST_SUITE_P(SSE3, NnPredictTest,
                         ::testing::Values(av1_nn_predict_sse3));
#endif

#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(AVX2, NnPredictTest,
                         ::testing::Values(av1_nn_predict_avx2));
#endif

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, NnPredictTest,
                         ::testing::Values(av1_nn_predict_neon));
#endif
#endif  // !CONFIG_EXCLUDE_SIMD_MISMATCH

}  // namespace
