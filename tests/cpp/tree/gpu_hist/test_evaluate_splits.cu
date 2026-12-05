/**
 * Copyright 2020-2026, XGBoost contributors
 *
 * Property-based tests for the GPU split evaluator. Each test generates random nodes from a
 * sequence of seeds, evaluates them on the device, and checks properties that hold for any
 * input. A failure reports the seed through SCOPED_TRACE.
 */
#include <gtest/gtest.h>
#include <thrust/copy.h>  // for copy

#include <algorithm>  // for is_permutation, max, shuffle
#include <cmath>      // for isnan, isfinite, ldexp, abs
#include <cstdint>    // for uint32_t, uint64_t, int32_t
#include <limits>     // for numeric_limits
#include <map>        // for map
#include <numeric>    // for iota
#include <optional>   // for optional
#include <random>     // for mt19937_64, uniform_int_distribution, bernoulli_distribution
#include <string>     // for string, to_string
#include <vector>     // for vector

#include "../../../../src/common/categorical.h"  // for Decision, UseOneHot
#include "../../../../src/tree/driver.h"         // for IsValidExpandEntry
#include "../../../../src/tree/gpu_hist/evaluate_splits.cuh"
#include "../../../../src/tree/split_gain.h"  // for CalcGain, IsValidSplit, ThresholdLossChange
#include "../../helpers.h"                    // for MakeCUDACtx

namespace xgboost::tree {
namespace {
constexpr std::uint32_t kCases = 256;
constexpr auto kCat = FeatureType::kCategorical;
constexpr auto kNum = FeatureType::kNumerical;

// Per-target gradient sums.
using GradientSum = std::vector<GradientPairInt64>;

class Rng {
  std::mt19937_64 engine_;

 public:
  explicit Rng(std::uint64_t seed) : engine_{seed} {}
  // Uniform in [lo, hi].
  std::int32_t Int(std::int32_t lo, std::int32_t hi) {
    return std::uniform_int_distribution<std::int32_t>{lo, hi}(engine_);
  }
  bool Coin(double p) { return std::bernoulli_distribution{p}(engine_); }
  template <typename T>
  T Pick(std::vector<T> const& values) {
    return values[this->Int(0, static_cast<std::int32_t>(values.size()) - 1)];
  }
  template <typename It>
  void Shuffle(It first, It last) {
    std::shuffle(first, last, engine_);
  }
};

struct NodeCase {
  bst_node_t nidx;
  std::vector<bst_feature_t> feature_set;  // sorted
  GradientSum parent;                      // [n_targets]
  std::vector<GradientPairInt64> hist;     // [n_targets, n_bins]
};

struct Case {
  TrainParam param;
  bst_target_t n_targets{1};
  std::vector<GradientQuantiser> roundings;  // [n_targets]
  std::vector<std::uint32_t> cut_ptrs;
  std::vector<float> cut_values;
  std::vector<FeatureType> ftypes;
  bool is_dense{false};
  std::vector<NodeCase> nodes;

  [[nodiscard]] bst_feature_t Features() const { return cut_ptrs.size() - 1; }
  [[nodiscard]] bst_bin_t Bins() const { return cut_values.size(); }
  [[nodiscard]] bst_bin_t Begin(bst_feature_t f) const { return cut_ptrs[f]; }
  [[nodiscard]] bst_bin_t End(bst_feature_t f) const { return cut_ptrs[f + 1]; }
  [[nodiscard]] bst_bin_t FeatureBins(bst_feature_t f) const { return End(f) - Begin(f); }
  [[nodiscard]] SplitKind Kind(bst_feature_t f) const {
    if (ftypes[f] != kCat) {
      return SplitKind::kNumerical;
    }
    return common::UseOneHot(FeatureBins(f), param.max_cat_to_onehot) ? SplitKind::kOneHot
                                                                      : SplitKind::kPartition;
  }
  // Number of categories a partition split may place on the side without missing values.
  [[nodiscard]] bst_bin_t MaxPartitionSize(bst_feature_t f) const {
    return std::min(FeatureBins(f), param.max_cat_threshold) - 1;
  }
  [[nodiscard]] GradientPairInt64 Bin(NodeCase const& node, bst_target_t t, bst_bin_t b) const {
    return node.hist[t * Bins() + b];
  }
  [[nodiscard]] GradientSum Sum(NodeCase const& node, std::vector<bst_bin_t> const& bins) const {
    GradientSum out(n_targets);
    for (bst_target_t t = 0; t < n_targets; ++t) {
      for (auto b : bins) {
        out[t] += Bin(node, t, b);
      }
    }
    return out;
  }
  [[nodiscard]] std::vector<bst_bin_t> FeatureBinIdx(bst_feature_t f) const {
    std::vector<bst_bin_t> bins(FeatureBins(f));
    std::iota(bins.begin(), bins.end(), Begin(f));
    return bins;
  }
  [[nodiscard]] GradientSum Observed(NodeCase const& node, bst_feature_t f) const {
    return Sum(node, FeatureBinIdx(f));
  }
};

GradientSum Plus(GradientSum a, GradientSum const& b) {
  for (std::size_t t = 0; t < a.size(); ++t) {
    a[t] += b[t];
  }
  return a;
}
GradientSum Minus(GradientSum a, GradientSum const& b) {
  for (std::size_t t = 0; t < a.size(); ++t) {
    a[t] = a[t] - b[t];
  }
  return a;
}
GradientSum Missing(Case const& c, NodeCase const& node, bst_feature_t f) {
  return Minus(node.parent, c.Observed(node, f));
}
bool IsZero(GradientSum const& sum) {
  return std::all_of(sum.cbegin(), sum.cend(), [](auto g) { return g == GradientPairInt64{}; });
}

enum class Scenario {
  kGeneral,
  // A single categorical feature with a single target, no regularization and no missing
  // values. Sorting categories by -G/H finds the optimal partition in this setting.
  kPartitionOnly,
};

/**
 * @brief Generate nodes from random rows, so for every feature the bins plus the missing
 *        values add up to the parent sum. Gradients are small integers quantised with
 *        power-of-two scales, making all fixed-point values exact.
 */
Case GenerateCase(std::uint32_t seed, Scenario scenario = Scenario::kGeneral) {
  Rng rng{seed};
  Case c;
  bool general = scenario == Scenario::kGeneral;
  if (general) {
    c.n_targets = rng.Coin(0.05) ? 33 : rng.Pick<bst_target_t>({1, 1, 2, 3});
    using S = std::string;
    c.param.UpdateAllowUnknown(Args{{"min_child_weight", rng.Pick<S>({"0", "0", "1", "3"})},
                                    {"reg_lambda", rng.Pick<S>({"0", "1"})},
                                    {"reg_alpha", rng.Pick<S>({"0", "0", "0.5"})},
                                    {"max_delta_step", rng.Pick<S>({"0", "0", "0.7"})},
                                    {"max_cat_to_onehot", rng.Pick<S>({"1", "4", "70"})},
                                    {"max_cat_threshold", rng.Pick<S>({"1", "2", "3", "64"})}});
  } else {
    c.param.UpdateAllowUnknown(
        Args{{"min_child_weight", "0"}, {"reg_lambda", "0"}, {"max_cat_to_onehot", "1"}});
  }
  // Different scales for each target.
  for (bst_target_t t = 0; t < c.n_targets; ++t) {
    auto k = 16 + static_cast<int>(t % 3);
    c.roundings.emplace_back(GradientPairPrecise{std::ldexp(1.0, k), std::ldexp(1.0, k)},
                             GradientPairPrecise{std::ldexp(1.0, -k), std::ldexp(1.0, -k)});
  }
  c.is_dense = rng.Coin(general ? 0.2 : 0.5);

  // A duplicated feature copies the type, the bins, and the rows of an earlier feature.
  auto n_features = general ? rng.Int(1, 4) : 1;
  std::vector<std::int32_t> dup_of(n_features, -1);
  std::vector<double> missing(n_features, 0.0);
  c.cut_ptrs = {0};
  for (std::int32_t f = 0; f < n_features; ++f) {
    FeatureType type;
    bst_bin_t n_bins;
    if (f > 0 && rng.Coin(0.2)) {
      dup_of[f] = rng.Int(0, f - 1);
      type = c.ftypes[dup_of[f]];
      n_bins = c.FeatureBins(dup_of[f]);
      missing[f] = missing[dup_of[f]];
    } else if (general) {
      type = rng.Coin(0.5) ? kCat : kNum;
      n_bins = rng.Pick<bst_bin_t>({0, 1, 2, 2, 3, 3, 4, 5, 8, 31, 32, 33, 65});
      if (c.is_dense) {
        n_bins = std::max(n_bins, 1);
      } else {
        missing[f] = rng.Pick<double>({0.0, 0.2, 0.5});
      }
    } else {
      type = kCat;
      n_bins = rng.Int(2, 8);
    }
    for (bst_bin_t i = 0; i < n_bins; ++i) {
      // Category labels, or strictly increasing numerical cuts.
      c.cut_values.push_back(type == kCat ? i : i + 1);
    }
    c.cut_ptrs.push_back(c.cut_values.size());
    c.ftypes.push_back(type);
  }

  std::vector<bst_node_t> nidx(16);
  std::iota(nidx.begin(), nidx.end(), 0);
  rng.Shuffle(nidx.begin(), nidx.end());
  auto n_nodes = general ? rng.Int(1, 3) : 1;
  for (std::int32_t i = 0; i < n_nodes; ++i) {
    NodeCase node{nidx[i], {}, GradientSum(c.n_targets), {}};
    node.hist.resize(c.n_targets * c.Bins());
    auto p_sample = general ? rng.Pick<double>({1.0, 1.0, 0.6, 0.0}) : 1.0;
    for (bst_feature_t f = 0; f < c.Features(); ++f) {
      if (rng.Coin(p_sample)) {
        node.feature_set.push_back(f);
      }
    }
    auto n_rows = rng.Coin(0.03) ? 0 : rng.Int(1, 40);
    // When all rows share one gradient, every split has zero gain.
    bool constant = general && rng.Coin(0.05);
    GradientSum gpair(c.n_targets);
    for (std::int32_t r = 0; r < n_rows; ++r) {
      for (bst_target_t t = 0; t < c.n_targets && (r == 0 || !constant); ++t) {
        GradientPairPrecise g{static_cast<double>(rng.Int(-4, 4)),
                              static_cast<double>(rng.Int(general ? 0 : 1, 4))};
        gpair[t] = c.roundings[t].ToFixedPoint(g);
      }
      for (bst_target_t t = 0; t < c.n_targets; ++t) {
        node.parent[t] += gpair[t];
      }
      // Position of the row within each feature, -1 for missing.
      std::vector<bst_bin_t> pos(n_features, -1);
      for (std::int32_t f = 0; f < n_features; ++f) {
        if (dup_of[f] >= 0) {
          pos[f] = pos[dup_of[f]];
        } else if (c.FeatureBins(f) > 0 && !rng.Coin(missing[f])) {
          pos[f] = rng.Int(0, c.FeatureBins(f) - 1);
        }
        if (pos[f] >= 0) {
          for (bst_target_t t = 0; t < c.n_targets; ++t) {
            node.hist[t * c.Bins() + c.Begin(f) + pos[f]] += gpair[t];
          }
        }
      }
    }
    c.nodes.push_back(std::move(node));
  }
  return c;
}

struct Result {
  GPUExpandEntry entry;
  // Empty without a split.
  GradientSum left_sum;
  GradientSum right_sum;
  std::vector<float> base_weight;
  std::vector<float> left_weight;
  std::vector<float> right_weight;
  std::vector<CatWordT> cats;

  [[nodiscard]] bool HasSplit() const { return !left_sum.empty(); }
};

// Run the device evaluator. The evaluator is reused across cases, as in training.
class Harness {
  Context const* ctx_;
  GPUHistEvaluator evaluator_;
  dh::device_vector<GradientQuantiser> roundings_;
  dh::device_vector<std::uint32_t> cut_ptrs_;
  dh::device_vector<float> cut_values_;
  dh::device_vector<FeatureType> ftypes_;
  dh::device_vector<GradientPairInt64> data_;
  dh::device_vector<bst_feature_t> feature_sets_;
  dh::device_vector<EvaluateSplitInputs> inputs_;
  EvaluateSplitSharedInputs shared_;

  void Upload(Case const& c) {
    roundings_ = c.roundings;
    cut_ptrs_ = c.cut_ptrs;
    cut_values_ = c.cut_values;
    ftypes_ = c.ftypes;
    std::vector<GradientPairInt64> h_data;
    std::vector<bst_feature_t> h_fsets;
    std::size_t max_active = 0;
    for (auto const& node : c.nodes) {
      h_data.insert(h_data.end(), node.parent.cbegin(), node.parent.cend());
      h_data.insert(h_data.end(), node.hist.cbegin(), node.hist.cend());
      h_fsets.insert(h_fsets.end(), node.feature_set.cbegin(), node.feature_set.cend());
      max_active = std::max(max_active, node.feature_set.size());
    }
    data_ = h_data;
    feature_sets_ = h_fsets;
    std::vector<EvaluateSplitInputs> h_inputs;
    auto d_data = dh::ToSpan(data_);
    auto d_fsets = dh::ToSpan(feature_sets_);
    std::size_t data_offset = 0, fset_offset = 0;
    for (auto const& node : c.nodes) {
      auto parent = d_data.subspan(data_offset, c.n_targets);
      auto hist = d_data.subspan(data_offset + c.n_targets, node.hist.size());
      auto fset = d_fsets.subspan(fset_offset, node.feature_set.size());
      h_inputs.push_back({node.nidx, 0, parent, fset, hist});
      data_offset += parent.size() + hist.size();
      fset_offset += fset.size();
    }
    inputs_ = h_inputs;

    bst_bin_t max_cats = 0;
    bool has_cat = false;
    for (bst_feature_t f = 0; f < c.Features(); ++f) {
      if (c.ftypes[f] == kCat) {
        has_cat = true;
        max_cats = std::max(max_cats, c.FeatureBins(f));
      }
    }
    auto cat_storage_size =
        has_cat ? common::CatBitField::ComputeStorageSize(std::max(max_cats, 1)) : 0;
    evaluator_.Reset(ctx_, dh::ToSpan(cut_ptrs_), c.Bins(), dh::ToSpan(ftypes_), has_cat, c.param,
                     c.n_targets);
    shared_ = EvaluateSplitSharedInputs{dh::ToSpan(roundings_),
                                        dh::ToSpan(cut_ptrs_),
                                        cut_values_.data().get(),
                                        dh::ToSpan(ftypes_),
                                        cat_storage_size,
                                        c.Bins(),
                                        static_cast<bst_feature_t>(max_active),
                                        EvalParam{c.param},
                                        c.is_dense};
  }

 public:
  explicit Harness(Context const* ctx) : ctx_{ctx} {}

  std::vector<Result> Evaluate(Case const& c) {
    this->Upload(c);
    dh::device_vector<GPUExpandEntry> d_out(c.nodes.size());
    bst_node_t max_nidx = 0;
    for (auto const& node : c.nodes) {
      max_nidx = std::max(max_nidx, node.nidx);
    }
    evaluator_.EvaluateSplits(ctx_, dh::ToSpan(inputs_), shared_, max_nidx, dh::ToSpan(d_out));
    evaluator_.CopyToHost(ctx_, 0, max_nidx);
    std::vector<GPUExpandEntry> h_out(d_out.size());
    thrust::copy(d_out.cbegin(), d_out.cend(), h_out.begin());
    ctx_->CUDACtx()->Stream().Sync();

    auto weights = evaluator_.GetHostNodeWeights();
    auto to_vec = [](auto s) {
      return std::vector<std::remove_cv_t<typename decltype(s)::element_type>>(s.cbegin(),
                                                                               s.cend());
    };
    std::vector<Result> results(c.nodes.size());
    for (std::size_t i = 0; i < c.nodes.size(); ++i) {
      auto& r = results[i];
      auto const& node = c.nodes[i];
      r.entry = h_out[i];
      r.base_weight = to_vec(weights.Base(node.nidx));
      if (r.entry.child_sum.empty()) {
        continue;
      }
      // The child sum is for the child without missing values.
      GradientSum child(r.entry.child_sum.size());
      dh::CopyDeviceSpanToVector(&child, r.entry.child_sum);
      auto with_missing = Minus(node.parent, child);
      bool left_has_missing = r.entry.split.dir == kLeftDir;
      r.left_sum = left_has_missing ? with_missing : child;
      r.right_sum = left_has_missing ? child : with_missing;
      r.left_weight = to_vec(weights.Left(node.nidx));
      r.right_weight = to_vec(weights.Right(node.nidx));
      if (r.entry.split.IsCategorical()) {
        r.cats = to_vec(evaluator_.GetHostNodeCats(node.nidx));
      }
    }
    return results;
  }

  // Node-local sorted bin indices with shape [n_nodes, n_bins].
  std::vector<bst_bin_t> Sort(Case const& c) {
    this->Upload(c);
    auto sorted = evaluator_.SortHistogram(ctx_, dh::ToSpan(inputs_), shared_);
    std::vector<bst_bin_t> h_sorted(sorted.size());
    dh::CopyDeviceSpanToVector(&h_sorted, sorted);
    ctx_->CUDACtx()->Stream().Sync();
    return h_sorted;
  }
};

// Host-side scoring of candidate splits, using the same gain and weight functions as the
// device.
class Reference {
  Case const& c_;
  TreeEvaluator tree_evaluator_;
  TreeEvaluator::SplitEvaluator<EvalParam> evaluator_;
  EvalParam param_;

  [[nodiscard]] GradientPairPrecise ToFloat(bst_target_t t, GradientPairInt64 g) const {
    return c_.roundings[t].ToFloatingPoint(g);
  }

 public:
  explicit Reference(Case const& c)
      : c_{c},
        tree_evaluator_{c.param, c.Features(), DeviceOrd::CPU(), c.n_targets},
        evaluator_{tree_evaluator_.GetEvaluator<EvalParam>()},
        param_{c.param} {}

  [[nodiscard]] double ParentGain(NodeCase const& node) const {
    double gain = 0;
    for (bst_target_t t = 0; t < c_.n_targets; ++t) {
      auto p = ToFloat(t, node.parent[t]);
      gain += CalcGain(param_, p.GetGrad(), p.GetHess());
    }
    return gain;
  }

  // Loss change of a split with the given left child, -inf for an invalid split.
  [[nodiscard]] float LossChange(NodeCase const& node, bst_feature_t f,
                                 GradientSum const& left) const {
    double gain = 0, left_hess = 0, right_hess = 0;
    for (bst_target_t t = 0; t < c_.n_targets; ++t) {
      auto l = ToFloat(t, left[t]);
      auto r = ToFloat(t, node.parent[t] - left[t]);
      left_hess += l.GetHess();
      right_hess += r.GetHess();
      gain += evaluator_.CalcTargetSplitGain(param_, node.nidx, f, t, c_.n_targets == 1, l, r);
    }
    auto loss_chg = static_cast<float>(gain - this->ParentGain(node));
    if (!IsValidSplit(param_, left_hess, right_hess, c_.n_targets) || !std::isfinite(loss_chg)) {
      return -std::numeric_limits<float>::infinity();
    }
    return loss_chg;
  }

  [[nodiscard]] float Threshold(NodeCase const& node, float loss_chg) const {
    return ThresholdLossChange(loss_chg, this->ParentGain(node), c_.n_targets);
  }

  /**
   * @brief Best loss change over the candidates of the node's features, nullopt without a
   *        valid candidate.
   *
   * Candidates are:
   * - numerical: a threshold between bins, missing values on either side.
   * - one-hot: one category against the rest, missing values on either side.
   * - partition: the first or last s categories in the sorted order, 1 <= s <= max size,
   *   with missing values on the other side. The first ones go right, the last ones left.
   */
  [[nodiscard]] std::optional<float> BestLossChange(NodeCase const& node,
                                                    common::Span<bst_bin_t const> sorted) const {
    auto best = -std::numeric_limits<float>::infinity();
    for (auto f : node.feature_set) {
      auto missing = Missing(c_, node, f);
      auto observed = c_.Observed(node, f);
      auto bins = c_.FeatureBinIdx(f);
      auto n = static_cast<bst_bin_t>(bins.size());
      auto try_left = [&](GradientSum const& left) {
        best = std::max(best, this->LossChange(node, f, left));
      };
      switch (c_.Kind(f)) {
        case SplitKind::kNumerical: {
          for (bst_bin_t i = 0; i <= n; ++i) {
            auto below = c_.Sum(node, {bins.begin(), bins.begin() + i});
            try_left(below);
            try_left(Plus(below, missing));
          }
          break;
        }
        case SplitKind::kOneHot: {
          for (auto b : bins) {
            auto cat = c_.Sum(node, {b});
            try_left(Minus(node.parent, cat));
            try_left(Minus(observed, cat));
          }
          break;
        }
        case SplitKind::kPartition: {
          std::vector<bst_bin_t> order(sorted.data() + c_.Begin(f), sorted.data() + c_.End(f));
          for (bst_bin_t s = 1; s <= c_.MaxPartitionSize(f); ++s) {
            auto first = c_.Sum(node, {order.begin(), order.begin() + s});
            try_left(Minus(node.parent, first));
            try_left(c_.Sum(node, {order.end() - s, order.end()}));
          }
          break;
        }
      }
    }
    if (best == -std::numeric_limits<float>::infinity()) {
      return std::nullopt;
    }
    return this->Threshold(node, best);
  }

  // Score used to sort categories for partition-based splits.
  [[nodiscard]] double SortKey(NodeCase const& node, bst_bin_t b) const {
    if (c_.n_targets == 1) {
      return evaluator_.CalcWeightCat(ToFloat(0, c_.Bin(node, 0, b)));
    }
    // Projection of the category weight onto the parent weight.
    double score = 0;
    for (bst_target_t t = 0; t < c_.n_targets; ++t) {
      score += evaluator_.CalcWeightCat(ToFloat(t, node.parent[t])) *
               evaluator_.CalcWeightCat(ToFloat(t, c_.Bin(node, t, b)));
    }
    return score;
  }

  [[nodiscard]] float Weight(NodeCase const& node, bst_target_t t, GradientPairInt64 g) const {
    return evaluator_.CalcWeight(node.nidx, t, param_, ToFloat(t, g));
  }
  [[nodiscard]] double Hess(GradientSum const& sum) const {
    double hess = 0;
    for (bst_target_t t = 0; t < c_.n_targets; ++t) {
      hess += ToFloat(t, sum[t]).GetHess();
    }
    return hess;
  }
};

// Whether rows in the bin go to the left child, following the prediction rules.
bool GoesLeft(Case const& c, Result const& r, bst_bin_t bin) {
  auto f = r.entry.findex;
  if (r.entry.split.IsCategorical()) {
    return common::Decision(common::Span<CatWordT const>{r.cats}, c.cut_values[bin]);
  }
  // Bin b holds values in [cut[b - 1], cut[b]).
  auto value = bin == c.Begin(f) ? c.cut_values[bin] - 1.0f : c.cut_values[bin - 1];
  return value < r.entry.fvalue;
}

// Whether two features have the same kind and histogram, which means equal gains.
bool SameFeature(Case const& c, NodeCase const& node, bst_feature_t a, bst_feature_t b) {
  if (c.Kind(a) != c.Kind(b) || c.FeatureBins(a) != c.FeatureBins(b)) {
    return false;
  }
  for (bst_target_t t = 0; t < c.n_targets; ++t) {
    for (bst_bin_t i = 0; i < c.FeatureBins(a); ++i) {
      if (!(c.Bin(node, t, c.Begin(a) + i) == c.Bin(node, t, c.Begin(b) + i))) {
        return false;
      }
    }
  }
  return true;
}

void ExpectLossNear(float actual, float expected, double parent_gain) {
  EXPECT_NEAR(actual, expected, 1e-5 * (1.0 + std::abs(parent_gain)));
}

void ExpectWeightNear(float actual, float expected) {
  EXPECT_NEAR(actual, expected, 1e-6 * (1.0 + std::abs(expected)));
}

// Run the check on generated cases, stopping at the first failing seed.
template <typename Fn>
void ForEachCase(Fn&& fn, Scenario scenario = Scenario::kGeneral) {
  auto ctx = MakeCUDACtx(0);
  Harness harness{&ctx};
  for (std::uint32_t seed = 0; seed < kCases; ++seed) {
    SCOPED_TRACE("seed: " + std::to_string(seed));
    auto c = GenerateCase(seed, scenario);
    fn(c, &harness);
    if (::testing::Test::HasFailure()) {
      return;
    }
  }
}

// Same as ForEachCase, with the evaluation result of each node.
template <typename Fn>
void ForEachNode(Fn&& fn, Scenario scenario = Scenario::kGeneral) {
  ForEachCase(
      [&](Case const& c, Harness* harness) {
        auto results = harness->Evaluate(c);
        for (std::size_t i = 0; i < c.nodes.size(); ++i) {
          fn(c, c.nodes[i], results[i]);
        }
      },
      scenario);
}
}  // anonymous namespace

// The reported split is a valid split of the node: its description routes the rows to the
// reported child sums, and the reported gain, Hessians, and weights follow from these sums.
TEST(GpuHistEvaluator, SplitIsConsistent) {
  ForEachNode([](Case const& c, NodeCase const& node, Result const& r) {
    Reference ref{c};
    for (bst_target_t t = 0; t < c.n_targets; ++t) {
      ExpectWeightNear(r.base_weight[t], ref.Weight(node, t, node.parent[t]));
    }
    if (!r.HasSplit()) {
      EXPECT_EQ(r.entry.findex, -1);
      EXPECT_FALSE(IsValidExpandEntry(r.entry, c.param, 2));
      EXPECT_EQ(r.entry.left_hess, ref.Hess(node.parent));
      EXPECT_EQ(r.entry.right_hess, 0.0);
      return;
    }
    auto f = static_cast<bst_feature_t>(r.entry.findex);
    auto const& fset = node.feature_set;
    ASSERT_TRUE(std::binary_search(fset.cbegin(), fset.cend(), f));
    ASSERT_EQ(r.entry.split.kind, c.Kind(f));
    ASSERT_EQ(std::isnan(r.entry.fvalue), r.entry.split.IsCategorical());

    EXPECT_EQ(Plus(r.left_sum, r.right_sum), node.parent);
    bool missing_left = r.entry.split.dir == kLeftDir;
    std::vector<bst_bin_t> left_bins, right_bins;
    for (auto b : c.FeatureBinIdx(f)) {
      (GoesLeft(c, r, b) ? left_bins : right_bins).push_back(b);
    }
    auto routed_left = c.Sum(node, left_bins);
    if (missing_left) {
      routed_left = Plus(routed_left, Missing(c, node, f));
    }
    EXPECT_EQ(routed_left, r.left_sum);

    if (r.entry.split.kind == SplitKind::kOneHot) {
      EXPECT_EQ(right_bins.size(), 1);
    } else if (r.entry.split.kind == SplitKind::kPartition) {
      auto n_selected = static_cast<bst_bin_t>((missing_left ? right_bins : left_bins).size());
      EXPECT_GE(n_selected, 1);
      EXPECT_LE(n_selected, c.MaxPartitionSize(f));
    }

    ExpectLossNear(r.entry.split.loss_chg, ref.Threshold(node, ref.LossChange(node, f, r.left_sum)),
                   ref.ParentGain(node));
    EXPECT_EQ(r.entry.left_hess, ref.Hess(r.left_sum));
    EXPECT_EQ(r.entry.right_hess, ref.Hess(r.right_sum));
    for (bst_target_t t = 0; t < c.n_targets; ++t) {
      ExpectWeightNear(r.left_weight[t], ref.Weight(node, t, r.left_sum[t]));
      ExpectWeightNear(r.right_weight[t], ref.Weight(node, t, r.right_sum[t]));
    }
  });
}

// The evaluator finds the best candidate split, and reports no split if there's no valid
// candidate.
TEST(GpuHistEvaluator, SplitIsOptimal) {
  ForEachCase([](Case const& c, Harness* harness) {
    auto sorted = harness->Sort(c);
    auto results = harness->Evaluate(c);
    Reference ref{c};
    for (std::size_t i = 0; i < c.nodes.size(); ++i) {
      auto const& node = c.nodes[i];
      common::Span<bst_bin_t const> node_sorted;
      if (!sorted.empty()) {
        node_sorted = common::Span{sorted}.subspan(i * c.Bins(), c.Bins());
      }
      auto best = ref.BestLossChange(node, node_sorted);
      ASSERT_EQ(results[i].HasSplit(), best.has_value());
      if (best) {
        ExpectLossNear(results[i].entry.split.loss_chg, *best, ref.ParentGain(node));
      }
      // Rounding errors don't produce a positive gain.
      if (best == 0.0f) {
        EXPECT_EQ(results[i].entry.split.loss_chg, 0.0f);
      }
    }
  });
}

// With a single target and without regularization, some optimal partition is a threshold on
// the sorted categories. Compare with all partitions of the categories.
TEST(GpuHistEvaluator, PartitionIsOptimal) {
  ForEachNode(
      [](Case const& c, NodeCase const& node, Result const& r) {
        Reference ref{c};
        auto best = -std::numeric_limits<float>::infinity();
        auto bins = c.FeatureBinIdx(0);
        for (std::uint32_t mask = 0; mask < (1u << bins.size()); ++mask) {
          std::vector<bst_bin_t> left;
          for (std::size_t i = 0; i < bins.size(); ++i) {
            if (mask & (1u << i)) {
              left.push_back(bins[i]);
            }
          }
          best = std::max(best, ref.LossChange(node, 0, c.Sum(node, left)));
        }
        if (best == -std::numeric_limits<float>::infinity()) {
          return;
        }
        ASSERT_TRUE(r.HasSplit());
        auto parent_gain = ref.ParentGain(node);
        EXPECT_GE(r.entry.split.loss_chg,
                  ref.Threshold(node, best) - 1e-5 * (1.0 + std::abs(parent_gain)));
      },
      Scenario::kPartitionOnly);
}

// Gain ties between features go to the lowest feature index.
TEST(GpuHistEvaluator, TieBreak) {
  ForEachNode([](Case const& c, NodeCase const& node, Result const& r) {
    if (!r.HasSplit()) {
      return;
    }
    auto chosen = static_cast<bst_feature_t>(r.entry.findex);
    for (auto f : node.feature_set) {
      if (f < chosen) {
        EXPECT_FALSE(SameFeature(c, node, f, chosen)) << "feature: " << f;
      }
    }
  });
}

// Without missing values for the chosen feature, the default direction is right for
// numerical splits and left for categorical splits.
TEST(GpuHistEvaluator, DefaultDirection) {
  ForEachNode([](Case const& c, NodeCase const& node, Result const& r) {
    if (!r.HasSplit() || !IsZero(Missing(c, node, r.entry.findex))) {
      return;
    }
    auto f = r.entry.findex;
    switch (r.entry.split.kind) {
      case SplitKind::kNumerical: {
        EXPECT_EQ(r.entry.split.dir, kRightDir);
        break;
      }
      case SplitKind::kOneHot: {
        EXPECT_EQ(r.entry.split.dir, kLeftDir);
        break;
      }
      case SplitKind::kPartition: {
        // A max_cat_threshold below the number of categories makes the two directions
        // consider different partitions.
        if (c.param.max_cat_threshold >= c.FeatureBins(f)) {
          EXPECT_EQ(r.entry.split.dir, kLeftDir);
        }
        break;
      }
    }
  });
}

// Categories of each partition-based feature are sorted by their score, ties by the bin
// index.
TEST(GpuHistEvaluator, SortHistogram) {
  ForEachCase([](Case const& c, Harness* harness) {
    auto sorted = harness->Sort(c);
    std::vector<bst_feature_t> partition_features;
    for (bst_feature_t f = 0; f < c.Features(); ++f) {
      if (c.Kind(f) == SplitKind::kPartition && c.FeatureBins(f) > 0) {
        partition_features.push_back(f);
      }
    }
    ASSERT_EQ(sorted.empty(), partition_features.empty());
    if (sorted.empty()) {
      return;
    }
    ASSERT_EQ(sorted.size(), c.nodes.size() * c.Bins());
    Reference ref{c};
    for (std::size_t i = 0; i < c.nodes.size(); ++i) {
      auto const& node = c.nodes[i];
      for (auto f : partition_features) {
        auto first = sorted.cbegin() + i * c.Bins() + c.Begin(f);
        std::vector<bst_bin_t> order(first, first + c.FeatureBins(f));
        auto bins = c.FeatureBinIdx(f);
        ASSERT_TRUE(std::is_permutation(order.cbegin(), order.cend(), bins.cbegin()));
        for (std::size_t k = 1; k < order.size(); ++k) {
          auto prev = ref.SortKey(node, order[k - 1]);
          auto curr = ref.SortKey(node, order[k]);
          EXPECT_TRUE(prev < curr || (prev == curr && order[k - 1] < order[k]))
              << "node: " << i << " feature: " << f << " position: " << k;
        }
      }
    }
  });
}

// The generated cases exercise every kind of split, both default directions, and the edge
// cases checked by the other tests.
TEST(GpuHistEvaluator, GeneratorCoverage) {
  std::map<std::string, std::int32_t> counts;
  ForEachNode([&](Case const& c, NodeCase const& node, Result const& r) {
    if (node.feature_set.empty()) {
      counts["empty feature set"]++;
    }
    if (!r.HasSplit()) {
      counts["no split"]++;
      return;
    }
    if (r.entry.split.loss_chg == 0.0f) {
      counts["zero gain"]++;
    }
    auto f = static_cast<bst_feature_t>(r.entry.findex);
    auto dir = r.entry.split.dir == kLeftDir ? "/left" : "/right";
    switch (r.entry.split.kind) {
      case SplitKind::kNumerical: {
        counts[std::string{"numerical"} + dir]++;
        break;
      }
      case SplitKind::kOneHot: {
        counts[std::string{"one-hot"} + dir]++;
        break;
      }
      case SplitKind::kPartition: {
        counts[std::string{"partition"} + dir]++;
        if (c.param.max_cat_threshold < c.FeatureBins(f)) {
          counts["partition/limited by max_cat_threshold"]++;
        }
        break;
      }
    }
    if (c.n_targets > 1) {
      counts["multi-target"]++;
    }
    if (c.n_targets > dh::WarpThreads()) {
      counts["more targets than warp threads"]++;
    }
    if (c.FeatureBins(f) > dh::WarpThreads()) {
      counts["more bins than warp threads"]++;
    }
    for (auto g : node.feature_set) {
      if (g > f && SameFeature(c, node, f, g)) {
        counts["tie"]++;
      }
    }
  });
  for (auto key :
       {"empty feature set", "no split", "numerical/left", "numerical/right", "one-hot/left",
        "one-hot/right", "partition/left", "partition/right",
        "partition/limited by max_cat_threshold", "multi-target", "more targets than warp threads",
        "more bins than warp threads", "tie", "zero gain"}) {
    EXPECT_GT(counts[key], 0) << key;
  }
}
}  // namespace xgboost::tree
