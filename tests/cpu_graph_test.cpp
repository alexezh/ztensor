// zf::cpu against the CPU library: the backend graph's ops, autodiff and a
// whole step, checked against what ztensor computes by hand. The Apple
// backend's tests (apple_graph_test.cpp) are the same cases on the GPU; the
// two backends share the builders (graph/).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "cpu/graph.h"
#include "graph/nn.h"
#include "graph/lowrescross.h"
#include "layers.h"
#include "loss.h"
#include "lowrescross.h"

namespace {

namespace cg = zf::graph;
using zf::cpu::Buffer;
using zf::cpu::Graph;
using zf::cpu::Node;

std::vector<float> random_values(std::size_t n, std::mt19937& rng, float scale = 1.0f) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (float& x : v) x = d(rng);
  return v;
}

Buffer buffer_of(const std::vector<float>& v) {
  Buffer b(v.size());
  std::copy(v.begin(), v.end(), b.data());
  return b;
}

void expect_near(const float* got, const float* want, std::size_t n, double tol, const char* what) {
  for (std::size_t i = 0; i < n; ++i) {
    const double scale = std::max(1.0, std::fabs(static_cast<double>(want[i])));
    ASSERT_NEAR(got[i], want[i], tol * scale) << what << " [" << i << "]";
  }
}

TEST(CpuGraph, RunsElementwiseAndReductions) {
  Graph g;
  const Node a = g.input({2, 3});
  const Node b = g.input({3});
  const Node y = g.sum(g.mul(g.add(a, b), g.constant(2.0)), {-1});
  Buffer ab = buffer_of({1, 2, 3, 4, 5, 6}), bb = buffer_of({10, 20, 30}), out(2);
  g.run({{a, ab}, {b, bb}}, {{y, out}});
  EXPECT_FLOAT_EQ(out.data()[0], 2 * (11 + 22 + 33));
  EXPECT_FLOAT_EQ(out.data()[1], 2 * (14 + 25 + 36));
  EXPECT_EQ(g.shape(y), (zf::cpu::Shape{2, 1}));
}

TEST(CpuGraph, OneHotZeroesOutOfRangeIds) {
  Graph g;
  const Node ids = g.input_ints({4});
  const Node hot = g.one_hot(ids, 3);
  Buffer ib(4, Buffer::Type::kInt), out(12);
  const int v[4] = {0, 2, -1, 3};
  for (int i = 0; i < 4; ++i) ib.ints()[i] = v[i];
  g.run({{ids, ib}}, {{hot, out}});
  const float want[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < 12; ++i) EXPECT_EQ(out.data()[i], want[i]) << i;
}

// gather picks rows, and its gradient adds into each row once per pick.
TEST(CpuGraph, GatherPicksRowsAndAddsTheirGradients) {
  Graph g;
  const Node a = g.input({3, 2});
  const Node ids = g.input_ints({4});
  const Node dy = g.input({4, 2});
  const Node y = g.gather(a, ids, 0);
  const Node da = g.gradients(g.sum_all(g.mul(y, dy)), {a})[0];
  Buffer ab = buffer_of({1, 2, 3, 4, 5, 6}), ib(4, Buffer::Type::kInt), db = buffer_of({1, 1, 2, 2, 3, 3, 4, 4});
  const int v[4] = {2, 0, 2, 1};
  for (int i = 0; i < 4; ++i) ib.ints()[i] = v[i];
  Buffer out(8), dout(6);
  g.run({{a, ab}, {ids, ib}, {dy, db}}, {{y, out}, {da, dout}});
  const float want[8] = {5, 6, 1, 2, 5, 6, 3, 4};
  for (int i = 0; i < 8; ++i) EXPECT_EQ(out.data()[i], want[i]) << i;
  const float dwant[6] = {2, 2, 4, 4, 4, 4};
  for (int i = 0; i < 6; ++i) EXPECT_EQ(dout.data()[i], dwant[i]) << i;
}

// A tensor the loss does not depend on gets a zero gradient.
TEST(CpuGraph, UnusedInputsGetZeroGradients) {
  Graph g;
  const Node a = g.input({2});
  const Node unused = g.input({3});
  const std::vector<Node> d = g.gradients(g.sum_all(g.square(a)), {a, unused});
  Buffer ab = buffer_of({1, 2}), ub = buffer_of({5, 6, 7}), da(2), du = buffer_of({9, 9, 9});
  g.run({{a, ab}, {unused, ub}}, {{d[0], da}, {d[1], du}});
  EXPECT_FLOAT_EQ(da.data()[0], 2.0f);
  EXPECT_FLOAT_EQ(da.data()[1], 4.0f);
  for (int i = 0; i < 3; ++i) EXPECT_EQ(du.data()[i], 0.0f) << i;
}

// y = linear(masked_layer_norm(x)), loss = sum(y * dy): forward and every
// gradient against zf::LayerNorm and zf::Linear.
TEST(CpuGraph, MaskedNormAndLinearMatchTheCpuLayers) {
  constexpr std::size_t kRows = 7, kIn = 24, kOut = 10;
  std::mt19937 rng(3);
  zf::LayerNorm<float, kIn> ln;
  zf::Linear<float, kIn, kOut> lin;
  std::mt19937_64 init(4);
  lin.randomize(init);
  for (std::size_t i = 0; i < kIn; ++i) {
    ln.gamma()(i) = 1.0f + 0.3f * std::sin(static_cast<float>(i));
    ln.beta()(i) = 0.2f * std::cos(static_cast<float>(i));
  }
  const std::vector<float> x = random_values(kRows * kIn, rng, 2.0f);
  std::vector<float> mask(kRows * kIn);
  for (std::size_t r = 0; r < kRows; ++r) {
    for (std::size_t k = 0; k < kIn; ++k) mask[r * kIn + k] = (k + r) % 3 != 0 ? 1.0f : 0.0f;
  }
  for (std::size_t k = 0; k < kIn; ++k) mask[2 * kIn + k] = 0.0f;
  const std::vector<float> dy = random_values(kRows * kOut, rng);

  std::vector<zf::LayerNorm<float, kIn>::RowStats> stats(kRows);
  std::vector<float> xn(kRows * kIn), y(kRows * kOut), dxn(kRows * kIn, 0.0f), dx(kRows * kIn, 0.0f);
  ln.stats_rows(x.data(), mask.data(), kRows, stats.data());
  ln.forward_rows_from(stats.data(), x.data(), xn.data(), kRows, mask.data());
  lin.forward_into(xn.data(), y.data(), kRows);
  ln.zero_grad();
  lin.zero_grad();
  lin.backward_into(xn.data(), dy.data(), dxn.data(), kRows);
  ln.backward_rows_from(stats.data(), x.data(), dxn.data(), dx.data(), kRows, mask.data());

  Graph g;
  const Node xi = g.input({kRows, kIn}), mi = g.input({kRows, kIn}), dyi = g.input({kRows, kOut});
  const Node gamma = g.input({kIn}), beta = g.input({kIn}), w = g.input({kOut, kIn}), b = g.input({kOut});
  const Node yo = cg::linear(g, cg::masked_layer_norm(g, xi, mi, gamma, beta), w, b);
  const Node loss = g.sum_all(g.mul(yo, dyi));
  const std::vector<Node> d = g.gradients(loss, {xi, gamma, beta, w, b});
  Buffer gamma_b(kIn), beta_b(kIn), w_b(kOut * kIn), b_b(kOut);
  std::copy(ln.gamma().data(), ln.gamma().data() + kIn, gamma_b.data());
  std::copy(ln.beta().data(), ln.beta().data() + kIn, beta_b.data());
  std::copy(lin.weight().data(), lin.weight().data() + kOut * kIn, w_b.data());
  std::copy(lin.bias().data(), lin.bias().data() + kOut, b_b.data());
  Buffer y_b(kRows * kOut), dx_b(kRows * kIn), dg_b(kIn), db_b(kIn), dw_b(kOut * kIn), dbias_b(kOut);
  g.run({{xi, buffer_of(x)}, {mi, buffer_of(mask)}, {dyi, buffer_of(dy)}, {gamma, gamma_b}, {beta, beta_b},
         {w, w_b}, {b, b_b}},
        {{yo, y_b}, {d[0], dx_b}, {d[1], dg_b}, {d[2], db_b}, {d[3], dw_b}, {d[4], dbias_b}});

  expect_near(y_b.data(), y.data(), y.size(), 1e-5, "y");
  expect_near(dx_b.data(), dx.data(), dx.size(), 1e-4, "dx");
  expect_near(dg_b.data(), ln.gamma_grad().data(), kIn, 1e-4, "dgamma");
  expect_near(db_b.data(), ln.beta_grad().data(), kIn, 1e-4, "dbeta");
  expect_near(dw_b.data(), lin.weight_grad().data(), kOut * kIn, 1e-4, "dW");
  expect_near(dbias_b.data(), lin.bias_grad().data(), kOut, 1e-4, "db");
}

// The losses and the clipped step match ztensor's own.
TEST(CpuGraph, LossesAndClippedSgdMatchZf) {
  std::mt19937 rng(7);
  constexpr int kRows = 5, kClasses = 4;
  const std::vector<float> logits = random_values(kRows * kClasses, rng, 2.0f);
  const std::vector<int> labels = {0, 3, 1, 2, 3};
  std::vector<float> hot(kRows * kClasses, 0.0f);
  for (int r = 0; r < kRows; ++r) hot[r * kClasses + labels[r]] = 1.0f;
  std::vector<float> ce(kRows);
  Graph g;
  const Node l = g.input({kRows, kClasses}), t = g.input({kRows, kClasses});
  const Node ce_node = g.softmax_ce(l, t);
  const Node dce = g.gradients(g.sum_all(ce_node), {l})[0];
  Buffer lb = buffer_of(logits), tb = buffer_of(hot), out(kRows), dout(kRows * kClasses);
  g.run({{l, lb}, {t, tb}}, {{ce_node, out}, {dce, dout}});
  for (int r = 0; r < kRows; ++r) {
    zf::Tensor<float, static_cast<std::size_t>(kClasses)> row;
    for (int c = 0; c < kClasses; ++c) row(static_cast<std::size_t>(c)) = logits[r * kClasses + c];
    zf::Tensor<float, static_cast<std::size_t>(kClasses)> drow;
    zf::Tensor<float, static_cast<std::size_t>(kClasses)>* none = nullptr;
    ce[r] = static_cast<float>(zf::softmax_ce(row, static_cast<std::size_t>(labels[r]),
                                              static_cast<std::size_t>(kClasses), &drow));
    EXPECT_NEAR(out.data()[r], ce[r], 1e-5) << r;
    for (int c = 0; c < kClasses; ++c) {
      EXPECT_NEAR(dout.data()[r * kClasses + c], drow(static_cast<std::size_t>(c)), 1e-5) << r << "," << c;
    }
    (void)none;
  }
  // clipped_sgd: p - lr min(1, max_norm/|g|) g.
  const Node p = g.input({3}), gp = g.input({3});
  const Node lr = g.input({1}), mn = g.input({1});
  const Node upd = cg::clipped_sgd(g, {p}, {gp}, lr, mn)[0];
  Buffer pb = buffer_of({1.0f, -2.0f, 3.0f}), gb = buffer_of({3.0f, 4.0f, 0.0f}), lrb = buffer_of({0.1f}), mnb = buffer_of({2.0f});
  Buffer ub(3);
  g.run({{p, pb}, {gp, gb}, {lr, lrb}, {mn, mnb}}, {{upd, ub}});
  const float norm = 5.0f, step = 0.1f * std::min(1.0f, 2.0f / norm);
  const float want[3] = {1.0f - step * 3.0f, -2.0f - step * 4.0f, 3.0f};
  for (int i = 0; i < 3; ++i) EXPECT_NEAR(ub.data()[i], want[i], 1e-6) << i;
}

// attention() against a double-precision reference: the context, and the
// gradient on q, k and v by central differences of that reference.
TEST(CpuGraph, AttentionMatchesAReferenceWithPaddedKeys) {
  constexpr int kBatch = 2, kNq = 3, kNk = 4, kHeads = 2, kDim = 4, kHd = kHeads * kDim;
  const int valid[kBatch] = {4, 2};
  std::mt19937 rng(5);
  const std::vector<float> q = random_values(kBatch * kNq * kHd, rng);
  const std::vector<float> k = random_values(kBatch * kNk * kHd, rng);
  const std::vector<float> v = random_values(kBatch * kNk * kHd, rng);
  const std::vector<float> dc = random_values(kBatch * kNq * kHd, rng);
  std::vector<float> bias(kBatch * kNk, 0.0f);
  for (int b = 0; b < kBatch; ++b) {
    for (int j = valid[b]; j < kNk; ++j) bias[b * kNk + j] = -1e9f;
  }
  const auto reference = [&](const std::vector<double>& qd, const std::vector<double>& kd,
                             const std::vector<double>& vd, std::vector<double>* ctx) {
    double loss = 0.0;
    ctx->assign(q.size(), 0.0);
    for (int b = 0; b < kBatch; ++b) {
      for (int h = 0; h < kHeads; ++h) {
        for (int i = 0; i < kNq; ++i) {
          std::vector<double> p(valid[b]);
          double top = -1e300, sum = 0.0;
          for (int j = 0; j < valid[b]; ++j) {
            double s = 0.0;
            for (int d = 0; d < kDim; ++d) {
              s += qd[(b * kNq + i) * kHd + h * kDim + d] * kd[(b * kNk + j) * kHd + h * kDim + d];
            }
            p[j] = s / std::sqrt(static_cast<double>(kDim));
            top = std::max(top, p[j]);
          }
          for (double& x : p) sum += x = std::exp(x - top);
          for (int d = 0; d < kDim; ++d) {
            double c = 0.0;
            for (int j = 0; j < valid[b]; ++j) c += p[j] / sum * vd[(b * kNk + j) * kHd + h * kDim + d];
            const std::size_t at = (b * kNq + i) * kHd + h * kDim + d;
            (*ctx)[at] = c;
            loss += c * dc[at];
          }
        }
      }
    }
    return loss;
  };

  Graph g;
  const Node qi = g.input({kBatch * kNq, kHd}), ki = g.input({kBatch * kNk, kHd}), vi = g.input({kBatch * kNk, kHd});
  const Node bi = g.input({kBatch, 1, 1, kNk}), dci = g.input({kBatch * kNq, kHd});
  const Node ctx = cg::attention(g, qi, ki, vi, bi, kBatch, kNq, kNk, kHeads);
  const std::vector<Node> d = g.gradients(g.sum_all(g.mul(ctx, dci)), {qi, ki, vi});
  Buffer ctx_b(q.size()), dq_b(q.size()), dk_b(k.size()), dv_b(v.size());
  g.run({{qi, buffer_of(q)}, {ki, buffer_of(k)}, {vi, buffer_of(v)}, {bi, buffer_of(bias)}, {dci, buffer_of(dc)}},
        {{ctx, ctx_b}, {d[0], dq_b}, {d[1], dk_b}, {d[2], dv_b}});

  std::vector<double> qd(q.begin(), q.end()), kd(k.begin(), k.end()), vd(v.begin(), v.end()), want;
  reference(qd, kd, vd, &want);
  for (std::size_t i = 0; i < want.size(); ++i) ASSERT_NEAR(ctx_b.data()[i], want[i], 1e-5) << "ctx " << i;
  const auto check = [&](std::vector<double>* x, const Buffer& grad, const char* what) {
    std::vector<double> scratch;
    for (std::size_t i = 0; i < x->size(); ++i) {
      const double keep = (*x)[i], h = 1e-5;
      (*x)[i] = keep + h;
      const double up = reference(qd, kd, vd, &scratch);
      (*x)[i] = keep - h;
      const double down = reference(qd, kd, vd, &scratch);
      (*x)[i] = keep;
      ASSERT_NEAR(grad.data()[i], (up - down) / (2 * h), 1e-4) << what << " " << i;
    }
  };
  check(&qd, dq_b, "dq");
  check(&kd, dk_b, "dk");
  check(&vd, dv_b, "dv");
}

// --- a whole step on the CPU graph against the hand-written CPU path ---

// A toy row: two groups of four values, either present or absent, each with
// four slots of state, and one learned id. Row: [values 8 | id 2 | state 8].
struct ToyRow {
  std::array<float, 8> values{};
  std::array<bool, 2> active{};
  int id = -1;
};

struct ToyLayout {
  using Input = ToyRow;
  struct StateGrad {
    std::array<float, 4> a{}, b{};
  };
  static constexpr std::size_t kWidth = 18, kStateOffset = 10, kState = 8;
  static constexpr std::size_t kIds = 8, kIdDim = 2, kIdSlots = 1;
  static constexpr std::array<std::size_t, 1> kIdAt{8};
  template <typename T>
  static void put(T* row, const Input& t) {
    for (int g = 0; g < 2; ++g) {
      for (int k = 0; k < 4; ++k) row[g * 4 + k] = t.active[g] ? t.values[g * 4 + k] : T{};
    }
  }
  template <typename T>
  static void put_mask(T* mask, const Input& t) {
    for (int g = 0; g < 2; ++g) {
      for (int k = 0; k < 4; ++k) mask[g * 4 + k] = t.active[g] ? T{1} : T{};
    }
  }
  template <typename T>
  static void put_write_mask(T* mask, const Input&) {
    for (std::size_t k = 0; k < kState; ++k) mask[k] = T{1};
  }
  static int id(const Input& t, std::size_t) { return t.id; }
  template <typename T>
  static StateGrad state_grad(const T* d, const Input&) {
    StateGrad g;
    for (std::size_t k = 0; k < 4; ++k) {
      g.a[k] = static_cast<float>(d[k]);
      g.b[k] = static_cast<float>(d[4 + k]);
    }
    return g;
  }
};

using Cross = zf::LowResCross<float, ToyLayout, 3, 4, 2, 4, 8>;

ToyRow random_row(std::mt19937& rng, bool active) {
  std::normal_distribution<float> d(0.0f, 1.0f);
  ToyRow r;
  for (float& v : r.values) v = d(rng);
  r.active = {active, active};
  r.id = static_cast<int>(rng() % 8);
  return r;
}

// Heads on the CPU graph: a linear head on query row 0 against a target
// (squared error), and a pointer from row 1 into the memory (softmax cross
// entropy over the pass's rows).
struct CpuToyHeads {
  using Node = zf::cpu::Node;
  static constexpr int kM = 4;  // the model's M
  zf::Linear<float, ToyLayout::kState, 3> head;
  zf::LowResPointer<float, ToyLayout, kM, 4> pointer;
  std::vector<std::array<float, 3>> y;
  std::vector<std::size_t> target, items;
  std::vector<std::array<float, 3>> got;
  std::vector<std::array<float, CpuToyHeads::kM>> got_logits;

  template <typename Visit>
  void visit_layers(Visit&& visit) {
    visit(head);
    visit(pointer);
  }
  struct Nodes {
    Node live, y, hot, bias, out, logits;
  };
  Node build(zf::graph::HeadsGraph<zf::cpu::Graph>& hg, Nodes* n) {
    zf::cpu::Graph& g = hg.g;
    const int b = hg.batch, h = static_cast<int>(ToyLayout::kState);
    const Node hw = hg.params.next(), hb = hg.params.next();
    const Node aw = hg.params.next(), ab = hg.params.next(), bw = hg.params.next(), bb = hg.params.next();
    const Node h3 = g.reshape(hg.hidden, {b, hg.q, h});
    const Node r0 = g.reshape(g.slice(h3, 1, 0, 1), {b, h}), r1 = g.reshape(g.slice(h3, 1, 1, 1), {b, h});
    n->live = hg.in.add(g, {b, 1});
    n->y = hg.in.add(g, {b, 3});
    n->hot = hg.in.add(g, {b, hg.m});
    n->bias = hg.in.add(g, {b, hg.m});
    n->out = cg::linear(g, r0, hw, hb);
    hg.out.add(g, n->out);
    const Node mse = g.sum_all(g.mul(n->live, g.sum(g.square(g.sub(n->out, n->y)), {-1})));
    const Node qa = g.reshape(cg::linear(g, r1, aw, ab), {b, 1, 4});
    const Node keys = g.reshape(cg::linear(g, hg.rows, bw, bb), {b, hg.m, 4});
    const Node logits = g.reshape(g.matmul(qa, g.transpose(keys, 1, 2)), {b, hg.m});
    n->logits = logits;
    hg.out.add(g, logits);
    const Node ce = g.sum_all(g.softmax_ce(g.add(logits, n->bias), n->hot));
    return g.add(mse, ce);
  }
  void fill(const Nodes& n, zf::graph::GraphInputs<zf::cpu::Graph>& in) const {
    for (std::size_t b = 0; b < y.size(); ++b) {
      in[n.live].data()[b] = 1.0f;
      for (std::size_t k = 0; k < 3; ++k) in[n.y].data()[b * 3 + k] = y[b][k];
      in[n.hot].data()[b * kM + target[b]] = 1.0f;
      for (std::size_t j = items[b]; j < kM; ++j) in[n.bias].data()[b * kM + j] = -1e9f;
    }
  }
  void read(const Nodes& n, const zf::graph::GraphOutputs<zf::cpu::Graph>& out) {
    got.resize(y.size());
    got_logits.resize(y.size());
    for (std::size_t b = 0; b < y.size(); ++b) {
      for (std::size_t k = 0; k < 3; ++k) got[b][k] = out[n.out].data()[b * 3 + k];
      for (int k = 0; k < kM; ++k) got_logits[b][static_cast<std::size_t>(k)] = out[n.logits].data()[b * kM + k];
    }
  }
};

template <typename Model>
std::vector<std::vector<float>> grads_of(Model& model) {
  std::vector<std::vector<float>> out;
  zf::visit_grads(model, [&](auto& t) { out.emplace_back(t.data(), t.data() + t.size()); });
  return out;
}

void expect_same_grads(const std::vector<std::vector<float>>& want, const std::vector<std::vector<float>>& got) {
  ASSERT_EQ(want.size(), got.size());
  for (std::size_t t = 0; t < want.size(); ++t) {
    float top = 0.0f;
    for (float v : want[t]) top = std::max(top, std::fabs(v));
    for (std::size_t i = 0; i < want[t].size(); ++i) {
      EXPECT_NEAR(got[t][i], want[t][i], 2e-3 * std::max(1.0f, top)) << "tensor " << t << " [" << i << "]";
    }
  }
}

TEST(CpuGraph, AStepOnTheCpuMatchesTheHandWrittenCpu) {
  std::mt19937 rng(9);
  Cross hand(2), step(2);
  hand.randomize(rng);
  step = hand;
  hand.set_device(zf::LowResDevice::kCpu);
  step.set_device(zf::LowResDevice::kCpu);
  CpuToyHeads hc;
  hc.head.randomize(rng);
  hc.pointer.randomize(rng);
  CpuToyHeads hs = hc;
  std::vector<std::vector<ToyRow>> queries, memory;
  const std::size_t nm[3] = {3, 2, 1};
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (std::size_t b = 0; b < 3; ++b) {
    queries.push_back({random_row(rng, true), random_row(rng, b != 1)});
    memory.emplace_back();
    for (std::size_t j = 0; j < nm[b]; ++j) memory.back().push_back(random_row(rng, j % 2 == 0));
    hc.y.push_back({dist(rng), dist(rng), dist(rng)});
    hc.target.push_back(b % nm[b]);
    hc.items.push_back(nm[b]);
  }
  hs.y = hc.y;
  hs.target = hc.target;
  hs.items = hc.items;
  std::vector<zf::LowResPass<ToyRow>> passes;
  for (std::size_t b = 0; b < 3; ++b) passes.push_back({&queries[b], &memory[b]});
  for (auto* m : {&hand, &step}) m->zero_grad();
  hc.visit_layers([](auto& l) { l.zero_grad(); });
  hs.visit_layers([](auto& l) { l.zero_grad(); });

  // The hand-written CPU path: forward, the heads, backward.
  hand.forward_batch(passes);
  std::vector<Cross::Hidden> d(3);
  std::vector<std::array<float, 3>> want(3);
  std::vector<std::array<float, CpuToyHeads::kM>> want_logits(3);
  for (std::size_t b = 0; b < 3; ++b) {
    const Cross::Hidden h = hand.readout_of(b);
    Cross::Readout r0, r1;
    for (std::size_t k = 0; k < ToyLayout::kState; ++k) {
      r0(k) = h(0, k);
      r1(k) = h(1, k);
    }
    const auto out = hc.head.forward(r0);
    zf::Tensor<float, 3> d_out;
    for (std::size_t k = 0; k < 3; ++k) {
      want[b][k] = out(k);
      d_out(k) = 2.0f * (out(k) - hc.y[b][k]);
    }
    const auto logits = hc.pointer.forward(hand, r1, b);
    for (int j = 0; j < CpuToyHeads::kM; ++j) want_logits[b][static_cast<std::size_t>(j)] = j < static_cast<int>(nm[b]) ? logits(static_cast<std::size_t>(j)) : 0.0f;
    zf::Tensor<float, CpuToyHeads::kM> d_logits{};
    zf::softmax_ce(logits, hc.target[b], hc.items[b], &d_logits);
    const auto g0 = hc.head.backward(r0, d_out);
    const auto g1 = hc.pointer.backward(hand, r1, d_logits, b);
    for (std::size_t k = 0; k < ToyLayout::kState; ++k) {
      d[b](0, k) = g0(k);
      d[b](1, k) = g1(k);
    }
  }
  hand.backward_batch(d);

  // The same step through the CPU graph.
  ASSERT_FALSE(step.steps_on_gpu(passes.size()));
  step.step_batch(passes, hs);
  EXPECT_EQ(step.ran_on(), zf::LowResDevice::kCpu);
  for (std::size_t b = 0; b < 3; ++b) {
    for (std::size_t k = 0; k < 3; ++k) EXPECT_NEAR(hs.got[b][k], want[b][k], 1e-5) << b;
    for (int k = 0; k < CpuToyHeads::kM; ++k) {
      EXPECT_NEAR(hs.got_logits[b][static_cast<std::size_t>(k)], want_logits[b][static_cast<std::size_t>(k)], 1e-4)
          << "logits " << b << "," << k;
    }
  }
  expect_same_grads(grads_of(hand), grads_of(step));
  expect_same_grads(grads_of(hc), grads_of(hs));
  EXPECT_THROW(step.backward_batch(d), std::logic_error);
}

}  // namespace
