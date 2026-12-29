// UniStack (unistack.h): one self-attention stack over a pass's memory, query
// and readouts.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "cpu/graph.h"
#include "cpu/unistack_cpu.h"
#include "graph/unistack_run.h"
#include "replicas.h"
#include "unistack.h"
#if defined(ZTENSOR_APPLE_GPU)
#include "apple/graph.h"
#endif

namespace {

// [values 8, absent in fours | id 2 | a second id 2, of the same table |
// state 8, always there].
struct Row {
  std::array<float, 8> values{};
  std::array<bool, 2> active{};
  std::array<float, 8> state{};
  int id = 0;
  int other = -1;  // looked up in the same table
};

struct SplitLayout {
  using Input = Row;
  using StateGrad = std::array<float, 8>;
  static constexpr bool kSplitState = true;
  static constexpr std::size_t kWidth = 20, kStateOffset = 12, kState = 8;
  static constexpr std::size_t kIds = 3, kIdDim = 2, kIdSlots = 2, kIdTables = 1;
  static constexpr std::array<std::size_t, kIdSlots> kIdAt = {8, 10};
  static constexpr std::array<std::size_t, kIdSlots> kIdTable = {0, 0};

  template <typename T>
  static void put(T* row, const Row& t) {
    for (std::size_t k = 0; k < 8; ++k) {
      if (t.active[k / 4]) row[k] = t.values[k];
      row[kStateOffset + k] = t.state[k];
    }
  }
  template <typename T>
  static void put_mask(T* mask, const Row& t) {
    for (std::size_t k = 0; k < kWidth; ++k) mask[k] = k < 8 && !t.active[k / 4] ? T{0} : T{1};
  }
  template <typename T>
  static void put_write_mask(T* mask, const Row&) {
    std::fill(mask, mask + kState, T{1});
  }
  static int id(const Row& t, std::size_t slot) { return slot == 0 ? t.id : t.other; }
  template <typename T>
  static StateGrad state_grad(const T* d, const Row&) {
    StateGrad g{};
    for (std::size_t k = 0; k < kState; ++k) g[k] = static_cast<float>(d[k]);
    return g;
  }
};

std::vector<Row> rows(std::mt19937& rng, std::size_t n) {
  std::normal_distribution<float> dist(0.0f, 0.7f);
  std::vector<Row> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i].active = {true, i % 2 == 0};
    for (float& v : out[i].values) v = dist(rng);
    for (float& v : out[i].state) v = dist(rng);
    out[i].id = static_cast<int>(rng() % 3);
    out[i].other = static_cast<int>(rng() % 4) - 1;
  }
  return out;
}

// Reading the fixed part at every level, and once.
using Every = zf::UniStack<float, SplitLayout, 2, 6, 8>;
using Once = zf::UniStack<float, SplitLayout, 2, 6, 8, 5>;
// Links: a row to every earlier one of its id (0), to the one before it (1).
struct LinkedLayout : SplitLayout {
  static constexpr std::size_t kLinks = 2;
  template <typename Rows, typename Add>
  static void links(const Rows& rows, Add&& add) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        if (rows[i]->id == rows[j]->id) add(0, i, j);
      }
      if (i > 0 && i < 3) add(1, i, i - 1);
    }
  }
};
using Linked = zf::UniStack<float, LinkedLayout, 2, 6, 8, 5>;
template <typename Stack>
class UniStack : public testing::Test {};
using Stacks = testing::Types<Every, Once, Linked>;
TYPED_TEST_SUITE(UniStack, Stacks);
template <typename Stack>
using CpuOf = zf::graph::UniStackRun<zf::cpu::Graph, Stack>;
using Pass = zf::UniPass<Row>;
constexpr std::size_t kS = SplitLayout::kWidth, kH = SplitLayout::kState;
using Hidden = zf::Tensor<float, 3, kH>;

// Three passes, two jobs.
template <typename Stack>
struct RigOf {
  std::mt19937 rng{7};
  Stack stack{3};
  std::vector<std::vector<Row>> mem, query, a, b;
  RigOf() {
    stack.randomize(rng);
    mem = {rows(rng, 5), rows(rng, 2), rows(rng, 4)};
    query = {rows(rng, 2), rows(rng, 1), {}};
    a = {rows(rng, 2), rows(rng, 3), rows(rng, 2)};
    b = {rows(rng, 3), rows(rng, 1), rows(rng, 3)};
  }
  std::vector<Pass> passes(bool with_a, bool with_b) const {
    std::vector<Pass> out;
    for (std::size_t p = 0; p < mem.size(); ++p) {
      Pass one{&mem[p], &query[p], {}};
      if (with_a) one.readouts.push_back(&a[p]);
      if (with_b) one.readouts.push_back(&b[p]);
      out.push_back(one);
    }
    return out;
  }
};
const zf::UniShape kBoth{5, 2, {3, 3}, 0};

void near(const float* x, const float* y, std::size_t n, const char* what, float tol = 2e-5f) {
  for (std::size_t k = 0; k < n; ++k) ASSERT_NEAR(x[k], y[k], tol) << what << " at " << k;
}
template <typename Stack>
std::vector<float> grads_of(Stack& m) {
  std::vector<float> g;
  zf::visit_grads(m, [&](auto& t) { g.insert(g.end(), t.data(), t.data() + t.size()); });
  return g;
}

// A job run by itself reads and leaves everything as when both run: nobody
// reads the other's readouts.
TYPED_TEST(UniStack, AJobAloneIsTheJobBesideAnother) {
  using Rig = RigOf<TypeParam>;
  using Cpu = CpuOf<TypeParam>;
  Rig s;
  Cpu both, a, b;
  both.forward_batch(s.stack, kBoth, s.passes(true, true));
  a.forward_batch(s.stack, {5, 2, {3}, 0}, s.passes(true, false));
  b.forward_batch(s.stack, {5, 2, {3}, 0}, s.passes(false, true));
  for (std::size_t p = 0; p < 3; ++p) {
    near(both.memory_rows(p), a.memory_rows(p), s.mem[p].size() * kS, "memory");
    near(both.memory_rows(p), b.memory_rows(p), s.mem[p].size() * kS, "memory");
    for (std::size_t i = 0; i < s.a[p].size(); ++i) near(both.readout(0, p, i), a.readout(0, p, i), kH, "a");
    for (std::size_t i = 0; i < s.b[p].size(); ++i) near(both.readout(1, p, i), b.readout(0, p, i), kH, "b");
  }
}

// A linked row is read as much as its strength says: raised high, a row's
// change is that of the one it is linked to.
TEST(UniStackLinks, AStrengthMovesWhatIsRead) {
  using Rig = RigOf<Linked>;
  Rig s;
  zf::UniStackCpu<Linked> cpu;
  const auto readouts = [&] {
    cpu.forward_batch(s.stack, s.passes(true, true));
    const float* r = cpu.readout(0, 0, 0);
    return std::vector<float>(r, r + kH);
  };
  const std::vector<float> was = readouts();
  s.stack.visit_layers([](auto& l) {
    if constexpr (std::is_same_v<std::decay_t<decltype(l)>, Linked::Links>) l.weight().fill(0.0f);
  });
  const std::vector<float> none = readouts();
  float moved = 0.0f;
  for (std::size_t k = 0; k < kH; ++k) moved = std::max(moved, std::fabs(was[k] - none[k]));
  EXPECT_GT(moved, 1e-4f);
}

// The CPU's own forward is the graph's.
TYPED_TEST(UniStack, TheCpuForwardIsTheGraphs) {
  using Rig = RigOf<TypeParam>;
  Rig s;
  CpuOf<TypeParam> graph;
  zf::UniStackCpu<TypeParam> cpu;
  graph.forward_batch(s.stack, kBoth, s.passes(true, true));
  cpu.forward_batch(s.stack, s.passes(true, true));
  for (std::size_t p = 0; p < 3; ++p) {
    near(cpu.memory_rows(p), graph.memory_rows(p), s.mem[p].size() * kS, "memory");
    for (std::size_t i = 0; i < s.a[p].size(); ++i) near(cpu.readout(0, p, i), graph.readout(0, p, i), kH, "a");
    for (std::size_t i = 0; i < s.b[p].size(); ++i) near(cpu.readout(1, p, i), graph.readout(1, p, i), kH, "b");
  }
}

// Every other row reads every other block: a query row moves the memory, a
// memory row moves the readouts.
TYPED_TEST(UniStack, TheMemoryReadsTheQuery) {
  using Rig = RigOf<TypeParam>;
  using Cpu = CpuOf<TypeParam>;
  Rig s;
  Cpu run;
  run.forward_batch(s.stack, kBoth, s.passes(true, true));
  const std::vector<float> mem(run.memory_rows(0), run.memory_rows(0) + 5 * kS);
  const std::vector<float> out(run.readout(0, 0, 0), run.readout(0, 0, 0) + kH);
  const auto moved = [&](const float* now, const std::vector<float>& was) {
    double d = 0.0;
    for (std::size_t k = 0; k < was.size(); ++k) d += std::fabs(now[k] - was[k]);
    return d;
  };
  s.query[0][0].state[0] += 1.0f;
  run.forward_batch(s.stack, kBoth, s.passes(true, true));
  EXPECT_GT(moved(run.memory_rows(0), mem), 1e-3);
  EXPECT_GT(moved(run.readout(0, 0, 0), out), 1e-3);
}

// More room is only padding.
TYPED_TEST(UniStack, PaddingChangesNothing) {
  using Rig = RigOf<TypeParam>;
  using Cpu = CpuOf<TypeParam>;
  Rig s;
  Cpu tight, wide;
  tight.forward_batch(s.stack, kBoth, s.passes(true, true));
  wide.forward_batch(s.stack, {11, 6, {4, 7}, 0}, s.passes(true, true));
  for (std::size_t p = 0; p < 3; ++p) {
    near(tight.memory_rows(p), wide.memory_rows(p), s.mem[p].size() * kS, "memory");
    for (std::size_t i = 0; i < s.a[p].size(); ++i) near(tight.readout(0, p, i), wide.readout(0, p, i), kH, "a");
    for (std::size_t i = 0; i < s.b[p].size(); ++i) near(tight.readout(1, p, i), wide.readout(1, p, i), kH, "b");
  }
}

// The gradients on two jobs' readouts and on the memory rows.
struct Loss {
  std::vector<std::vector<Hidden>> d;
  std::vector<float> e;  // the memory's, [pass][5][kS]
  template <typename Rig>
  explicit Loss(Rig& s) : d(2, std::vector<Hidden>(3)), e(3 * 5 * kS, 0.0f) {
    std::normal_distribution<float> v(0.0f, 1.0f);
    for (std::size_t p = 0; p < 3; ++p) {
      for (std::size_t k = 0; k < kH; ++k) {
        for (std::size_t i = 0; i < s.a[p].size(); ++i) d[0][p](i, k) = v(s.rng);
        for (std::size_t i = 0; i < s.b[p].size(); ++i) d[1][p](i, k) = v(s.rng);
      }
      for (std::size_t k = 0; k < s.mem[p].size() * kS; ++k) e[p * 5 * kS + k] = v(s.rng);
    }
  }
  template <typename Rig, typename Run>
  double of(Rig& s, Run& run) const {
    run.forward_batch(s.stack, kBoth, s.passes(true, true));
    double l = 0.0;
    for (std::size_t p = 0; p < 3; ++p) {
      for (std::size_t k = 0; k < kH; ++k) {
        for (std::size_t i = 0; i < s.a[p].size(); ++i) l += run.readout(0, p, i)[k] * d[0][p](i, k);
        for (std::size_t i = 0; i < s.b[p].size(); ++i) l += run.readout(1, p, i)[k] * d[1][p](i, k);
      }
      for (std::size_t k = 0; k < s.mem[p].size() * kS; ++k) l += run.memory_rows(p)[k] * e[p * 5 * kS + k];
    }
    return l;
  }
  template <typename Rig, typename Run>
  std::vector<float> grads(Rig& s, Run& run) const {
    s.stack.zero_grad();
    of(s, run);
    for (std::size_t p = 0; p < 3; ++p) {
      for (std::size_t k = 0; k < 5 * kS; ++k) run.memory_grad(p)[k] += e[p * 5 * kS + k];
    }
    run.backward_batch(s.stack, d);
    return grads_of(s.stack);
  }
};

TYPED_TEST(UniStack, GradientsAreTheLossesFiniteDifferences) {
  using Rig = RigOf<TypeParam>;
  using Cpu = CpuOf<TypeParam>;
  Rig s;
  Cpu run;
  const Loss loss(s);
  const std::vector<float> g = loss.grads(s, run);
  std::vector<float*> w;
  std::vector<std::size_t> starts;
  zf::visit_params(s.stack, [&](auto& t) {
    starts.push_back(w.size());
    for (std::size_t k = 0; k < t.size(); ++k) w.push_back(t.data() + k);
  });
  ASSERT_EQ(w.size(), g.size());
  starts.push_back(w.size());
  // The largest gradient of every tensor.
  for (std::size_t t = 0; t + 1 < starts.size(); ++t) {
    std::size_t at = starts[t];
    for (std::size_t i = starts[t]; i < starts[t + 1]; ++i) {
      if (std::fabs(g[i]) > std::fabs(g[at])) at = i;
    }
    EXPECT_GT(std::fabs(g[at]), 0.0f) << "tensor " << t << ": no gradient reached it";
    const float keep = *w[at], eps = 5e-3f;
    *w[at] = keep + eps;
    const double up = loss.of(s, run);
    *w[at] = keep - eps;
    const double down = loss.of(s, run);
    *w[at] = keep;
    EXPECT_NEAR((up - down) / (2.0 * eps), g[at], 0.03 * std::fabs(g[at]) + 5e-3) << "tensor " << t;
  }
}

// The same loss as a step's heads: <readouts, d> + <memory rows, e>, the
// memory given to the heads padded to 8 rows.
template <typename Graph>
struct DotHeads {
  const Loss* loss;
  struct Nodes {
    std::vector<typename Graph::Node> d;
    typename Graph::Node e;
  };
  template <typename Visit>
  void visit_layers(Visit&&) {}
  typename Graph::Node build(zf::graph::UniHeadsGraph<Graph>& hg, Nodes* n) {
    auto& g = hg.g;
    auto& one = hg.jobs[0];
    EXPECT_EQ(one.m, 8);
    n->e = one.in.add(g, {one.batch * one.m, static_cast<int>(kS)});
    auto l = g.sum_all(g.mul(one.rows, n->e));
    for (auto& j : hg.jobs) {
      n->d.push_back(j.in.add(g, {j.batch * j.q, static_cast<int>(kH)}));
      l = g.add(l, g.sum_all(g.mul(j.hidden, n->d.back())));
    }
    return l;
  }
  void fill(const Nodes& n, zf::graph::GraphInputs<Graph>& in) const {
    for (std::size_t p = 0; p < 3; ++p) {
      for (std::size_t j = 0; j < 2; ++j) std::copy_n(loss->d[j][p].data(), 3 * kH, in[n.d[j]].data() + p * 3 * kH);
      std::copy_n(loss->e.data() + p * 5 * kS, 5 * kS, in[n.e].data() + p * 8 * kS);
    }
  }
  void read(const Nodes&, const zf::graph::GraphOutputs<Graph>&) const {}
};

TYPED_TEST(UniStack, AStepGivesTheBackwardsGradients) {
  using Rig = RigOf<TypeParam>;
  using Cpu = CpuOf<TypeParam>;
  Rig s;
  Cpu run;
  const Loss loss(s);
  const std::vector<float> want = loss.grads(s, run);
  s.stack.zero_grad();
  DotHeads<zf::cpu::Graph> heads{&loss};
  zf::UniShape shape = kBoth;
  shape.head_rows = 8;
  run.step_batch(s.stack, shape, s.passes(true, true), heads);
  const std::vector<float> got = grads_of(s.stack);
  for (std::size_t i = 0; i < want.size(); ++i) ASSERT_NEAR(got[i], want[i], 1e-4f + 1e-4f * std::fabs(want[i])) << i;
}

#if defined(ZTENSOR_APPLE_GPU)
TYPED_TEST(UniStack, TheGpuIsTheCpu) {
  using Rig = RigOf<TypeParam>;
  using Cpu = CpuOf<TypeParam>;
  if (!zf::apple::available()) GTEST_SKIP() << "no Metal device";
  Rig s;
  Cpu cpu;
  zf::graph::UniStackRun<zf::apple::Graph, TypeParam> gpu;
  const Loss loss(s);
  const std::vector<float> want = loss.grads(s, cpu);
  const std::vector<float> got = loss.grads(s, gpu);
  for (std::size_t p = 0; p < 3; ++p) near(gpu.memory_rows(p), cpu.memory_rows(p), s.mem[p].size() * kS, "memory", 1e-4f);
  for (std::size_t i = 0; i < want.size(); ++i) ASSERT_NEAR(got[i], want[i], 1e-3f + 1e-3f * std::fabs(want[i])) << i;
  s.stack.zero_grad();
  DotHeads<zf::apple::Graph> heads{&loss};
  zf::UniShape shape = kBoth;
  shape.head_rows = 8;
  gpu.step_batch(s.stack, shape, s.passes(true, true), heads);
  const std::vector<float> step = grads_of(s.stack);
  for (std::size_t i = 0; i < want.size(); ++i) ASSERT_NEAR(step[i], want[i], 1e-3f + 1e-3f * std::fabs(want[i])) << i;
}
#endif

}  // namespace
