// A split Layout (lowrescross_layout.h, splitlinear.h): the state at full
// width in every Q, K and V, only the fixed part projected down.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "focuscross.h"
#include "lowrescross.h"
#include "replicas.h"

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

// Two heads of 6: 2 of the fixed part's 4, 4 of the state's 8.
template <typename T>
using Low = zf::LowResCross<T, SplitLayout, 3, 4, 2, 6, 8>;
template <typename T>
using Focus = zf::FocusCross<T, SplitLayout, 3, 4, 2, 6, 8>;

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

template <typename Model>
auto grads_of(Model& m) {
  std::vector<std::vector<double>> out;
  zf::visit_grads(m, [&](auto& t) { out.emplace_back(t.data(), t.data() + t.size()); });
  return out;
}

// B is the identity at first, each head has its share of both parts, and the
// state does not reach the fixed part's share (nor the other way).
TEST(SplitState, AProjectionKeepsTheStateWhole) {
  std::mt19937 rng(1);
  zf::SplitLinear<float, 10, 8, 4, 2> p;
  p.randomize(rng);
  std::array<float, 18> x{};
  for (std::size_t k = 0; k < 18; ++k) x[k] = 0.1f * static_cast<float>(k + 1);
  std::array<float, 12> out{}, moved{};
  p.forward_into(x.data(), out.data(), 1);
  for (std::size_t h = 0; h < 2; ++h) {
    for (std::size_t k = 0; k < 4; ++k) EXPECT_FLOAT_EQ(out[h * 6 + 2 + k], x[10 + h * 4 + k]);
  }
  for (std::size_t k = 10; k < 18; ++k) x[k] += 1.0f;
  p.forward_into(x.data(), moved.data(), 1);
  for (std::size_t h = 0; h < 2; ++h) {
    for (std::size_t k = 0; k < 2; ++k) EXPECT_EQ(out[h * 6 + k], moved[h * 6 + k]);
    for (std::size_t k = 2; k < 6; ++k) EXPECT_NE(out[h * 6 + k], moved[h * 6 + k]);
  }
}

template <typename Cross>
void check_finite_differences() {
  std::mt19937 rng(11);
  Cross f(3);
  f.randomize(rng);
  std::vector<Row> qs = rows(rng, 3);
  const std::vector<Row> ms = rows(rng, 4);
  std::normal_distribution<double> dist(0.0, 1.0);
  typename Cross::Hidden wh;
  for (std::size_t i = 0; i < wh.size(); ++i) wh.data()[i] = dist(rng);
  std::vector<double> wm(4 * SplitLayout::kWidth);
  for (double& v : wm) v = dist(rng);
  const auto loss = [&] {
    f.forward(qs, ms);
    const auto h = f.readout_of(0);
    double l = 0.0;
    for (std::size_t i = 0; i < h.size(); ++i) l += h.data()[i] * wh.data()[i];
    for (std::size_t i = 0; i < wm.size(); ++i) l += f.memory_rows(0)[i] * wm[i];
    return l;
  };
  f.zero_grad();
  loss();
  for (std::size_t i = 0; i < wm.size(); ++i) f.memory_grad(0)[i] += wm[i];
  const auto d_state = f.backward(wh);
  const auto grads = grads_of(f);
  std::vector<double*> at;
  std::vector<double> want;
  std::size_t tensor = 0;
  zf::visit_params(f, [&](auto& t) {
    const std::size_t step = std::max<std::size_t>(1, t.size() / 5);
    for (std::size_t i = tensor % step; i < t.size(); i += step) {
      at.push_back(t.data() + i);
      want.push_back(grads[tensor][i]);
    }
    ++tensor;
  });
  ASSERT_EQ(tensor, grads.size());
  for (std::size_t s = 0; s < at.size(); ++s) {
    const double v = *at[s], h = 1e-5;
    *at[s] = v + h;
    f.visit_layers([](auto&) {});  // the weights moved
    const double up = loss();
    *at[s] = v - h;
    f.visit_layers([](auto&) {});
    const double down = loss();
    *at[s] = v;
    f.visit_layers([](auto&) {});
    const double num = (up - down) / (2 * h);
    EXPECT_NEAR(want[s], num, 1e-4 * std::max(1.0, std::abs(num))) << "parameter slot " << s;
  }
  for (std::size_t q = 0; q < qs.size(); ++q) {
    for (std::size_t k = 0; k < 8; ++k) {
      float& slot = qs[q].state[k];
      const float v = slot, h = 1e-3f;
      slot = v + h;
      const double up = loss();
      slot = v - h;
      const double down = loss();
      slot = v;
      const double num = (up - down) / (2.0 * h);
      EXPECT_NEAR(d_state[q][k], num, 2e-3 * std::max(1.0, std::abs(num))) << q << " " << k;
    }
  }
}

TEST(SplitState, LowResGradientsMatchFiniteDifferences) { check_finite_differences<Low<double>>(); }
TEST(SplitState, FocusGradientsMatchFiniteDifferences) { check_finite_differences<Focus<double>>(); }

#if defined(ZTENSOR_APPLE_GPU)
void expect_same(const std::vector<std::vector<double>>& want, const std::vector<std::vector<double>>& got) {
  ASSERT_EQ(want.size(), got.size());
  for (std::size_t t = 0; t < want.size(); ++t) {
    double top = 1.0;
    for (double v : want[t]) top = std::max(top, std::abs(v));
    for (std::size_t i = 0; i < want[t].size(); ++i) ASSERT_NEAR(got[t][i], want[t][i], 2e-3 * top) << t << " " << i;
  }
}

template <typename Cross>
void check_gpu() {
  if (!zf::apple::available()) GTEST_SKIP() << "no Metal device";
  std::mt19937 rng(13);
  Cross cpu(3);
  cpu.randomize(rng);
  Cross gpu = cpu;
  cpu.set_device(zf::LowResDevice::kCpu);
  gpu.set_device(zf::LowResDevice::kApple);
  const std::vector<std::vector<Row>> qs = {rows(rng, 3), rows(rng, 2), rows(rng, 1)};
  const std::vector<std::vector<Row>> ms = {rows(rng, 4), rows(rng, 0), rows(rng, 2)};
  std::vector<zf::LowResPass<Row>> passes;
  for (std::size_t b = 0; b < 3; ++b) passes.push_back({&qs[b], &ms[b]});
  cpu.forward_batch(passes);
  gpu.forward_batch(passes);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<typename Cross::Hidden> d(3);
  for (std::size_t b = 0; b < 3; ++b) {
    const auto hc = cpu.readout_of(b), hg = gpu.readout_of(b);
    for (std::size_t i = 0; i < hc.size(); ++i) EXPECT_NEAR(hg.data()[i], hc.data()[i], 1e-4f);
    for (std::size_t i = 0; i < qs[b].size() * 8; ++i) d[b].data()[i] = dist(rng);
    for (std::size_t i = 0; i < ms[b].size() * SplitLayout::kWidth; ++i) {
      const float v = dist(rng);
      cpu.memory_grad(b)[i] += v;
      gpu.memory_grad(b)[i] += v;
    }
  }
  cpu.zero_grad();
  gpu.zero_grad();
  const auto sc = cpu.backward_batch(d), sg = gpu.backward_batch(d);
  expect_same(grads_of(cpu), grads_of(gpu));
  for (std::size_t b = 0; b < 3; ++b) {
    for (std::size_t i = 0; i < sc[b].size(); ++i) {
      for (std::size_t k = 0; k < 8; ++k) EXPECT_NEAR(sg[b][i][k], sc[b][i][k], 1e-3f);
    }
  }
}

TEST(SplitState, LowResOnTheGpuMatchesTheCpu) { check_gpu<Low<float>>(); }
TEST(SplitState, FocusOnTheGpuMatchesTheCpu) { check_gpu<Focus<float>>(); }

// The memories' cache, on both.
TEST(SplitState, SharedMemoriesOnTheGpuMatchTheCpu) {
  if (!zf::apple::available()) GTEST_SKIP() << "no Metal device";
  std::mt19937 rng(17);
  Low<float> cpu(2);
  cpu.randomize(rng);
  Low<float> gpu = cpu;
  cpu.set_device(zf::LowResDevice::kCpu);
  gpu.set_device(zf::LowResDevice::kApple);
  const std::vector<Row> m0 = rows(rng, 4), m1 = rows(rng, 2), q0 = rows(rng, 3), q1 = rows(rng, 2);
  std::vector<Low<float>::Hidden> d(2);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (std::size_t i = 0; i < 24; ++i) d[0].data()[i] = dist(rng);
  for (std::size_t i = 0; i < 16; ++i) d[1].data()[i] = dist(rng);
  for (Low<float>* c : {&cpu, &gpu}) {
    c->set_memories({&m0, &m1});
    c->forward_shared({&q0, &q1}, {1, 0});
    c->zero_grad();
    c->backward_batch(d);
    c->backward_memories();
  }
  for (std::size_t b = 0; b < 2; ++b) {
    const auto hc = cpu.readout_of(b), hg = gpu.readout_of(b);
    for (std::size_t i = 0; i < hc.size(); ++i) EXPECT_NEAR(hg.data()[i], hc.data()[i], 1e-4f);
  }
  expect_same(grads_of(cpu), grads_of(gpu));
}
#endif

}  // namespace
