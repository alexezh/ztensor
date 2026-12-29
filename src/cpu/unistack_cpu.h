#pragma once

// UniStack's forward on the CPU, for a decision or a few: no graph, no
// padding, no backward. (The CPU's graph, cpu/graph.h, is the reference: it
// recomputes the backward with every run.) Training is the graph's.
//
// A batch's rows are stacked, so each projection is one product over all of
// them; attention runs per pass, on that pass's rows.

#include <algorithm>
#include <cstddef>
#include <vector>

#include "lowres_attention.h"
#include "lowrescross_layout.h"
#include "unistack.h"

namespace zf {

template <typename Stack>
class UniStackCpu {
 public:
  using Layout = typename Stack::Layout;
  using Input = typename Stack::Input;
  using Pass = UniPass<Input>;
  static constexpr std::size_t kStream = Layout::kWidth, kFixed = Layout::kStateOffset, kState = Layout::kState;
  static constexpr std::size_t kRow = Stack::kRow, kEmbed = Stack::kEmbed, HD = Stack::HD;

  void forward_batch(const Stack& stack, const std::vector<Pass>& passes) {
    at_.clear();
    std::size_t n = 0;
    for (const Pass& p : passes) {
      Spans s;
      s.from = n;
      s.shared = p.memory->size() + (p.query != nullptr ? p.query->size() : 0);
      n += s.shared;
      for (const auto* r : p.readouts) {
        s.jobs.push_back({n, r->size()});
        n += r->size();
      }
      at_.push_back(std::move(s));
    }
    rows_.assign(n * kStream, 0.0f);
    mask_.assign(n * kStream, 0.0f);
    write_.assign(n * kState, 0.0f);
    std::size_t row = 0;
    const auto put = [&](const std::vector<Input>& block) {
      for (const Input& t : block) put_row(stack, row++, t);
    };
    for (const Pass& p : passes) {
      put(*p.memory);
      if (p.query != nullptr) put(*p.query);
      for (const auto* r : p.readouts) put(*r);
    }
    if (n == 0) return;
    if constexpr (Stack::kStrengths > 0) find_links(passes);
    // What the levels read: the rows, or their facts read once.
    std::vector<float>* x = &rows_;
    if constexpr (kEmbed > 0) {
      std::vector<float> facts(n * kFixed), fmask(n * kFixed), normed(n * kFixed), e(n * kEmbed);
      for (std::size_t i = 0; i < n; ++i) {
        std::copy_n(rows_.data() + i * kStream, kFixed, facts.data() + i * kFixed);
        std::copy_n(mask_.data() + i * kStream, kFixed, fmask.data() + i * kFixed);
      }
      stack.embed().n.forward_rows(facts.data(), normed.data(), n, fmask.data());
      stack.embed().e.forward_into(normed.data(), e.data(), n);
      x_.resize(n * kRow);
      for (std::size_t i = 0; i < n; ++i) {
        std::copy_n(e.data() + i * kEmbed, kEmbed, x_.data() + i * kRow);
        std::copy_n(rows_.data() + i * kStream + kFixed, kState, x_.data() + i * kRow + kEmbed);
      }
      x = &x_;
    }
    xn_.resize(n * kRow);
    for (auto* b : {&q_, &k_, &v_, &ctx_}) b->resize(n * HD);
    u_.resize(n * kState);
    f_.resize(n * Stack::kFfn);
    for (const auto& l : stack.layers()) {
      norm(l.n1, *x, n);
      l.q.forward_into(xn_.data(), q_.data(), n);
      l.k.forward_into(xn_.data(), k_.data(), n);
      l.v.forward_into(xn_.data(), v_.data(), n);
      for (std::size_t b = 0; b < at_.size(); ++b) attend(at_[b], b, l);
      l.o.forward_into(ctx_.data(), u_.data(), n);
      write(x, n);
      norm(l.n2, *x, n);
      l.f1.forward_into(xn_.data(), f_.data(), n);
      for (float& a : f_) a = std::max(a, 0.0f);
      l.f2.forward_into(f_.data(), u_.data(), n);
      write(x, n);
    }
    if constexpr (kEmbed > 0) {
      for (std::size_t i = 0; i < n; ++i) {
        std::copy_n(x_.data() + i * kRow + kEmbed, kState, rows_.data() + i * kStream + kFixed);
      }
    }
  }

  // --- the batch just run: as UniStackRun's ---

  const float* readout(std::size_t j, std::size_t b, std::size_t i) const {
    return rows_.data() + (at_.at(b).jobs.at(j).from + i) * kStream + kFixed;
  }
  const float* memory_rows(std::size_t b) const { return rows_.data() + at_.at(b).from * kStream; }

 private:
  struct Block {
    std::size_t from, n;
  };
  // A pass's rows: the memory and the query, then each job's readouts.
  struct Spans {
    std::size_t from = 0, shared = 0;
    std::vector<Block> jobs;
  };

  void put_row(const Stack& stack, std::size_t i, const Input& t) {
    float* x = rows_.data() + i * kStream;
    Layout::put(x, t);
    Layout::put_mask(mask_.data() + i * kStream, t);
    Layout::put_write_mask(write_.data() + i * kState, t);
    for (std::size_t s = 0; s < Layout::kIdSlots; ++s) {
      const int id = Layout::id(t, s);
      if (id < 0) continue;
      const float* e = stack.id_tables()[lowres_id_table<Layout>(s)].weight().data() + static_cast<std::size_t>(id) * Layout::kIdDim;
      for (std::size_t k = 0; k < Layout::kIdDim; ++k) x[Layout::kIdAt[s] + k] += e[k];
    }
  }
  template <typename Norm>
  void norm(const Norm& l, const std::vector<float>& x, std::size_t n) {
    if constexpr (kEmbed > 0) l.forward_rows(x.data(), xn_.data(), n);
    else l.forward_rows(x.data(), xn_.data(), n, mask_.data());
  }
  void write(std::vector<float>* x, std::size_t n) const {
    for (std::size_t i = 0; i < n; ++i) {
      float* h = x->data() + i * kRow + Stack::RowLayout::kStateOffset;
      for (std::size_t k = 0; k < kState; ++k) h[k] += write_[i * kState + k] * u_[i * kState + k];
    }
  }
  struct Link {
    std::size_t strength, i, j;  // rows by their place in the pass
  };
  void find_links(const std::vector<Pass>& passes) {
    links_.assign(passes.size(), {});
    for (std::size_t b = 0; b < passes.size(); ++b) {
      std::vector<const Input*> rows;
      const auto take = [&](const std::vector<Input>& block) {
        for (const Input& t : block) rows.push_back(&t);
      };
      take(*passes[b].memory);
      if (passes[b].query != nullptr) take(*passes[b].query);
      for (const auto* r : passes[b].readouts) take(*r);
      if constexpr (Stack::kStrengths > 0) {
        uni_link_pairs<Layout>(rows, [&](std::size_t k, std::size_t i, std::size_t j) { links_[b].push_back({k, i, j}); });
      }
    }
  }
  // Pass b's links onto the scores of nq rows from `at` on: their keys the
  // shared rows, then `own` rows from `at` (a job's; 0: none).
  template <typename Level>
  const float* raised(const Level& level, std::size_t b, std::size_t at, std::size_t nq, std::size_t shared, std::size_t own) {
    if constexpr (Stack::kStrengths == 0) return nullptr;
    else {
      const std::size_t nk = shared + own;
      bias_.assign(Stack::kHeads * nq * nk, 0.0f);
      // Each strength counts once a pair, however often it is said.
      std::vector<Link> said;
      for (const Link& l : links_[b]) {
        if (l.i < at || l.i >= at + nq) continue;
        if (l.j >= shared && (own == 0 || l.j < at || l.j >= at + own)) continue;
        if (std::any_of(said.begin(), said.end(), [&](const Link& s) { return s.strength == l.strength && s.i == l.i && s.j == l.j; })) continue;
        said.push_back(l);
        const std::size_t key = l.j < shared ? l.j : shared + l.j - at;
        for (std::size_t h = 0; h < Stack::kHeads; ++h) {
          bias_[(h * nq + l.i - at) * nk + key] += level.links.weight()(h, l.strength);
        }
      }
      return bias_.data();
    }
  }
  template <typename Level>
  void attend(const Spans& s, std::size_t b, const Level& level) {
    using Att = LowResAttention<float, Stack::kHeads, HD / Stack::kHeads, 1>;  // (forward: any number of keys)
    const auto run = [&](std::size_t from, std::size_t nq, const float* k, const float* v, std::size_t own) {
      const std::size_t nk = s.shared + own;
      if (nq == 0 || nk == 0) return;
      p_.resize(Stack::kHeads * nq * nk);
      Att::attend(q_.data() + from * HD, k, v, nq, nk, p_.data(), ctx_.data() + from * HD, nullptr, HD, HD,
                  raised(level, b, from - s.from, nq, s.shared, own));
    };
    const float *k = k_.data() + s.from * HD, *v = v_.data() + s.from * HD;
    run(s.from, s.shared, k, v, 0);
    for (const Block& j : s.jobs) {
      // Its keys: the shared rows, then its own.
      kj_.assign(k, k + s.shared * HD);
      kj_.insert(kj_.end(), k_.data() + j.from * HD, k_.data() + (j.from + j.n) * HD);
      vj_.assign(v, v + s.shared * HD);
      vj_.insert(vj_.end(), v_.data() + j.from * HD, v_.data() + (j.from + j.n) * HD);
      run(j.from, j.n, kj_.data(), vj_.data(), j.n);
    }
  }

  std::vector<Spans> at_;
  std::vector<std::vector<Link>> links_;
  std::vector<float> bias_;
  std::vector<float> rows_, mask_, write_, x_, xn_, q_, k_, v_, ctx_, u_, f_, p_, kj_, vj_;
};

}  // namespace zf
