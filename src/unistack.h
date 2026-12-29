#pragma once

// UniStack: one self-attention stack over every row of a pass.
//
// The rows are LowResCross's (lowrescross_layout.h: wide, sparse, with state
// slots the layers write). A pass is one sequence of blocks,
//
//   [memory | query | readouts of job 0 | readouts of job 1 | ...]
//
// and every level is the same for all of them:
//
//   attention  h += mask · O(attn(Q x̂, K x̂, V x̂))
//   ffn        h += mask · W_2 relu(W_1 x̂')
//
// Every row reads the memory and the query rows, and is changed by what it
// reads. A job's readouts are read by that job's readouts alone: so the
// memory, the query and the other jobs come out the same whichever jobs a
// call runs, and a job may be run by itself.
//
// With Embed, a row's fixed part (its values and ids) is read once a pass,
//
//   e = E LN(fixed)      [Embed]
//
// and the levels work on [e | state]; without, every level's projections
// read the fixed part whole.
//
// With links (a Layout's, uni_links below), a score between two rows the
// caller says are related is raised (or lowered) by a learned number,
//
//   A' = A + sum_t b_t L_t
//
// L_t(i, j) = 1 where row i refers to row j by relation t, and L_t^T the way
// back; b by head and level, each way its own.
//
// This is the model: its weights. It runs as a backend graph
// (graph/unistack_run.h), the same code on every device; a decision or a few
// on the CPU, forward only, by cpu/unistack_cpu.h.

#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "layers.h"
#include "lowrescross_layout.h"

namespace zf {

// One pass: its rows, block by block (they must outlive the run).
template <typename Input>
struct UniPass {
  const std::vector<Input>* memory = nullptr;
  const std::vector<Input>* query = nullptr;  // none: no query rows
  std::vector<const std::vector<Input>*> readouts;  // each job's
};

// How many rows each block holds in a run's graph (the rest is padding).
struct UniShape {
  int memory = 0, query = 0;
  std::vector<int> readouts;
  // The memory rows a step's heads are given, padded out: at least `memory`
  // (0: that many).
  int head_rows = 0;

  int rows() const {
    int n = memory + query;
    for (const int r : readouts) n += r;
    return n;
  }
  int readout_at(std::size_t job) const {
    int at = memory + query;
    for (std::size_t j = 0; j < job; ++j) at += readouts[j];
    return at;
  }
};

// A Layout's relations between rows: `kLinks` of them, and
//   links(rows, add)   rows: a pass's, const Input*, block after block;
//                      add(t, i, j): row i refers to row j by relation t
// None without.
template <typename Layout>
constexpr std::size_t uni_links() {
  if constexpr (requires { Layout::kLinks; }) return Layout::kLinks;
  else return 0;
}

// Every pair of a pass's rows that is linked: add(c, i, j), row i's score of
// row j raised by strength c: 2 t for relation t, 2 t + 1 for its way back.
template <typename Layout, typename Rows, typename Add>
void uni_link_pairs(const Rows& rows, Add&& add) {
  Layout::links(rows, [&](std::size_t t, std::size_t i, std::size_t j) {
    add(2 * t, i, j);
    add(2 * t + 1, j, i);
  });
}

// The rows the levels read: [e | state], every slot there.
template <typename Layout, std::size_t Embed>
struct UniEmbedded {
  using Input = typename Layout::Input;
  static constexpr bool kSplitState = lowres_split_state<Layout>();
  static constexpr std::size_t kStateOffset = Embed, kState = Layout::kState, kWidth = Embed + kState;
  static constexpr std::size_t kIds = 1, kIdDim = 1, kIdSlots = 0, kIdTables = 0;
};

template <typename T, typename LayoutT, std::size_t Heads, std::size_t HeadDim, std::size_t Ffn, std::size_t Embed = 0>
class UniStack {
 public:
  using Layout = LayoutT;
  using Input = typename Layout::Input;
  static constexpr std::size_t kHeads = Heads, HD = Heads * HeadDim, kFfn = Ffn;
  static constexpr std::size_t kState = Layout::kState, kEmbed = Embed;
  using RowLayout = std::conditional_t<(Embed > 0), UniEmbedded<Layout, Embed>, Layout>;
  static constexpr std::size_t kRow = RowLayout::kWidth;  // what a level reads
  using Proj = LowResProj<T, RowLayout, HD, Heads>;
  // The links' strengths, both ways of each relation.
  static constexpr std::size_t kStrengths = 2 * uni_links<Layout>();
  // What they start at: a linked row counts e times.
  static constexpr double kLinkInit = 1.0;
  struct NoLinks {};
  using Links = std::conditional_t<(kStrengths > 0), Embedding<T, Heads, (kStrengths > 0 ? kStrengths : 1)>, NoLinks>;

  struct Layer {
    LayerNorm<T, kRow> n1, n2;
    Proj q, k, v;
    Linear<T, HD, kState> o;
    Linear<T, kRow, Ffn> f1;
    Linear<T, Ffn, kState> f2;
    Links links;  // [head, strength]
  };

  explicit UniStack(std::size_t levels) : layers_(levels) {}
  std::size_t levels() const { return layers_.size(); }

  template <typename Rng>
  void randomize(Rng& rng) {
    for (std::size_t t = 0; t < ids_.size(); ++t) {
      if constexpr (requires { Layout::kIdInit; }) ids_[t].randomize(rng, static_cast<T>(Layout::kIdInit[t]));
      else ids_[t].randomize(rng);
    }
    if constexpr (Embed > 0) embed_.e.randomize(rng);
    for (Layer& l : layers_) {
      for (auto* p : {&l.q, &l.k, &l.v}) p->randomize(rng);
      l.o.randomize(rng);
      l.f1.randomize(rng);
      l.f2.randomize(rng);
      // Start each level near the identity: small writes into the state.
      scale(l.o.weight(), T{0.1});
      scale(l.f2.weight(), T{0.1});
      if constexpr (kStrengths > 0) l.links.weight().fill(static_cast<T>(kLinkInit));
    }
  }

  // The order the graph takes them in (and the files keep).
  template <typename Visit>
  void visit_layers(Visit&& visit) {
    for (auto& e : ids_) visit(e);
    if constexpr (Embed > 0) {
      visit(embed_.n);
      visit(embed_.e);
    }
    for (Layer& l : layers_) {
      visit(l.n1);
      visit(l.n2);
      for (auto* p : {&l.q, &l.k, &l.v}) visit_proj(*p, visit);
      visit(l.o);
      visit(l.f1);
      visit(l.f2);
      if constexpr (kStrengths > 0) visit(l.links);
    }
  }
  // The weights, to read (cpu/unistack_cpu.h).
  const std::vector<Layer>& layers() const { return layers_; }
  const auto& id_tables() const { return ids_; }
  const auto& embed() const { return embed_; }

  void zero_grad() {
    visit_layers([](auto& l) { l.zero_grad(); });
  }
  void apply_sgd(T lr) {
    visit_layers([lr](auto& l) { l.apply_sgd(lr); });
  }

 private:
  template <typename W>
  static void scale(W& w, T s) {
    for (std::size_t i = 0; i < w.size(); ++i) w.data()[i] *= s;
  }

  std::array<Embedding<T, Layout::kIds, Layout::kIdDim>, lowres_id_tables<Layout>()> ids_;
  struct FactsOnce {
    LayerNorm<T, Layout::kStateOffset> n;
    Linear<T, Layout::kStateOffset, (Embed > 0 ? Embed : 1)> e;
  };
  struct Nothing {};
  std::conditional_t<(Embed > 0), FactsOnce, Nothing> embed_;
  std::vector<Layer> layers_;
};

}  // namespace zf
