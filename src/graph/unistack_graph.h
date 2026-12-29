#pragma once

// UniStack (unistack.h has the maths) as a backend graph: its weights as
// graph inputs and the levels over a block of rows. LowResCross's pieces
// (graph/lowrescross.h) do the rows and the projections.

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "graph/lowrescross.h"
#include "graph/nn.h"
#include "graph/params.h"

namespace zf {
namespace graph {

// The levels over rows of RowLayout; Strengths: the links' (0: none).
template <typename Graph, typename T, typename RowLayout, std::size_t Heads, std::size_t HD, std::size_t Strengths = 0>
class UniLevels : LowResCrossGraph<Graph, T, RowLayout, Heads, HD> {
  using Base = LowResCrossGraph<Graph, T, RowLayout, Heads, HD>;

 public:
  using Node = typename Graph::Node;

  UniLevels(Graph& g, GraphParams<Graph>& params, std::size_t levels)
      : Base(g, params, 0, false, false) {
    for (std::size_t l = 0; l < levels; ++l) {
      Level w;
      for (auto* n : {&w.n1, &w.n2}) *n = {params.next(), params.next()};
      for (auto* p : {&w.q, &w.k, &w.v}) *p = Base::take_proj(params);
      for (auto* p : {&w.o, &w.f1, &w.f2}) *p = {params.next(), params.next()};
      if constexpr (Strengths > 0) w.links = params.next();
      levels_.push_back(w);
    }
  }

  // `mask`: the slots a row has (not valid: all). `links` [batch, Strengths,
  // n * n]: which pairs each strength is for.
  Node run(Node x, Node mask, Node wmask, Node bias, Node links, int batch, int n) {
    Graph& g = this->g_;
    const auto ln = [&](Node r, const typename Base::Norm& p) {
      return mask.valid() ? masked_layer_norm(g, r, mask, p.gamma, p.beta) : layer_norm(g, r, p.gamma, p.beta);
    };
    const auto write = [&](Node r, Node u) {
      return this->add_into(r, {{static_cast<int>(Base::kHiddenOffset), g.mul(u, wmask)}}, Base::kH);
    };
    for (const Level& w : levels_) {
      const auto qkv = this->apply_fused({&w.q, &w.k, &w.v}, ln(x, w.n1));
      Node raised = bias;
      if constexpr (Strengths > 0) {
        const int heads = static_cast<int>(Heads);
        raised = g.add(bias, g.reshape(g.matmul(g.reshape(w.links, {1, heads, static_cast<int>(Strengths)}), links), {batch, heads, n, n}));
      }
      x = write(x, this->apply(w.o, attention(g, qkv[0], qkv[1], qkv[2], raised, batch, n, n, static_cast<int>(Heads))));
      x = write(x, this->apply(w.f2, g.relu(this->apply(w.f1, ln(x, w.n2)))));
    }
    return x;
  }

 private:
  struct Level {
    typename Base::Norm n1, n2;
    typename Base::Proj q, k, v;
    typename Base::Lin o, f1, f2;
    Node links;
  };
  std::vector<Level> levels_;
};

template <typename Graph, typename Stack>
class UniStackGraph : public LowResCrossGraph<Graph, float, typename Stack::Layout, Stack::kHeads, Stack::HD> {
  using Base = LowResCrossGraph<Graph, float, typename Stack::Layout, Stack::kHeads, Stack::HD>;

 public:
  using Node = typename Base::Node;
  using Rows = typename Base::Rows;

  // The weights, taken from `params` in UniStack's visit order.
  UniStackGraph(Graph& g, GraphParams<Graph>& params, std::size_t levels)
      : Base(g, params, 0, false), embed_(take_embed(params)), levels_(g, params, levels) {
    if (!params.all_taken()) throw std::logic_error("UniStackGraph: parameters left over");
  }

  // The levels over `batch` passes of n rows each. `bias` is added to the
  // scores, [batch, 1, n, n] or what broadcasts to it: kNoKey where a row
  // may not read another. A softer one on a row's column makes every row
  // read it less. `wmask` [batch * n, kHidden]: where a row may be written.
  // `links`: the links' (UniLevels::run).
  // Returns the final rows, [batch * n, kStream]: as they came, but for
  // their state.
  Node stack(const Rows& rows, Node wmask, Node bias, Node links, int batch, int n) {
    if constexpr (Stack::kEmbed == 0) {
      return levels_.run(rows.rows, rows.mask, wmask, bias, links, batch, n);
    } else {
      Graph& g = this->g_;
      const int fixed = static_cast<int>(Base::kHiddenOffset);
      const Node facts = g.slice(rows.rows, 1, 0, fixed);
      const Node xn = masked_layer_norm(g, facts, g.slice(rows.mask, 1, 0, fixed), embed_.n.gamma, embed_.n.beta);
      const Node x = levels_.run(g.concat({this->apply(embed_.e, xn), this->hidden(rows.rows)}, 1), Node{}, wmask, bias, links, batch, n);
      return g.concat({facts, g.slice(x, 1, static_cast<int>(Stack::kEmbed), Base::kH)}, 1);
    }
  }

 private:
  struct Embed {
    typename Base::Norm n;
    typename Base::Lin e;
  };
  static Embed take_embed(GraphParams<Graph>& params) {
    if constexpr (Stack::kEmbed == 0) return {};
    else {
      Embed e;
      e.n = {params.next(), params.next()};
      e.e = {params.next(), params.next()};
      return e;
    }
  }
  Embed embed_;
  UniLevels<Graph, float, typename Stack::RowLayout, Stack::kHeads, Stack::HD, Stack::kStrengths> levels_;
};

}  // namespace graph
}  // namespace zf
