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

template <typename Graph, typename T, typename Layout, std::size_t Heads, std::size_t HD>
class UniStackGraph : public LowResCrossGraph<Graph, T, Layout, Heads, HD> {
  using Base = LowResCrossGraph<Graph, T, Layout, Heads, HD>;

 public:
  using Node = typename Base::Node;
  using Rows = typename Base::Rows;

  // The weights, taken from `params` in UniStack's visit order.
  UniStackGraph(Graph& g, GraphParams<Graph>& params, std::size_t levels) : Base(g, params, 0, false) {
    for (std::size_t l = 0; l < levels; ++l) {
      Level w;
      for (auto* n : {&w.n1, &w.n2}) *n = {params.next(), params.next()};
      for (auto* p : {&w.q, &w.k, &w.v}) *p = Base::take_proj(params);
      for (auto* p : {&w.o, &w.f1, &w.f2}) *p = {params.next(), params.next()};
      levels_.push_back(w);
    }
    if (!params.all_taken()) throw std::logic_error("UniStackGraph: parameters left over");
  }

  // The levels over `batch` passes of n rows each. `bias` is added to the
  // scores, [batch, 1, n, n] or what broadcasts to it: kNoKey where a row
  // may not read another. A softer one on a row's column makes every row
  // read it less. `wmask` [batch * n, kHidden]: where a row may be written.
  // Returns the final rows, [batch * n, kStream].
  Node stack(const Rows& rows, Node wmask, Node bias, int batch, int n) {
    Graph& g = this->g_;
    const auto write = [&](Node x, Node u) {
      return this->add_into(x, {{static_cast<int>(Base::kHiddenOffset), g.mul(u, wmask)}}, Base::kH);
    };
    Node x = rows.rows;
    for (const Level& w : levels_) {
      const Node xn = masked_layer_norm(g, x, rows.mask, w.n1.gamma, w.n1.beta);
      const auto qkv = this->apply_fused({&w.q, &w.k, &w.v}, xn);
      x = write(x, this->apply(w.o, attention(g, qkv[0], qkv[1], qkv[2], bias, batch, n, n, static_cast<int>(Heads))));
      const Node xf = masked_layer_norm(g, x, rows.mask, w.n2.gamma, w.n2.beta);
      x = write(x, this->apply(w.f2, g.relu(this->apply(w.f1, xf))));
    }
    return x;
  }

 private:
  struct Level {
    typename Base::Norm n1, n2;
    typename Base::Proj q, k, v;
    typename Base::Lin o, f1, f2;
  };
  std::vector<Level> levels_;
};

}  // namespace graph
}  // namespace zf
