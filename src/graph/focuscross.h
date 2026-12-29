#pragma once

// FocusCross as a backend graph, for the graph implementation
// (graph/focuscross_impl.h): LowResCross's pieces (lowrescross.h) -- the
// weights as graph inputs, blocks of rows, packing -- and a stack whose
// workspace rows attend to each other at every level, gated by the relevance
// the level before left (focuscross.h has the maths). The same builder for
// every backend; Graph is the backend's graph type.
//
// Padding is masked as in LowResCross: a padded workspace row is no key in
// either attention and writes nothing; a padded query row adds nothing to
// the relevance.

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "focuscross_weights.h"
#include "graph/lowrescross.h"
#include "graph/nn.h"
#include "graph/params.h"

namespace zf {
namespace graph {

template <typename Graph, typename T, typename Layout, std::size_t Heads, std::size_t HD>
class FocusCrossGraph : public LowResCrossGraph<Graph, T, Layout, Heads, HD> {
  using Base = LowResCrossGraph<Graph, T, Layout, Heads, HD>;
  using typename Base::Lin;
  using typename Base::Norm;
  using typename Base::Proj;
  using Base::g_;

 public:
  using Node = typename Graph::Node;
  using typename Base::Queries;
  using typename Base::Rows;

  // What the stack leaves: the query rows and the workspace rows after the
  // last level, and each level's relevance, [batch * m].
  struct Result {
    Node final_rows, rows;
    std::vector<Node> relevance;
    Node focus;  // [batch * m]: sigma(z); none with no focus bias
  };

  // The weights, taken from `params` in FocusCrossWeights' visit order.
  FocusCrossGraph(Graph& g, GraphParams<Graph>& params, std::size_t levels, double lambda)
      : Base(g, params, levels, false), lambda_(lambda) {
    for (std::size_t l = 0; l < levels; ++l) {
      Focus f;
      f.nw = Norm{params.next(), params.next()};
      for (Proj* p : {&f.qw, &f.kw, &f.vw}) *p = Base::take_proj(params);
      f.ow = Lin{params.next(), params.next()};
      focus_.push_back(f);
    }
    scorer_.nq = Norm{params.next(), params.next()};
    scorer_.nm = Norm{params.next(), params.next()};
    scorer_.fq = Base::take_proj(params);
    scorer_.fk = Base::take_proj(params);
    if (!params.all_taken()) throw std::logic_error("FocusCrossGraph: parameters left over");
  }

  // The stack: `qs` over the workspace `ws` ([batch * m] rows; `wmask`
  // [batch * m, kHidden] where they may write; `cbias` [batch, 1, 1, m]
  // which are rows).
  Result stack(const Queries& qs, const Rows& ws, Node wmask, Node cbias, int m) {
    Graph& g = g_;
    const int b = qs.batch, q = qs.q;
    const auto qln = [&](const Norm& p, Node in) {
      return masked_layer_norm(g, in, qs.rows.mask, p.gamma, p.beta);
    };
    const auto wln = [&](const Norm& p, Node in) {
      return masked_layer_norm(g, in, ws.mask, p.gamma, p.beta);
    };
    // The real query rows, [b, 1, q, 1]: sbias is 0 for a row, kNoKey for padding.
    const Node live = g.reshape(g.greater(qs.sbias, g.constant(-1.0)), {b, 1, q, 1});
    Result out;
    // The focus, once (focuscross.h): z = log-mean-exp over the real query
    // rows of the scorer's scores, the bias lambda · log sigma(z) on every
    // level's cross attention.
    Node cross_bias = cbias;
    if (lambda_ != 0.0) {
      const int hd = static_cast<int>(HD);
      const Node fq = g.reshape(this->apply(scorer_.fq, qln(scorer_.nq, qs.rows.rows)), {b, q, hd});
      const Node fk = g.reshape(this->apply(scorer_.fk, wln(scorer_.nm, ws.rows)), {b, m, hd});
      Node s = g.mul(g.matmul(fq, g.transpose(fk, 1, 2)), g.constant(1.0 / std::sqrt(static_cast<double>(HD))));
      s = g.add(s, g.reshape(qs.sbias, {b, q, 1}));  // [b, q, m], padding out
      // No max shift (the backends' max reduction has no gradient): the
      // scores held at 40 at most, and a floor under the sum for a padded
      // pass (no query rows: no NaN from log 0).
      const Node sc = g.neg(g.maximum(g.neg(s), g.constant(-40.0)));
      const Node lse = g.log(g.add(g.sum(g.exp(sc), {1}), g.constant(1e-30)));  // [b, 1, m]
      const Node nq = g.maximum(g.sum(g.reshape(live, {b, q, 1}), {1}), g.constant(1.0));
      const Node z = g.sub(lse, g.log(nq));
      // log sigma(z) = -log(1 + exp(-z)), z held above -30 (a bias of -30
      // lambda at most: out of the softmax, its gradient spent).
      const Node zc = g.maximum(z, g.constant(-30.0));
      const Node log_sig = g.neg(g.log(g.add(g.constant(1.0), g.exp(g.neg(zc)))));
      cross_bias = g.add(cbias, g.reshape(g.mul(log_sig, g.constant(lambda_)), {b, 1, 1, m}));
      out.focus = g.reshape(g.sigmoid(z), {b * m});
    }
    Node x = qs.rows.rows, w = ws.rows;
    Node r;  // [b, 1, 1, m]; none before the first cross attention
    for (std::size_t l = 0; l < this->layers_.size(); ++l) {
      const auto& wl = this->layers_[l];
      const Focus& wf = focus_[l];
      // workspace: w_j += r_j · mask · O_w(attn(..., keys biased by log(r + eps)))
      // (at the first level r = 1: no gate, an even bias that changes nothing)
      Node wn = wln(wf.nw, w);
      const Node bias = r.valid() ? g.add(cbias, g.log(g.add(r, g.constant(kFocusEps)))) : cbias;
      const auto wqkv = this->apply_fused({&wf.qw, &wf.kw, &wf.vw}, wn);
      Node uw = this->apply(wf.ow, attend(wqkv[0], wqkv[1], wqkv[2], bias, b, m, m).first);
      if (r.valid()) uw = g.mul(uw, g.reshape(r, {b * m, 1}));
      w = write(w, uw, wmask);
      // query self attention
      Node xn = qln(wl.n1, x);
      const auto qkv = this->apply_fused({&wl.qs, &wl.ks, &wl.vs}, xn);
      x = write(x, this->apply(wl.os, attend(qkv[0], qkv[1], qkv[2], qs.sbias, b, q, q).first), qs.wmask);
      // cross attention, and the relevance it reads: r = 1 - exp(-s), s the
      // attention a row got, summed over the real query rows, over heads
      xn = qln(wl.n2, x);
      const Node mn = wln(wl.nm, w);
      const auto kv = this->apply_fused({&wl.kc, &wl.vc}, mn);
      const auto [ctx, p] = attend(this->apply(wl.qc, xn), kv[0], kv[1], cross_bias, b, q, m);
      x = write(x, this->apply(wl.oc, ctx), qs.cmask);
      const Node s = g.div(g.sum(g.mul(p, live), {1, 2}), g.constant(static_cast<double>(Heads)));
      r = g.sub(g.constant(1.0), g.exp(g.neg(s)));
      out.relevance.push_back(g.reshape(r, {b * m}));
      // feed-forward
      xn = qln(wl.n3, x);
      x = write(x, this->apply(wl.f2, g.relu(this->apply(wl.f1, xn))), qs.wmask);
    }
    out.final_rows = x;
    out.rows = w;
    return out;
  }

 private:
  struct Focus {
    Norm nw;
    Proj qw, kw, vw;
    Lin ow;
  };
  struct Scorer {
    Norm nq, nm;
    Proj fq, fk;
  };

  // x (rows of kStream) += mask · u (rows of kHidden), into the state.
  Node write(Node x0, Node u, Node mask) {
    return this->add_into(x0, {{static_cast<int>(Base::kHiddenOffset), g_.mul(u, mask)}}, Base::kH);
  }

  // With its probabilities too: [batch, heads, nq, nk].
  std::pair<Node, Node> attend(Node q, Node k, Node v, Node key_bias, int batch, int nq, int nk) {
    Graph& g = g_;
    const int heads = static_cast<int>(Heads);
    const int dim = static_cast<int>(HD) / heads;
    const auto split = [&](Node x, int n) {
      return g.transpose(g.reshape(x, {batch, n, heads, dim}), 1, 2);  // [batch, heads, n, dim]
    };
    Node s = g.matmul(split(q, nq), g.transpose(split(k, nk), 2, 3));
    s = g.add(g.mul(s, g.constant(1.0 / std::sqrt(static_cast<double>(dim)))), key_bias);
    const Node p = g.softmax(s, 3);
    const Node ctx = g.matmul(p, split(v, nk));
    return {g.reshape(g.transpose(ctx, 1, 2), {batch * nq, static_cast<int>(HD)}), p};
  }

  std::vector<Focus> focus_;
  Scorer scorer_;
  double lambda_ = 0.0;
};

}  // namespace graph
}  // namespace zf
