#pragma once

// The pieces of LowResCross as a backend graph, for the graph
// implementation (graph/lowrescross_impl.h) to put together: the weights as
// graph inputs, blocks of rows, the memory side (each layer's cross K and
// V) and the query stack. The same builder for every backend (zf::apple,
// zf::cpu, zf::cuda); Graph is the backend's graph type.
//
// Shapes are fixed when a graph is built, so rows come in padded blocks.
// The rows are what the CPU builds (Layout::put, Layout::put_mask); only
// the learned id fields are added on the device, from one-hot ids, so their
// gradients reach the embeddings. Padding is masked out: a padded query row
// writes nothing and is no key, a padded memory row is no key.

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "graph/nn.h"
#include "graph/params.h"
#include "lowrescross_layout.h"

namespace zf {
namespace graph {

// Graph inputs, each with the buffer that feeds it.
template <typename Graph>
class GraphInputs {
 public:
  using Node = typename Graph::Node;
  using Buffer = typename Graph::Buffer;
  using Bind = typename Graph::Bind;
  using Shape = typename Graph::Shape;

  Node add(Graph& g, const Shape& shape, bool ints = false) {
    const Node n = ints ? g.input_ints(shape) : g.input(shape);
    binds_.push_back({n, Buffer(g.elements(n), ints ? Buffer::Type::kInt : Buffer::Type::kFloat)});
    return n;
  }
  Buffer& operator[](Node n) {
    for (auto& b : binds_) {
      if (b.node.id == n.id) return b.buffer;
    }
    throw std::logic_error("zf::graph::Inputs: no such input");
  }
  void zero() {
    for (auto& b : binds_) b.buffer.zero();
  }
  void bind(std::vector<Bind>* into) const { into->insert(into->end(), binds_.begin(), binds_.end()); }

 private:
  std::vector<Bind> binds_;
};

// Graph results read back, each with the buffer it lands in.
template <typename Graph>
class GraphOutputs {
 public:
  using Node = typename Graph::Node;
  using Buffer = typename Graph::Buffer;
  using Bind = typename Graph::Bind;

  void add(Graph& g, Node n) { binds_.push_back({n, Buffer(g.elements(n))}); }
  const Buffer& operator[](Node n) const {
    for (const auto& b : binds_) {
      if (b.node.id == n.id) return b.buffer;
    }
    throw std::logic_error("zf::graph::Outputs: no such output");
  }
  void bind(std::vector<Bind>* into) const { into->insert(into->end(), binds_.begin(), binds_.end()); }

 private:
  std::vector<Bind> binds_;
};

// What a model's heads build on in a whole step (LowResCross::step_batch):
// the stack's results, and where the heads declare their parameters, the
// inputs each run feeds and the results each run reads back.
template <typename Graph>
struct HeadsGraph {
  using Node = typename Graph::Node;

  Graph& g;
  GraphParams<Graph>& params;  // the heads' parameters: params.next(), in visit_params order
  GraphInputs<Graph>& in;      // fed by the heads before each run
  GraphOutputs<Graph>& out;    // read by the heads after each run
  int batch = 0, q = 0, m = 0;  // passes, and query and memory rows per pass
  Node hidden;     // the readouts, [batch * q, kHidden]
  Node rows;       // the memory rows as the stack reads them, [batch * m, kStream]
};

// A model's whole-step heads for the graph backend `Graph`: build()/fill()/
// read() written against that backend's graph. The facades compile only the
// step path the heads fit, so an Apple head set and a CPU one can be passed
// to the same call.
template <typename HeadSet, typename Graph>
concept HeadSetFor = requires(HeadSet& h, HeadsGraph<Graph>& hg, typename HeadSet::Nodes* nodes,
                              GraphInputs<Graph>& in, const GraphOutputs<Graph>& out) {
  { h.build(hg, nodes) } -> std::convertible_to<typename Graph::Node>;
  h.fill(*nodes, in);
  h.read(*nodes, out);
};

template <typename Graph, typename T, typename Layout, std::size_t Heads, std::size_t HD>
class LowResCrossGraph {
 public:
  using Node = typename Graph::Node;
  using Input = typename Layout::Input;
  static constexpr std::size_t kStream = Layout::kWidth;
  static constexpr std::size_t kHidden = Layout::kState;
  static constexpr std::size_t kHiddenOffset = Layout::kStateOffset;
  static constexpr int kS = static_cast<int>(kStream);
  static constexpr int kH = static_cast<int>(kHidden);
  static constexpr int kSlots = static_cast<int>(Layout::kIdSlots);
  static constexpr int kHD = static_cast<int>(HD);
  // A key that is padding: its score before the softmax.
  static constexpr float kNoKey = -1e9f;

  // A block of n rows: their fixed part, read mask and ids, and the rows as
  // the stack reads them (with the id fields).
  struct Rows {
    int n = 0;
    Node x, mask, ids;
    Node rows;
  };
  // The query rows of `batch` passes of q rows each, with where the layers
  // write and which rows are keys.
  struct Queries {
    int batch = 0, q = 0;
    Rows rows;
    Node wmask, cmask, sbias;
  };
  struct KV {
    Node k, v;
  };

  // The weights, taken from `params` in LowResCrossWeights' visit order;
  // `last`: no parameters follow (a model that extends LowResCross's
  // weights takes its own after); `ids`: the id tables come first (rows()).
  LowResCrossGraph(Graph& g, GraphParams<Graph>& params, std::size_t levels, bool last = true, bool ids = true) : g_(g) {
    for (std::size_t t = 0; ids && t < lowres_id_tables<Layout>(); ++t) ids_.push_back(params.next());
    for (std::size_t l = 0; l < levels; ++l) {
      Layer w;
      for (Norm* n : {&w.n1, &w.n2, &w.nm, &w.n3}) *n = Norm{params.next(), params.next()};
      for (Proj* p : {&w.qs, &w.ks, &w.vs, &w.qc, &w.kc, &w.vc}) *p = take_proj(params);
      for (Lin* p : {&w.os, &w.oc, &w.f1, &w.f2}) *p = Lin{params.next(), params.next()};
      layers_.push_back(w);
    }
    if (last && !params.all_taken()) throw std::logic_error("LowResCrossGraph: parameters left over");
  }

  Rows rows(GraphInputs<Graph>& in, int n) {
    Rows r;
    r.n = n;
    r.x = in.add(g_, {n, kS});
    r.mask = in.add(g_, {n, kS});
    r.ids = in.add(g_, {n, kSlots}, true);
    // The id fields: each slot's one-hot id times its embeddings, added at
    // its place in the row.
    const int tables = static_cast<int>(Layout::kIds);
    const int dim = static_cast<int>(Layout::kIdDim);
    const Node hot = g_.one_hot(r.ids, tables);  // [n, kSlots, kIds]
    r.rows = r.x;
    for (int s = 0; s < kSlots; ++s) {
      const Node e = g_.matmul(g_.reshape(g_.slice(hot, 1, s, 1), {n, tables}),
                             ids_[lowres_id_table<Layout>(static_cast<std::size_t>(s))]);
      const int at = static_cast<int>(Layout::kIdAt[s]);
      r.rows = g_.add(r.rows, g_.pad(e, 1, at, kS - at - dim));
    }
    return r;
  }

  // x [n, kStream] with each piece (at, [n, width]) added at its place,
  // assembled from slices (places must not overlap): the layers' writes into
  // the state. Measured against padding the piece out to the whole row and
  // adding (lowrescross_bench --mem, batch 1024, M 32): 16% faster and 6%
  // less memory. The id fields stay padded: concatenating them cost 13%
  // more memory for 5% of time.
  Node add_into(Node x, const std::vector<std::pair<int, Node>>& pieces, int width) {
    std::vector<Node> parts;
    int done = 0;
    for (const auto& [at, u] : pieces) {
      if (at < done) throw std::logic_error("LowResCrossGraph: overlapping places");
      if (at > done) parts.push_back(g_.slice(x, 1, done, at - done));
      parts.push_back(g_.add(g_.slice(x, 1, at, width), u));
      done = at + width;
    }
    if (done < kS) parts.push_back(g_.slice(x, 1, done, kS - done));
    return parts.size() == 1 ? parts[0] : g_.concat(parts, 1);
  }

  Queries queries(GraphInputs<Graph>& in, int batch, int q) {
    Queries out;
    out.batch = batch;
    out.q = q;
    out.rows = rows(in, batch * q);
    out.wmask = in.add(g_, {batch * q, kH});
    out.cmask = in.add(g_, {batch * q, kH});
    out.sbias = in.add(g_, {batch, 1, 1, q});
    return out;
  }

  // Each layer's cross K and V of memory rows [n, kStream] (read mask
  // `mask`): [n, HD] each.
  std::vector<KV> memory_side(Node rows, Node mask) {
    std::vector<KV> out;
    for (const Layer& w : layers_) {
      const Node mn = masked_layer_norm(g_, rows, mask, w.nm.gamma, w.nm.beta);
      const auto kv = apply_fused({&w.kc, &w.vc}, mn);
      out.push_back({kv[0], kv[1]});
    }
    return out;
  }

  // The stack over `kv` (per layer, [batch * m, HD], m keys per pass;
  // cbias [batch, 1, 1, m]). Returns the final rows [batch * q, kStream].
  Node stack(const Queries& qs, const std::vector<KV>& kv, Node cbias, int m) {
    const int heads = static_cast<int>(Heads);
    const auto write = [&](Node x0, Node u, Node mask) {
      return add_into(x0, {{static_cast<int>(kHiddenOffset), g_.mul(u, mask)}}, kH);
    };
    const auto ln = [&](const Norm& p, Node in) {
      return masked_layer_norm(g_, in, qs.rows.mask, p.gamma, p.beta);
    };
    Node x = qs.rows.rows;
    for (std::size_t l = 0; l < layers_.size(); ++l) {
      const Layer& w = layers_[l];
      // self
      Node xn = ln(w.n1, x);
      const auto qkv = apply_fused({&w.qs, &w.ks, &w.vs}, xn);
      Node ctx = attention(g_, qkv[0], qkv[1], qkv[2], qs.sbias, qs.batch, qs.q, qs.q, heads);
      x = write(x, apply(w.os, ctx), qs.wmask);
      // cross
      xn = ln(w.n2, x);
      ctx = attention(g_, apply(w.qc, xn), kv[l].k, kv[l].v, cbias, qs.batch, qs.q, m, heads);
      x = write(x, apply(w.oc, ctx), qs.cmask);
      // feed-forward
      xn = ln(w.n3, x);
      x = write(x, apply(w.f2, g_.relu(apply(w.f1, xn))), qs.wmask);
    }
    return x;
  }
  Node hidden(Node final_rows) { return g_.slice(final_rows, 1, static_cast<int>(kHiddenOffset), kH); }

  // --- packing: over buffers zeroed first ---

  // Row i of a block.
  static void put_row(GraphInputs<Graph>& in, const Rows& r, int i, const Input& t) {
    Layout::put(in[r.x].data() + static_cast<std::size_t>(i) * kStream, t);
    Layout::put_mask(in[r.mask].data() + static_cast<std::size_t>(i) * kStream, t);
    // Id -1 is none: an id the one-hot leaves at zero.
    std::int32_t* ids = in[r.ids].ints() + static_cast<std::size_t>(i) * kSlots;
    for (int s = 0; s < kSlots; ++s) ids[s] = Layout::id(t, static_cast<std::size_t>(s));
  }
  // A block's ids where it has no row: none.
  static void clear_ids(GraphInputs<Graph>& in, const Rows& r) {
    std::fill_n(in[r.ids].ints(), static_cast<std::size_t>(r.n) * kSlots, -1);
  }
  // Pass b's query rows; `has_memory`: whether its cross attention writes.
  static void put_queries(GraphInputs<Graph>& in, const Queries& qs, int b, const std::vector<Input>& rows,
                          bool has_memory) {
    if (static_cast<int>(rows.size()) > qs.q) throw std::length_error("LowResCrossGraph: too many queries");
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const int row = b * qs.q + static_cast<int>(i);
      put_row(in, qs.rows, row, rows[i]);
      in[qs.sbias].data()[row] = 0.0f;
      Layout::put_write_mask(in[qs.wmask].data() + static_cast<std::size_t>(row) * kHidden, rows[i]);
      if (has_memory) Layout::put_write_mask(in[qs.cmask].data() + static_cast<std::size_t>(row) * kHidden, rows[i]);
    }
  }
  // Before any put_queries: every query row padding.
  static void clear_queries(GraphInputs<Graph>& in, const Queries& qs) {
    clear_ids(in, qs.rows);
    float* s = in[qs.sbias].data();
    std::fill(s, s + qs.batch * qs.q, kNoKey);
  }

 protected:
  struct Norm {
    Node gamma, beta;
  };
  struct Lin {
    Node w, b;
  };
  // A Q, K or V projection: a Linear, or a split Layout's two (`a` the fixed
  // part's, `b` the state's: splitlinear.h).
  struct Proj {
    Lin a, b;
  };
  static constexpr bool kSplit = lowres_split_state<Layout>();
  struct Layer {
    Norm n1, n2, nm, n3;
    Proj qs, ks, vs, qc, kc, vc;
    Lin os, oc, f1, f2;
  };
  static Proj take_proj(GraphParams<Graph>& params) {
    Proj p;
    p.a = Lin{params.next(), params.next()};
    if constexpr (kSplit) p.b = Lin{params.next(), params.next()};
    return p;
  }

  Node apply(const Lin& p, Node in) { return linear(g_, in, p.w, p.b); }
  // Projections of the same rows in one matmul: their weights stacked
  // (weight-sized), the rows read once, each output sliced back out.
  // A split Layout's: the fixed part's and the state's, each stacked so, and
  // dealt over the heads.
  std::vector<Node> apply_fused(const std::vector<const Proj*>& ps, Node in) {
    const auto stacked = [&](Lin Proj::*part, Node rows) {
      if (ps.size() == 1) return apply(ps[0]->*part, rows);
      std::vector<Node> ws, bs;
      for (const Proj* p : ps) {
        ws.push_back((p->*part).w);
        bs.push_back((p->*part).b);
      }
      return linear(g_, rows, g_.concat(ws, 0), g_.concat(bs, 0));
    };
    std::vector<Node> out;
    if constexpr (!kSplit) {
      const Node all = stacked(&Proj::a, in);
      for (std::size_t i = 0; i < ps.size(); ++i) {
        out.push_back(ps.size() == 1 ? all : g_.slice(all, 1, static_cast<int>(i) * kHD, kHD));
      }
    } else {
      constexpr int kFixed = static_cast<int>(kHiddenOffset), kLow = kHD - kH, heads = static_cast<int>(Heads);
      const int n = g_.shape(in)[0];
      const Node low = stacked(&Proj::a, g_.slice(in, 1, 0, kFixed));
      const Node state = stacked(&Proj::b, g_.slice(in, 1, kFixed, kH));
      for (std::size_t i = 0; i < ps.size(); ++i) {
        const int at = static_cast<int>(i);
        const Node l = g_.reshape(g_.slice(low, 1, at * kLow, kLow), {n, heads, kLow / heads});
        const Node s = g_.reshape(g_.slice(state, 1, at * kH, kH), {n, heads, kH / heads});
        out.push_back(g_.reshape(g_.concat({l, s}, 2), {n, kHD}));
      }
    }
    return out;
  }
  Node apply(const Proj& p, Node in) { return apply_fused({&p}, in)[0]; }

  Graph& g_;
  std::vector<Node> ids_;
  std::vector<Layer> layers_;
};

}  // namespace graph
}  // namespace zf
