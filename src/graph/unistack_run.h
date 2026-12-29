#pragma once

// UniStack's runs on a backend graph (zf::apple, zf::cpu, zf::cuda): packing
// the passes, the forward, the backward and a whole step with a model's
// heads. The weights stay the UniStack's (the master copy: save, load, the
// SGD step); a run reads a copy and adds its gradients into theirs.
//
//   forward_batch   every job's readouts, and the memory rows as the last
//                   level left them (what a pointer scores)
//   backward_batch  after forward_batch: the gradients put on those, into
//                   the stack's
//   step_batch      forward, the heads' loss and every gradient in one run
//
// A graph is built for a capacity (passes, rounded up to a power of two) and
// a shape (UniShape: the rows of each block) on first use.

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <typeindex>
#include <typeinfo>
#include <utility>
#include <vector>

#include "graph/lowrescross.h"
#include "graph/params.h"
#include "graph/unistack_graph.h"
#include "unistack.h"

namespace zf {
namespace graph {

// What a step's heads build on: each job's readouts, with the memory rows
// they all share (UniShape::head_rows of them a pass).
template <typename Graph>
struct UniHeadsGraph {
  Graph& g;
  std::vector<HeadsGraph<Graph>> jobs;
};

template <typename Graph, typename Stack>
class UniStackRun {
 public:
  using Layout = typename Stack::Layout;
  using Input = typename Stack::Input;
  using Pass = UniPass<Input>;
  using Node = typename Graph::Node;
  using Buffer = typename Graph::Buffer;
  using Bind = typename Graph::Bind;
  using Builder = UniStackGraph<Graph, Stack>;
  static constexpr int kS = static_cast<int>(Layout::kWidth);
  static constexpr int kH = static_cast<int>(Layout::kState);

  UniStackRun() = default;
  // A copy starts with no graphs: models are copied, graphs are not.
  UniStackRun(const UniStackRun&) {}
  UniStackRun& operator=(const UniStackRun&) {
    fwd_.clear();
    steps_.clear();
    last_ = nullptr;
    return *this;
  }

  void forward_batch(Stack& stack, const UniShape& shape, const std::vector<Pass>& passes) {
    Fwd& f = forward_graph(stack, shape, passes.size());
    pack(f.c, passes);
    std::vector<Bind> in, out{{f.c.rows, f.rows}};
    for (std::size_t j = 0; j < f.hidden.size(); ++j) out.push_back({f.c.hidden[j], f.hidden[j]});
    bind_inputs(f.c, stack, &in);
    f.c.g->run(in, out);
    last_ = &f;
  }

  // --- the batch just run (forward_batch) ---

  const UniShape& shape() const { return last().c.shape; }
  // Job j's readout i of pass b: its final state.
  const float* readout(std::size_t j, std::size_t b, std::size_t i) const {
    const Fwd& f = last();
    return f.hidden.at(j).data() + (b * static_cast<std::size_t>(f.c.shape.readouts[j]) + i) * Layout::kState;
  }
  // Pass b's memory rows after the last level, kWidth floats each.
  const float* memory_rows(std::size_t b) const {
    return last().rows.data() + b * static_cast<std::size_t>(last().c.shape.memory) * Layout::kWidth;
  }
  // The gradient on them (heads add into it; backward_batch consumes it).
  float* memory_grad(std::size_t b) {
    Fwd& f = mutable_last();
    return f.c.in[f.d_rows].data() + b * static_cast<std::size_t>(f.c.shape.memory) * Layout::kWidth;
  }

  // `d[j][b](i, k)` on job j's readouts (d[j] empty: none), and memory_grad.
  template <typename Hidden>
  void backward_batch(Stack& stack, const std::vector<std::vector<Hidden>>& d) {
    Fwd& f = mutable_last();
    for (std::size_t j = 0; j < f.d_hidden.size(); ++j) {
      Buffer to = f.c.in[f.d_hidden[j]];
      to.zero();
      const std::size_t n = static_cast<std::size_t>(f.c.shape.readouts[j]);
      for (std::size_t b = 0; j < d.size() && b < d[j].size(); ++b) {
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t k = 0; k < Layout::kState; ++k) {
            to.data()[(b * n + i) * Layout::kState + k] = static_cast<float>(d[j][b](i, k));
          }
        }
      }
    }
    std::vector<Bind> in, out;
    bind_inputs(f.c, stack, &in);
    for (std::size_t i = 0; i < f.grads.size(); ++i) out.push_back({f.grads[i], f.bufs[i]});
    f.c.g->run(in, out);
    add_grads<Graph>(f.bufs, stack);
    f.c.in[f.d_rows].zero();
  }

  // `heads` (the heads concept, graph/lowrescross.h) with
  // build(UniHeadsGraph<Graph>&, Nodes*).
  template <typename HeadSet>
  void step_batch(Stack& stack, const UniShape& shape, const std::vector<Pass>& passes, HeadSet& heads) {
    Step<HeadSet>& s = step_graph(stack, shape, passes.size(), heads);
    pack(s.c, passes);
    heads.fill(s.nodes, s.c.in);
    std::vector<Bind> in, out;
    bind_inputs(s.c, stack, &in);
    s.hp.upload(heads);
    s.hp.bind(&in);
    s.out.bind(&out);
    for (std::size_t i = 0; i < s.grads.size(); ++i) out.push_back({s.grads[i], s.bufs[i]});
    s.c.g->run(in, out);
    const auto own = s.bufs.begin() + static_cast<std::ptrdiff_t>(s.c.params.size());
    add_grads<Graph>(std::vector<Buffer>(s.bufs.begin(), own), stack);
    add_grads<Graph>(std::vector<Buffer>(own, s.bufs.end()), heads);
    heads.read(s.nodes, s.out);
  }

 private:
  struct Chain {
    std::unique_ptr<Graph> g = std::make_unique<Graph>();
    GraphParams<Graph> params;
    GraphInputs<Graph> in;
    int batch = 0;
    UniShape shape;
    typename Builder::Rows block;
    Node wmask, keys, blocked, links;
    Node rows;  // the memory's, [batch * memory, kS]
    std::vector<Node> hidden;
  };
  struct Fwd {
    Chain c;
    Buffer rows;
    std::vector<Buffer> hidden;
    Node d_rows;
    std::vector<Node> d_hidden;
    std::vector<Node> grads;
    std::vector<Buffer> bufs;
  };
  struct AnyStep {
    virtual ~AnyStep() = default;
  };
  template <typename HeadSet>
  struct Step : AnyStep {
    Chain c;
    GraphParams<Graph> hp;
    GraphOutputs<Graph> out;
    typename HeadSet::Nodes nodes;
    std::vector<Node> grads;  // the stack's, then the heads'
    std::vector<Buffer> bufs;
  };
  using Key = std::vector<int>;

  static int capacity(std::size_t n) {
    int c = 8;
    while (static_cast<std::size_t>(c) < n) c *= 2;
    return c;
  }
  static Key key_of(int cap, const Stack& stack, const UniShape& s) {
    Key k{cap, static_cast<int>(stack.levels()), s.memory, s.query, s.head_rows};
    k.insert(k.end(), s.readouts.begin(), s.readouts.end());
    return k;
  }
  const Fwd& last() const {
    if (last_ == nullptr) throw std::logic_error("UniStackRun: forward_batch() first");
    return *last_;
  }
  Fwd& mutable_last() {
    if (last_ == nullptr) throw std::logic_error("UniStackRun: forward_batch() first");
    return *last_;
  }

  static void build(Chain* c, Stack& stack, const UniShape& shape, int batch) {
    Graph& g = *c->g;
    const int n = shape.rows();
    if constexpr (requires { Graph::kMaxRows; }) {
      if (batch * n > Graph::kMaxRows) throw std::length_error("UniStackRun: more rows than the device is right for");
    }
    c->batch = batch;
    c->shape = shape;
    c->params.declare(g, stack);
    Builder net(g, c->params, stack.levels());
    c->block = net.rows(c->in, batch * n);
    c->wmask = c->in.add(g, {batch * n, kH});
    c->keys = c->in.add(g, {batch, 1, 1, n});
    c->blocked = c->in.add(g, {1, 1, n, n});
    const Node bias = g.add(c->keys, c->blocked);
    if constexpr (Stack::kStrengths > 0) c->links = c->in.add(g, {batch, static_cast<int>(Stack::kStrengths), n * n});
    const Node x = g.reshape(net.stack(c->block, c->wmask, bias, c->links, batch, n), {batch, n, kS});
    c->rows = g.reshape(g.slice(x, 1, 0, shape.memory), {batch * shape.memory, kS});
    const Node h = g.slice(x, 2, static_cast<int>(Layout::kStateOffset), kH);
    for (std::size_t j = 0; j < shape.readouts.size(); ++j) {
      c->hidden.push_back(g.reshape(g.slice(h, 1, shape.readout_at(j), shape.readouts[j]), {batch * shape.readouts[j], kH}));
    }
  }

  Fwd& forward_graph(Stack& stack, const UniShape& shape, std::size_t n) {
    const int cap = capacity(n);
    auto& slot = fwd_[key_of(cap, stack, shape)];
    if (slot != nullptr) return *slot;
    auto made = std::make_unique<Fwd>();
    Fwd& f = *made;
    build(&f.c, stack, shape, cap);
    Graph& g = *f.c.g;
    f.rows = Buffer(g.elements(f.c.rows));
    // backward_batch: loss = <readouts, d> + <rows, d>.
    f.d_rows = f.c.in.add(g, {cap * shape.memory, kS});
    Node loss = g.sum_all(g.mul(f.c.rows, f.d_rows));
    for (std::size_t j = 0; j < f.c.hidden.size(); ++j) {
      f.hidden.emplace_back(g.elements(f.c.hidden[j]));
      f.d_hidden.push_back(f.c.in.add(g, {cap * shape.readouts[j], kH}));
      loss = g.add(loss, g.sum_all(g.mul(f.c.hidden[j], f.d_hidden[j])));
    }
    f.grads = g.gradients(loss, f.c.params.nodes());
    for (const Node d : f.grads) f.bufs.emplace_back(g.elements(d));
    slot = std::move(made);
    return *slot;
  }

  template <typename HeadSet>
  Step<HeadSet>& step_graph(Stack& stack, const UniShape& shape, std::size_t n, HeadSet& heads) {
    const int cap = capacity(n);
    auto& slot = steps_[{std::type_index(typeid(HeadSet)), key_of(cap, stack, shape)}];
    if (slot != nullptr) return static_cast<Step<HeadSet>&>(*slot);
    auto made = std::make_unique<Step<HeadSet>>();
    Step<HeadSet>& s = *made;
    build(&s.c, stack, shape, cap);
    Graph& g = *s.c.g;
    s.hp.declare(g, heads);
    const int m = std::max(shape.memory, shape.head_rows);
    Node rows = s.c.rows;
    if (m > shape.memory) {
      rows = g.reshape(g.pad(g.reshape(rows, {cap, shape.memory, kS}), 1, 0, m - shape.memory), {cap * m, kS});
    }
    UniHeadsGraph<Graph> hg{g, {}};
    for (std::size_t j = 0; j < shape.readouts.size(); ++j) {
      hg.jobs.push_back({g, s.hp, s.c.in, s.out, cap, shape.readouts[j], m, s.c.hidden[j], rows});
    }
    const Node loss = heads.build(hg, &s.nodes);
    if (!s.hp.all_taken()) throw std::logic_error("UniStackRun: heads' parameters left over");
    std::vector<Node> wrt = s.c.params.nodes();
    wrt.insert(wrt.end(), s.hp.nodes().begin(), s.hp.nodes().end());
    s.grads = g.gradients(loss, wrt);
    for (const Node d : s.grads) s.bufs.emplace_back(g.elements(d));
    slot = std::move(made);
    return static_cast<Step<HeadSet>&>(*slot);
  }

  static void bind_inputs(Chain& c, Stack& stack, std::vector<Bind>* in) {
    c.params.upload(stack);
    c.params.bind(in);
    c.in.bind(in);
  }

  // The passes into the graph's inputs, every input zeroed first.
  static void pack(Chain& c, const std::vector<Pass>& passes) {
    const UniShape& s = c.shape;
    const std::size_t n = static_cast<std::size_t>(s.rows());
    if (static_cast<int>(passes.size()) > c.batch) throw std::length_error("UniStackRun: batch over capacity");
    c.in.zero();
    Builder::clear_ids(c.in, c.block);
    float* keys = c.in[c.keys].data();
    std::fill(keys, keys + static_cast<std::size_t>(c.batch) * n, Builder::kNoKey);
    // A job's readouts are no keys but to themselves.
    float* blocked = c.in[c.blocked].data();
    for (std::size_t j = 0; j < s.readouts.size(); ++j) {
      const std::size_t from = static_cast<std::size_t>(s.readout_at(j)), to = from + static_cast<std::size_t>(s.readouts[j]);
      for (std::size_t r = 0; r < n; ++r) {
        if (r < from || r >= to) std::fill(blocked + r * n + from, blocked + r * n + to, Builder::kNoKey);
      }
    }
    float* wmask = c.in[c.wmask].data();
    const auto put = [&](std::size_t b, int at, int room, const std::vector<Input>& rows) {
      if (static_cast<int>(rows.size()) > room) throw std::length_error("UniStackRun: a block overflows");
      for (std::size_t i = 0; i < rows.size(); ++i) {
        const std::size_t row = b * n + static_cast<std::size_t>(at) + i;
        Builder::put_row(c.in, c.block, static_cast<int>(row), rows[i]);
        Layout::put_write_mask(wmask + row * Layout::kState, rows[i]);
        keys[row] = 0.0f;
      }
    };
    for (std::size_t b = 0; b < passes.size(); ++b) {
      const Pass& p = passes[b];
      if (p.readouts.size() != s.readouts.size()) throw std::invalid_argument("UniStackRun: readouts for each job");
      put(b, 0, s.memory, *p.memory);
      if (p.query != nullptr) put(b, s.memory, s.query, *p.query);
      for (std::size_t j = 0; j < p.readouts.size(); ++j) put(b, s.readout_at(j), s.readouts[j], *p.readouts[j]);
      if constexpr (Stack::kStrengths > 0) {
        std::vector<const Input*> rows;
        std::vector<std::size_t> at;  // each row's, in the graph's block
        const auto take = [&](int from, const std::vector<Input>& block) {
          for (std::size_t i = 0; i < block.size(); ++i) {
            rows.push_back(&block[i]);
            at.push_back(static_cast<std::size_t>(from) + i);
          }
        };
        take(0, *p.memory);
        if (p.query != nullptr) take(s.memory, *p.query);
        for (std::size_t j = 0; j < p.readouts.size(); ++j) take(s.readout_at(j), *p.readouts[j]);
        float* l = c.in[c.links].data() + b * Stack::kStrengths * n * n;
        uni_link_pairs<Layout>(rows, [&](std::size_t k, std::size_t i, std::size_t j) { l[(k * n + at[i]) * n + at[j]] = 1.0f; });
      }
    }
  }

  std::map<Key, std::unique_ptr<Fwd>> fwd_;
  std::map<std::pair<std::type_index, Key>, std::unique_ptr<AnyStep>> steps_;
  Fwd* last_ = nullptr;
};

}  // namespace graph
}  // namespace zf
