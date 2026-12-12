#pragma once

// zf::cpu::Graph: the CPU backend of ztensor's backend-neutral graph API.
// The same ops, shapes, autodiff and run() semantics as zf::apple::Graph
// (apple/graph.h), executed on the host -- so a model's graph code
// (graph/nn.h, graph/lowrescross.h, graph/focuscross.h) runs unchanged on
// the CPU, on the Apple GPU and on CUDA.
//
// The graph is built once and run many times: every run recomputes the
// whole forward graph, then the requested gradients. Values are float32,
// except integer ids (input_ints, one_hot, gather). Buffers are host
// memory; like the Apple backend's shared buffers they are copied into the
// graph on a run and out of it after, so a buffer bound as an input and an
// output sees the old value in, the new one out.
//
// This is the reference the other backends are checked against: the tests
// run the same op-level cases on it and on the device.

#include <cstdint>
#include <memory>
#include <vector>

namespace zf {
namespace cpu {

// The CPU is always there.
bool available();
std::size_t allocated_bytes();

// Host memory: n floats or n int32s. Copies share the memory (a handle).
class Buffer {
 public:
  enum class Type { kFloat, kInt };

  Buffer() = default;
  explicit Buffer(std::size_t n, Type type = Type::kFloat);

  bool empty() const { return impl_ == nullptr; }
  std::size_t size() const;
  Type type() const;
  float* data();
  const float* data() const;
  std::int32_t* ints();
  const std::int32_t* ints() const;
  void zero();

 private:
  friend class Graph;
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

// A tensor of the graph being built.
struct Node {
  int id = -1;
  bool valid() const { return id >= 0; }
};

using Shape = std::vector<int>;

class Graph {
 public:
  // The backend-neutral API names these through Graph.
  using Node = zf::cpu::Node;
  using Buffer = zf::cpu::Buffer;
  using Shape = zf::cpu::Shape;
  struct Bind {
    Node node;
    Buffer buffer;
  };

  Graph();
  ~Graph();
  Graph(Graph&&) noexcept;
  Graph& operator=(Graph&&) noexcept;
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  // Fed by a buffer at every run.
  Node input(const Shape& shape);
  Node input_ints(const Shape& shape);

  Shape shape(Node n) const;
  std::size_t elements(Node n) const;

  // A scalar; broadcasts like any operand.
  Node constant(double v);
  Node zeros(const Shape& shape);

  // Elementwise, with numpy-style broadcasting.
  Node add(Node a, Node b);
  Node sub(Node a, Node b);
  Node mul(Node a, Node b);
  Node div(Node a, Node b);
  Node maximum(Node a, Node b);
  Node minimum(Node a, Node b);
  Node neg(Node a);
  Node exp(Node a);
  Node log(Node a);
  Node abs(Node a);
  Node sqrt(Node a);
  Node rsqrt(Node a);
  Node square(Node a);
  Node relu(Node a);
  Node sigmoid(Node a);
  // 1 where a > b, else 0.
  Node greater(Node a, Node b);
  // a, through which no gradient flows: a loss term that reads it treats it
  // as a constant (a label made from the model's own output).
  Node stop_gradient(Node a);

  // Reductions over `axes` (negative counts from the end); the reduced axes
  // stay, with length 1. As MPSGraph, max has no gradient: a loss must not
  // depend on it.
  Node sum(Node a, const std::vector<int>& axes);
  Node max(Node a, const std::vector<int>& axes);
  // Every element, to a scalar of shape [1].
  Node sum_all(Node a);

  // [..., n, k] x [..., k, m] -> [..., n, m]; leading axes broadcast.
  Node matmul(Node a, Node b);
  Node transpose(Node a, int axis0, int axis1);
  Node reshape(Node a, const Shape& shape);
  Node slice(Node a, int axis, int start, int length);
  // Zeros before and after along `axis`.
  Node pad(Node a, int axis, int before, int after);
  Node concat(const std::vector<Node>& parts, int axis);
  // ids (int32) -> one-hot rows of `depth` floats on a new last axis. An id
  // outside [0, depth) gives a row of zeros.
  Node one_hot(Node ids, int depth);
  // The slices of `a` along `axis` at `ids` (int32, each in range): a [R, d]
  // gathered at ids [n] is [n, d]. Its gradient adds into the rows gathered.
  Node gather(Node a, Node ids, int axis);
  Node softmax(Node a, int axis);
  // zf::softmax_ce per row: -sum(target log softmax(logits)) over the last
  // axis, with a one-hot (or any distribution) target; [..., 1].
  Node softmax_ce(Node logits, Node target);

  // d(loss)/d(each of wrt). `loss` must be a scalar ([1] or []). A tensor
  // the loss does not depend on gets zeros.
  std::vector<Node> gradients(Node loss, const std::vector<Node>& wrt);

  // One run: every input bound to a buffer of its size, the outputs written
  // into theirs. Returns when the run is done (the CPU runs it inline).
  void run(const std::vector<Bind>& inputs, const std::vector<Bind>& outputs);

  // The graph's storage, opaque to users; the implementation's entry points
  // in graph.cpp need its types.
  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace cpu
}  // namespace zf
