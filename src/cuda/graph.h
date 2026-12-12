#pragma once

// zf::cuda::Graph: the CUDA backend of ztensor's backend-neutral graph API.
// The same ops, shapes, autodiff and run() semantics as zf::apple::Graph and
// zf::cpu::Graph -- so a model's graph code (graph/nn.h,
// graph/lowrescross.h, graph/focuscross.h) runs unchanged on the CUDA GPU.
//
// Buffers are CUDA managed memory: the CPU and the GPU may both address
// them (the way the Apple backend's buffers are shared), so feeding an
// input, reading a result and the Params/WeightRuns helpers are plain host
// stores and loads. A run synchronizes before it returns.
//
// Built only with ztensor's CUDA target (ZTENSOR_CUDA); requires the CUDA
// toolkit (cudart; no other library).

#include <cstdint>
#include <memory>
#include <vector>

namespace zf {
namespace cuda {

// Whether this machine has a CUDA device.
bool available();
// Bytes allocated for this process's graph buffers now.
std::size_t allocated_bytes();

// Managed memory: n floats or n int32s. Copies share the memory (a handle).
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

struct Node {
  int id = -1;
  bool valid() const { return id >= 0; }
};

using Shape = std::vector<int>;

class Graph {
 public:
  // The backend-neutral API names these through Graph.
  using Node = zf::cuda::Node;
  using Buffer = zf::cuda::Buffer;
  using Shape = zf::cuda::Shape;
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

  Node input(const Shape& shape);
  Node input_ints(const Shape& shape);

  Shape shape(Node n) const;
  std::size_t elements(Node n) const;

  Node constant(double v);
  Node zeros(const Shape& shape);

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
  Node greater(Node a, Node b);
  Node stop_gradient(Node a);

  Node sum(Node a, const std::vector<int>& axes);
  Node max(Node a, const std::vector<int>& axes);
  Node sum_all(Node a);

  Node matmul(Node a, Node b);
  Node transpose(Node a, int axis0, int axis1);
  Node reshape(Node a, const Shape& shape);
  Node slice(Node a, int axis, int start, int length);
  Node pad(Node a, int axis, int before, int after);
  Node concat(const std::vector<Node>& parts, int axis);
  Node one_hot(Node ids, int depth);
  Node gather(Node a, Node ids, int axis);
  Node softmax(Node a, int axis);
  Node softmax_ce(Node logits, Node target);

  std::vector<Node> gradients(Node loss, const std::vector<Node>& wrt);

  // One run: every input bound to a buffer of its size, the outputs written
  // into theirs. Returns when the GPU is done.
  void run(const std::vector<Bind>& inputs, const std::vector<Bind>& outputs);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cuda
}  // namespace zf
