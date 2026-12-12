// zf::cuda::Graph: the CUDA backend of the backend-neutral graph API,
// against zf::apple::Graph's semantics. See cuda/graph.h.

#include "cuda/graph.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace zf {
namespace cuda {

namespace {

constexpr int kMaxRank = 8;
constexpr int kBlock = 256;

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("zf::cuda: ") + what + ": " + cudaGetErrorString(e));
}

std::size_t prod(const Shape& s) {
  std::size_t n = 1;
  for (int d : s) n *= static_cast<std::size_t>(d);
  return n;
}

// A row-major shape with its strides.
struct Meta {
  int rank = 0;
  int shape[kMaxRank]{};
  int strides[kMaxRank]{};
};

Meta meta_of(const Shape& s) {
  if (s.size() > static_cast<std::size_t>(kMaxRank)) throw std::invalid_argument("zf::cuda: rank too large");
  Meta m;
  m.rank = static_cast<int>(s.size());
  for (int d = 0; d < m.rank; ++d) m.shape[d] = s[static_cast<std::size_t>(d)];
  int st = 1;
  for (int d = m.rank; d-- > 0;) {
    m.strides[d] = st;
    st *= m.shape[d];
  }
  return m;
}

Shape broadcast_shape(const Shape& a, const Shape& b) {
  const std::size_t rank = std::max(a.size(), b.size());
  Shape out(rank, 1);
  for (std::size_t d = 0; d < rank; ++d) {
    const int da = d + a.size() >= rank ? a[d + a.size() - rank] : 1;
    const int db = d + b.size() >= rank ? b[d + b.size() - rank] : 1;
    if (da != db && da != 1 && db != 1) throw std::invalid_argument("zf::cuda: shapes do not broadcast");
    out[d] = std::max(da, db);
  }
  return out;
}

// `from` mapped over `to` (out shape): a stride of 0 where it broadcasts.
Meta bcast_of(const Shape& from, const Shape& to) {
  Meta m;
  m.rank = static_cast<int>(to.size());
  const Meta f = meta_of(from);
  const std::size_t off = to.size() - from.size();
  for (std::size_t d = 0; d < to.size(); ++d) {
    m.shape[d] = to[d];
    m.strides[d] = d >= off && f.shape[d - off] != 1 ? f.strides[d - off] : 0;
  }
  return m;
}

// The output coordinate to the input's: prefix / ids / suffix, as strides.
struct GatherMeta {
  Meta out;
  Meta ids;
  int a_strides[kMaxRank]{};
  int prefix_rank = 0, ids_rank = 0, suffix_rank = 0;
  int axis = 0;
  int dim = 0;
};

inline GatherMeta gather_meta(const Shape& as, const Shape& is, int axis) {
  GatherMeta m;
  m.axis = axis;
  m.prefix_rank = axis;
  m.ids_rank = static_cast<int>(is.size());
  m.suffix_rank = static_cast<int>(as.size()) - axis - 1;
  m.dim = as[static_cast<std::size_t>(axis)];
  Shape out(as.begin(), as.begin() + axis);
  out.insert(out.end(), is.begin(), is.end());
  out.insert(out.end(), as.begin() + axis + 1, as.end());
  m.out = meta_of(out);
  m.ids = meta_of(is);
  const Meta am = meta_of(as);
  for (int d = 0; d < am.rank; ++d) m.a_strides[d] = am.strides[d];
  return m;
}

int norm_axis(const Shape& s, int a) {
  const int rank = static_cast<int>(s.size());
  if (a < 0) a += rank;
  if (a < 0 || a >= rank) throw std::invalid_argument("zf::cuda: bad axis");
  return a;
}

std::vector<int> norm_axes(const Shape& s, const std::vector<int>& axes, Shape* out) {
  std::vector<int> a;
  for (int x : axes) a.push_back(norm_axis(s, x));
  *out = s;
  for (int x : a) out->at(static_cast<std::size_t>(x)) = 1;
  return a;
}

std::size_t allocated = 0;

float* alloc_floats(std::size_t n) {
  float* p = nullptr;
  check(cudaMallocManaged(&p, (n > 0 ? n : 1) * sizeof(float)), "cudaMallocManaged");
  check(cudaMemset(p, 0, (n > 0 ? n : 1) * sizeof(float)), "cudaMemset");
  allocated += (n > 0 ? n : 1) * sizeof(float);
  return p;
}
std::int32_t* alloc_ints(std::size_t n) {
  std::int32_t* p = nullptr;
  check(cudaMallocManaged(&p, (n > 0 ? n : 1) * sizeof(std::int32_t)), "cudaMallocManaged");
  check(cudaMemset(p, 0, (n > 0 ? n : 1) * sizeof(std::int32_t)), "cudaMemset");
  allocated += (n > 0 ? n : 1) * sizeof(std::int32_t);
  return p;
}

enum class Op {
  kInput, kInputInts, kConstant, kZeros, kAdd, kSub, kMul, kDiv, kMaximum, kMinimum,
  kNeg, kExp, kLog, kAbs, kSqrt, kRsqrt, kSquare, kRelu, kSigmoid, kGreater, kStopGradient,
  kSum, kMax, kSumAll, kMatmul, kTranspose, kReshape, kSlice, kPad, kConcat, kOneHot, kGather,
  kSoftmax, kSoftmaxCE, kGradient,
};

// --- kernels ---

__device__ inline std::size_t mapped(const Meta& m, std::size_t li) {
  std::size_t r = 0;
  for (int d = m.rank; d-- > 0;) {
    const int c = static_cast<int>(li % static_cast<std::size_t>(m.shape[d]));
    li /= static_cast<std::size_t>(m.shape[d]);
    r += static_cast<std::size_t>(c) * static_cast<std::size_t>(m.strides[d]);
  }
  return r;
}

__global__ void k_unary(int op, const float* a, float* y, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = a[i];
  switch (op) {
    case 0: y[i] = -v; break;
    case 1: y[i] = expf(v); break;
    case 2: y[i] = logf(v); break;
    case 3: y[i] = fabsf(v); break;
    case 4: y[i] = sqrtf(v); break;
    case 5: y[i] = rsqrtf(v); break;
    case 6: y[i] = v * v; break;
    case 7: y[i] = v > 0.0f ? v : 0.0f; break;
    case 8: y[i] = 1.0f / (1.0f + expf(-v)); break;
    default: y[i] = v; break;  // stop_gradient, copy
  }
}

__global__ void k_binary(int op, const float* a, const float* b, float* y, Meta ma, Meta mb, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float av = a[mapped(ma, i)], bv = b[mapped(mb, i)];
  switch (op) {
    case 0: y[i] = av + bv; break;
    case 1: y[i] = av - bv; break;
    case 2: y[i] = av * bv; break;
    case 3: y[i] = av / bv; break;
    case 4: y[i] = fmaxf(av, bv); break;
    case 5: y[i] = fminf(av, bv); break;
    default: y[i] = av > bv ? 1.0f : 0.0f; break;
  }
}

__global__ void k_unary_bwd(int op, const float* a, const float* y, const float* g, float* da, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = a[i], dy = y[i], gi = g[i];
  float d = 0.0f;
  switch (op) {
    case 0: d = -gi; break;
    case 1: d = gi * dy; break;
    case 2: d = gi / v; break;
    case 3: d = gi * (v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f)); break;
    case 4: d = gi / (2.0f * dy); break;
    case 5: d = -0.5f * gi * dy * dy * dy; break;
    case 6: d = 2.0f * gi * v; break;
    case 7: d = v > 0.0f ? gi : 0.0f; break;
    case 8: d = gi * dy * (1.0f - dy); break;
    default: d = gi; break;
  }
  atomicAdd(da + i, d);
}

__global__ void k_binary_bwd(int op, const float* a, const float* b, const float* g, float* da, float* db, Meta ma,
                             Meta mb, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::size_t ia = mapped(ma, i), ib = mapped(mb, i);
  const float av = a[ia], bv = b[ib], gi = g[i];
  switch (op) {
    case 0:
      atomicAdd(da + ia, gi);
      atomicAdd(db + ib, gi);
      break;
    case 1:
      atomicAdd(da + ia, gi);
      atomicAdd(db + ib, -gi);
      break;
    case 2:
      atomicAdd(da + ia, gi * bv);
      atomicAdd(db + ib, gi * av);
      break;
    case 3:
      atomicAdd(da + ia, gi / bv);
      atomicAdd(db + ib, -gi * av / (bv * bv));
      break;
    case 4:
      if (av >= bv) atomicAdd(da + ia, gi); else atomicAdd(db + ib, gi);
      break;
    case 5:
      if (av <= bv) atomicAdd(da + ia, gi); else atomicAdd(db + ib, gi);
      break;
    default: break;  // greater: no gradient
  }
}

// y[out(i)] = x[i] for i over `map`'s shape; map.strides are the output's.
__global__ void k_place(const float* x, float* y, Meta map, std::size_t n) {  // pad/concat forward
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[mapped(map, i)] = x[i];
}
// y[i] = x[base + dot] (slice/transpose forward)
__global__ void k_gather(const float* x, float* y, Meta map, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[i] = x[mapped(map, i)];
}
// d[base + dot(i)] += g[i] (slice/transpose backward)
__global__ void k_scatter(const float* g, float* d, Meta map, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  atomicAdd(d + mapped(map, i), g[i]);
}
// d[i] += g[base + dot(i)] (pad/concat backward)
__global__ void k_gather_add(const float* g, float* d, Meta map, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  atomicAdd(d + i, g[mapped(map, i)]);
}

__global__ void k_add(const float* x, float* y, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += x[i];
}
__global__ void k_fill(float* y, float v, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = v;
}
__global__ void k_broadcast(const float* s, float* y, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = s[0];
}
__global__ void k_sum_all(const float* x, float* y, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(y, x[i]);
}
// out(i) = sum over the input elements that map to it; map.shape is the input.
__global__ void k_sum_fwd(const float* x, float* y, Meta map, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(y + mapped(map, i), x[i]);
}
// One thread per output: the maximum over the inputs that map to it.
__global__ void k_max_fwd(const float* x, float* y, Meta map, std::size_t n_in, std::size_t n_out) {
  const std::size_t o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= n_out) return;
  float m = -1e30f;
  for (std::size_t i = 0; i < n_in; ++i) {
    if (mapped(map, i) == o) m = fmaxf(m, x[i]);
  }
  y[o] = m;
}

// out(i) = one-hot of ids at i: ids shape, depth `depth`.
__global__ void k_one_hot(const std::int32_t* ids, float* y, int depth, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int id = ids[i];
  for (int j = 0; j < depth; ++j) {
    y[i * static_cast<std::size_t>(depth) + static_cast<std::size_t>(j)] =
        (id >= 0 && id == j) ? 1.0f : 0.0f;
  }
}

__device__ inline std::size_t gather_src(const GatherMeta& m, std::size_t li, const std::int32_t* ids) {
  int c[kMaxRank];
  for (int d = m.out.rank; d-- > 0;) {
    c[d] = static_cast<int>(li % static_cast<std::size_t>(m.out.shape[d]));
    li /= static_cast<std::size_t>(m.out.shape[d]);
  }
  std::size_t pre = 0, il = 0, suf = 0;
  for (int d = 0; d < m.prefix_rank; ++d) pre += static_cast<std::size_t>(c[d]) * static_cast<std::size_t>(m.a_strides[d]);
  for (int d = 0; d < m.ids_rank; ++d) il += static_cast<std::size_t>(c[m.prefix_rank + d]) * static_cast<std::size_t>(m.ids.strides[d]);
  for (int d = 0; d < m.suffix_rank; ++d) {
    suf += static_cast<std::size_t>(c[m.prefix_rank + m.ids_rank + d]) *
           static_cast<std::size_t>(m.a_strides[m.axis + 1 + d]);
  }
  int id = ids[il];
  if (id < 0) id = 0;
  if (id >= m.dim) id = m.dim - 1;
  return pre + static_cast<std::size_t>(id) * static_cast<std::size_t>(m.a_strides[m.axis]) + suf;
}

__global__ void k_gather_fwd(const float* a, const std::int32_t* ids, float* y, GatherMeta m, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a[gather_src(m, i, ids)];
}

__global__ void k_gather_bwd(const float* g, const std::int32_t* ids, float* da, GatherMeta m, std::size_t n) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(da + gather_src(m, i, ids), g[i]);
}

__global__ void k_softmax(const float* x, float* y, int dim, int inner, std::size_t rows) {
  const std::size_t r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const std::size_t outer = r / static_cast<std::size_t>(inner);
  const std::size_t q = r % static_cast<std::size_t>(inner);
  const std::size_t base = outer * static_cast<std::size_t>(dim) * static_cast<std::size_t>(inner) + q;
  float top = -1e30f;
  for (int j = 0; j < dim; ++j) top = fmaxf(top, x[base + static_cast<std::size_t>(j) * inner]);
  float z = 0.0f;
  for (int j = 0; j < dim; ++j) z += expf(x[base + static_cast<std::size_t>(j) * inner] - top);
  for (int j = 0; j < dim; ++j) y[base + static_cast<std::size_t>(j) * inner] = expf(x[base + static_cast<std::size_t>(j) * inner] - top) / z;
}

__global__ void k_softmax_bwd(const float* y, const float* g, float* dx, int dim, int inner, std::size_t rows) {
  const std::size_t r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const std::size_t outer = r / static_cast<std::size_t>(inner);
  const std::size_t q = r % static_cast<std::size_t>(inner);
  const std::size_t base = outer * static_cast<std::size_t>(dim) * static_cast<std::size_t>(inner) + q;
  float dot = 0.0f;
  for (int j = 0; j < dim; ++j) dot += g[base + static_cast<std::size_t>(j) * inner] * y[base + static_cast<std::size_t>(j) * inner];
  for (int j = 0; j < dim; ++j) {
    const std::size_t at = base + static_cast<std::size_t>(j) * inner;
    dx[at] = y[at] * (g[at] - dot);
  }
}

__global__ void k_ce_fwd(const float* l, const float* t, float* y, int dim, std::size_t rows) {
  const std::size_t r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const std::size_t base = r * static_cast<std::size_t>(dim);
  float top = -1e30f;
  for (int j = 0; j < dim; ++j) top = fmaxf(top, l[base + j]);
  float z = 0.0f;
  for (int j = 0; j < dim; ++j) z += expf(l[base + j] - top);
  const float lse = top + logf(z);
  float ce = 0.0f;
  for (int j = 0; j < dim; ++j) ce += t[base + j] * (lse - l[base + j]);
  y[r] = ce;
}

__global__ void k_ce_bwd(const float* l, const float* t, const float* g, float* dl, int dim, std::size_t rows) {
  const std::size_t r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const std::size_t base = r * static_cast<std::size_t>(dim);
  float top = -1e30f;
  for (int j = 0; j < dim; ++j) top = fmaxf(top, l[base + j]);
  float z = 0.0f, sum_t = 0.0f;
  for (int j = 0; j < dim; ++j) {
    z += expf(l[base + j] - top);
    sum_t += t[base + j];
  }
  for (int j = 0; j < dim; ++j) {
    const float p = expf(l[base + j] - top) / z;
    dl[base + j] = g[r] * (p * sum_t - t[base + j]);
  }
}

// One thread per output element; a and b are one 2D slice [n,k] x [k,m].
__global__ void k_matmul(const float* a, const float* b, float* y, int n, int k, int m) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (col >= m || row >= n) return;
  float s = 0.0f;
  for (int p = 0; p < k; ++p) s += a[row * k + p] * b[p * m + col];
  y[row * m + col] = s;
}

__global__ void k_matmul_da(const float* g, const float* b, float* da, int n, int k, int m) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (col >= k || row >= n) return;
  float s = 0.0f;
  for (int j = 0; j < m; ++j) s += g[row * m + j] * b[col * m + j];
  atomicAdd(da + row * k + col, s);
}

__global__ void k_matmul_db(const float* a, const float* g, float* db, int n, int k, int m) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (col >= m || row >= k) return;
  float s = 0.0f;
  for (int i = 0; i < n; ++i) s += a[i * k + row] * g[i * m + col];
  atomicAdd(db + row * m + col, s);
}

int blocks(std::size_t n) { return static_cast<int>((n + kBlock - 1) / kBlock); }

}  // namespace

// --- Buffer -------------------------------------------------------------------

struct Buffer::Impl {
  std::size_t n = 0;
  Type type = Type::kFloat;
  float* f = nullptr;
  std::int32_t* i = nullptr;
  ~Impl() {
    if (f != nullptr) cudaFree(f);
    if (i != nullptr) cudaFree(i);
  }
};

Buffer::Buffer(std::size_t n, Type type) : impl_(std::make_shared<Impl>()) {
  if (!available()) throw std::runtime_error("zf::cuda: no CUDA device");
  impl_->n = n;
  impl_->type = type;
  if (type == Type::kFloat) {
    impl_->f = alloc_floats(n);
  } else {
    impl_->i = alloc_ints(n);
  }
}

std::size_t Buffer::size() const { return impl_ ? impl_->n : 0; }
Buffer::Type Buffer::type() const { return impl_ ? impl_->type : Type::kFloat; }
float* Buffer::data() { return impl_->f; }
const float* Buffer::data() const { return impl_->f; }
std::int32_t* Buffer::ints() { return impl_->i; }
const std::int32_t* Buffer::ints() const { return impl_->i; }
void Buffer::zero() {
  if (!impl_) return;
  if (impl_->f != nullptr) std::fill(impl_->f, impl_->f + impl_->n, 0.0f);
  if (impl_->i != nullptr) std::fill(impl_->i, impl_->i + impl_->n, 0);
}

// --- Graph --------------------------------------------------------------------

struct Graph::Impl {
  struct Entry {
    Op op;
    Shape shape;
    bool ints = false;
    std::vector<int> in;
    double v = 0.0;
    std::vector<int> axes;
    int a = 0, b = 0;
    float* f = nullptr;
    std::int32_t* iv = nullptr;
  };
  struct Task {
    int loss = -1;
    std::vector<int> wrt, out;
  };

  std::vector<Entry> nodes;
  std::vector<Task> tasks;

  int push(Entry e) {
    const int id = static_cast<int>(nodes.size());
    nodes.push_back(std::move(e));
    return id;
  }
  const Entry& at(Node n) const {
    if (n.id < 0 || n.id >= static_cast<int>(nodes.size())) throw std::invalid_argument("zf::cuda: bad node");
    return nodes[static_cast<std::size_t>(n.id)];
  }
  void ensure(int id) {
    Entry& e = nodes[static_cast<std::size_t>(id)];
    const std::size_t n = prod(e.shape);
    if (e.ints) {
      if (e.iv == nullptr) e.iv = alloc_ints(n);
      return;
    }
    if (e.f == nullptr) e.f = alloc_floats(n);
  }

  void forward(int id);
  void vjp(int id, std::vector<float*>& d);
  void backward(const Task& t);
};

void Graph::Impl::forward(int id) {
  Entry& e = nodes[static_cast<std::size_t>(id)];
  ensure(id);
  const auto in_f = [&](std::size_t i) { return nodes[static_cast<std::size_t>(e.in.at(i))].f; };
  const auto in_s = [&](std::size_t i) -> const Shape& { return nodes[static_cast<std::size_t>(e.in.at(i))].shape; };
  const std::size_t n = prod(e.shape);
  switch (e.op) {
    case Op::kInput:
    case Op::kInputInts:
    case Op::kGradient:
      return;
    case Op::kConstant:
      k_fill<<<blocks(n), kBlock>>>(e.f, static_cast<float>(e.v), n);
      return;
    case Op::kZeros:
      check(cudaMemset(e.f, 0, n * sizeof(float)), "memset");
      return;
    case Op::kNeg:
    case Op::kExp:
    case Op::kLog:
    case Op::kAbs:
    case Op::kSqrt:
    case Op::kRsqrt:
    case Op::kSquare:
    case Op::kRelu:
    case Op::kSigmoid:
    case Op::kStopGradient: {
      int op = 0;
      switch (e.op) {
        case Op::kNeg: op = 0; break;
        case Op::kExp: op = 1; break;
        case Op::kLog: op = 2; break;
        case Op::kAbs: op = 3; break;
        case Op::kSqrt: op = 4; break;
        case Op::kRsqrt: op = 5; break;
        case Op::kSquare: op = 6; break;
        case Op::kRelu: op = 7; break;
        case Op::kSigmoid: op = 8; break;
        default: op = 9; break;
      }
      k_unary<<<blocks(n), kBlock>>>(op, in_f(0), e.f, n);
      return;
    }
    case Op::kAdd:
    case Op::kSub:
    case Op::kMul:
    case Op::kDiv:
    case Op::kMaximum:
    case Op::kMinimum:
    case Op::kGreater: {
      int op = 0;
      switch (e.op) {
        case Op::kAdd: op = 0; break;
        case Op::kSub: op = 1; break;
        case Op::kMul: op = 2; break;
        case Op::kDiv: op = 3; break;
        case Op::kMaximum: op = 4; break;
        case Op::kMinimum: op = 5; break;
        default: op = 6; break;
      }
      k_binary<<<blocks(n), kBlock>>>(op, in_f(0), in_f(1), e.f, bcast_of(in_s(0), e.shape), bcast_of(in_s(1), e.shape), n);
      return;
    }
    case Op::kSum: {
      Shape out;
      const std::vector<int> reduced = norm_axes(in_s(0), e.axes, &out);
      std::vector<bool> is_red(out.size(), false);
      for (int a : reduced) is_red[static_cast<std::size_t>(a)] = true;
      Meta map;
      map.rank = static_cast<int>(in_s(0).size());
      const Meta in_meta = meta_of(in_s(0)), out_meta = meta_of(out);
      std::size_t total = static_cast<std::size_t>(prod(in_s(0)));
      for (std::size_t d = 0; d < map.rank; ++d) {
        map.shape[static_cast<int>(d)] = in_meta.shape[d];
        map.strides[static_cast<int>(d)] = is_red[d] ? 0 : out_meta.strides[d];
      }
      check(cudaMemset(e.f, 0, n * sizeof(float)), "memset");
      k_sum_fwd<<<blocks(total), kBlock>>>(in_f(0), e.f, map, total);
      return;
    }
    case Op::kMax: {
      Shape out;
      const std::vector<int> reduced = norm_axes(in_s(0), e.axes, &out);
      std::vector<bool> is_red(out.size(), false);
      for (int a : reduced) is_red[static_cast<std::size_t>(a)] = true;
      Meta map;
      map.rank = static_cast<int>(in_s(0).size());
      const Meta in_meta = meta_of(in_s(0)), out_meta = meta_of(out);
      for (std::size_t d = 0; d < map.rank; ++d) {
        map.shape[static_cast<int>(d)] = in_meta.shape[d];
        map.strides[static_cast<int>(d)] = is_red[d] ? 0 : out_meta.strides[d];
      }
      k_max_fwd<<<blocks(n), kBlock>>>(in_f(0), e.f, map, prod(in_s(0)), n);
      return;
    }
    case Op::kSumAll:
      check(cudaMemset(e.f, 0, sizeof(float)), "memset");
      k_sum_all<<<blocks(prod(in_s(0))), kBlock>>>(in_f(0), e.f, prod(in_s(0)));
      return;
    case Op::kMatmul: {
      const Shape& as = in_s(0);
      const Shape& bs = in_s(1);
      const int nn = as[as.size() - 2], kk = as.back(), m = bs.back();
      const Shape ab(as.begin(), as.end() - 2), bb(bs.begin(), bs.end() - 2);
      const Shape batch = broadcast_shape(ab, bb);
      const Meta ma = bcast_of(ab, batch), mb = bcast_of(bb, batch);
      const std::size_t nb = prod(batch);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t abase = mapped(ma, b) * static_cast<std::size_t>(nn) * static_cast<std::size_t>(kk);
        const std::size_t bbase = mapped(mb, b) * static_cast<std::size_t>(kk) * static_cast<std::size_t>(m);
        dim3 grid(static_cast<unsigned>(blocks(static_cast<std::size_t>(m))), static_cast<unsigned>(nn));
        k_matmul<<<grid, kBlock>>>(in_f(0) + abase, in_f(1) + bbase, e.f + b * static_cast<std::size_t>(nn) * static_cast<std::size_t>(m),
                                   nn, kk, m);
      }
      return;
    }
    case Op::kTranspose: {
      const Shape& s = in_s(0);
      Meta map = bcast_of(s, e.shape);
      const Meta src = meta_of(s);
      // out coordinate -> input coordinate with the two axes swapped.
      for (int d = 0; d < map.rank; ++d) {
        const int from = d == e.a ? e.b : (d == e.b ? e.a : d);
        map.strides[d] = src.strides[from];
      }
      k_gather<<<blocks(n), kBlock>>>(in_f(0), e.f, map, n);
      return;
    }
    case Op::kReshape:
      check(cudaMemcpy(e.f, in_f(0), n * sizeof(float), cudaMemcpyDeviceToDevice), "copy");
      return;
    case Op::kSlice: {
      Meta map = meta_of(e.shape);
      const Meta src = meta_of(in_s(0));
      for (int d = 0; d < map.rank; ++d) map.strides[d] = src.strides[d];
      // The base offset is folded into the source pointer.
      k_gather<<<blocks(n), kBlock>>>(in_f(0) + static_cast<std::size_t>(e.b) * static_cast<std::size_t>(src.strides[e.a]), e.f,
                                      map, n);
      return;
    }
    case Op::kPad: {
      Meta map;
      map.rank = static_cast<int>(in_s(0).size());
      const Meta in_meta = meta_of(in_s(0)), out_meta = meta_of(e.shape);
      for (int d = 0; d < map.rank; ++d) {
        map.shape[d] = in_meta.shape[d];
        map.strides[d] = out_meta.strides[d];
      }
      check(cudaMemset(e.f, 0, n * sizeof(float)), "memset");
      k_place<<<blocks(prod(in_s(0))), kBlock>>>(in_f(0) + static_cast<std::size_t>(e.b) * static_cast<std::size_t>(out_meta.strides[e.a]),
                                                 e.f, map, prod(in_s(0)));
      return;
    }
    case Op::kConcat: {
      check(cudaMemset(e.f, 0, n * sizeof(float)), "memset");
      const Meta out_meta = meta_of(e.shape);
      int off = 0;
      for (int part : e.in) {
        const Shape& ps = nodes[static_cast<std::size_t>(part)].shape;
        Meta map;
        map.rank = static_cast<int>(ps.size());
        const Meta pmeta = meta_of(ps);
        for (int d = 0; d < map.rank; ++d) {
          map.shape[d] = pmeta.shape[d];
          map.strides[d] = out_meta.strides[d];
        }
        const std::size_t base = static_cast<std::size_t>(off) * static_cast<std::size_t>(out_meta.strides[e.a]);
        k_place<<<blocks(prod(ps)), kBlock>>>(nodes[static_cast<std::size_t>(part)].f, e.f + base, map, prod(ps));
        off += ps[static_cast<std::size_t>(e.a)];
      }
      return;
    }
    case Op::kOneHot: {
      const std::size_t rows = prod(in_s(0));
      check(cudaMemset(e.f, 0, n * sizeof(float)), "memset");
      k_one_hot<<<blocks(rows), kBlock>>>(nodes[static_cast<std::size_t>(e.in[0])].iv, e.f, e.b, rows);
      return;
    }
    case Op::kGather: {
      const GatherMeta m = gather_meta(in_s(0), in_s(1), e.a);
      const std::size_t rows = prod(in_s(1));
      k_gather_fwd<<<blocks(n), kBlock>>>(in_f(0), nodes[static_cast<std::size_t>(e.in[1])].iv, e.f, m, n);
      (void)rows;
      return;
    }
    case Op::kSoftmax: {
      const Shape& s = in_s(0);
      const int dim = s[static_cast<std::size_t>(e.a)];
      const int inner = static_cast<int>(prod(Shape(s.begin() + e.a + 1, s.end())));
      const std::size_t rows = prod(s) / static_cast<std::size_t>(dim);
      k_softmax<<<blocks(rows), kBlock>>>(in_f(0), e.f, dim, inner, rows);
      return;
    }
    case Op::kSoftmaxCE: {
      const Shape& s = in_s(0);
      const int dim = s.back();
      const std::size_t rows = prod(s) / static_cast<std::size_t>(dim);
      k_ce_fwd<<<blocks(rows), kBlock>>>(in_f(0), in_f(1), e.f, dim, rows);
      return;
    }
  }
}

void Graph::Impl::vjp(int id, std::vector<float*>& d) {
  const Entry& e = nodes[static_cast<std::size_t>(id)];
  float* g = d[static_cast<std::size_t>(id)];
  if (g == nullptr) return;
  const auto in_f = [&](std::size_t i) { return nodes[static_cast<std::size_t>(e.in.at(i))].f; };
  const auto in_s = [&](std::size_t i) -> const Shape& { return nodes[static_cast<std::size_t>(e.in.at(i))].shape; };
  const auto add_d = [&](std::size_t i) -> float* {
    const int pid = e.in.at(i);
    Entry& p = nodes[static_cast<std::size_t>(pid)];
    if (p.ints) return nullptr;
    float*& dp = d[static_cast<std::size_t>(pid)];
    if (dp == nullptr) {
      dp = alloc_floats(prod(p.shape));
      check(cudaMemset(dp, 0, prod(p.shape) * sizeof(float)), "memset");
    }
    return dp;
  };
  const std::size_t n = prod(e.shape);
  switch (e.op) {
    case Op::kInput:
    case Op::kInputInts:
    case Op::kConstant:
    case Op::kZeros:
    case Op::kGradient:
    case Op::kStopGradient:
    case Op::kOneHot:
      return;
    case Op::kAdd:
    case Op::kSub:
    case Op::kMul:
    case Op::kDiv:
    case Op::kMaximum:
    case Op::kMinimum:
    case Op::kGreater: {
      int op = 0;
      switch (e.op) {
        case Op::kAdd: op = 0; break;
        case Op::kSub: op = 1; break;
        case Op::kMul: op = 2; break;
        case Op::kDiv: op = 3; break;
        case Op::kMaximum: op = 4; break;
        case Op::kMinimum: op = 5; break;
        default: op = 6; break;
      }
      float* da = add_d(0);
      float* db = add_d(1);
      k_binary_bwd<<<blocks(n), kBlock>>>(op, in_f(0), in_f(1), g, da != nullptr ? da : g, db != nullptr ? db : g,
                                          bcast_of(in_s(0), e.shape), bcast_of(in_s(1), e.shape), n);
      return;
    }
    case Op::kNeg:
    case Op::kExp:
    case Op::kLog:
    case Op::kAbs:
    case Op::kSqrt:
    case Op::kRsqrt:
    case Op::kSquare:
    case Op::kRelu:
    case Op::kSigmoid: {
      int op = 0;
      switch (e.op) {
        case Op::kNeg: op = 0; break;
        case Op::kExp: op = 1; break;
        case Op::kLog: op = 2; break;
        case Op::kAbs: op = 3; break;
        case Op::kSqrt: op = 4; break;
        case Op::kRsqrt: op = 5; break;
        case Op::kSquare: op = 6; break;
        case Op::kRelu: op = 7; break;
        default: op = 8; break;
      }
      float* da = add_d(0);
      if (da != nullptr) k_unary_bwd<<<blocks(n), kBlock>>>(op, in_f(0), e.f, g, da, n);
      return;
    }
    case Op::kSum: {
      float* da = add_d(0);
      if (da == nullptr) return;
      Shape out;
      const std::vector<int> reduced = norm_axes(in_s(0), e.axes, &out);
      std::vector<bool> is_red(out.size(), false);
      for (int a : reduced) is_red[static_cast<std::size_t>(a)] = true;
      Meta map;
      map.rank = static_cast<int>(in_s(0).size());
      const Meta in_meta = meta_of(in_s(0)), out_meta = meta_of(out);
      for (std::size_t dd = 0; dd < map.rank; ++dd) {
        map.shape[static_cast<int>(dd)] = in_meta.shape[dd];
        map.strides[static_cast<int>(dd)] = is_red[dd] ? 0 : out_meta.strides[dd];
      }
      k_gather_add<<<blocks(prod(in_s(0))), kBlock>>>(g, da, map, prod(in_s(0)));
      return;
    }
    case Op::kSumAll: {
      float* da = add_d(0);
      if (da != nullptr) k_broadcast<<<blocks(prod(in_s(0))), kBlock>>>(g, da, prod(in_s(0)));
      return;
    }
    case Op::kMax: {
      std::vector<float> host(n);
      check(cudaMemcpy(host.data(), g, n * sizeof(float), cudaMemcpyDeviceToHost), "max grad");
      for (float v : host) {
        if (v != 0.0f) throw std::logic_error("zf::cuda: max has no gradient");
      }
      return;
    }
    case Op::kMatmul: {
      const Shape& as = in_s(0);
      const Shape& bs = in_s(1);
      const int nn = as[as.size() - 2], kk = as.back(), m = bs.back();
      const Shape ab(as.begin(), as.end() - 2), bb(bs.begin(), bs.end() - 2);
      const Shape batch = broadcast_shape(ab, bb);
      const Meta ma = bcast_of(ab, batch), mb = bcast_of(bb, batch);
      const std::size_t nb = prod(batch);
      float* da = add_d(0);
      float* db = add_d(1);
      for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t abase = mapped(ma, b) * static_cast<std::size_t>(nn) * static_cast<std::size_t>(kk);
        const std::size_t bbase = mapped(mb, b) * static_cast<std::size_t>(kk) * static_cast<std::size_t>(m);
        const std::size_t at = b * static_cast<std::size_t>(nn) * static_cast<std::size_t>(m);
        dim3 gda(static_cast<unsigned>(blocks(static_cast<std::size_t>(kk))), static_cast<unsigned>(nn));
        dim3 gdb(static_cast<unsigned>(blocks(static_cast<std::size_t>(m))), static_cast<unsigned>(kk));
        if (da != nullptr) k_matmul_da<<<gda, kBlock>>>(g + at, in_f(1) + bbase, da + abase, nn, kk, m);
        if (db != nullptr) k_matmul_db<<<gdb, kBlock>>>(in_f(0) + abase, g + at, db + bbase, nn, kk, m);
      }
      return;
    }
    case Op::kTranspose: {
      float* da = add_d(0);
      if (da == nullptr) return;
      const Shape& s = in_s(0);
      Meta map = meta_of(e.shape);
      const Meta src = meta_of(s);
      for (int dd = 0; dd < map.rank; ++dd) {
        const int from = dd == e.a ? e.b : (dd == e.b ? e.a : dd);
        map.strides[dd] = src.strides[from];
      }
      k_scatter<<<blocks(n), kBlock>>>(g, da, map, n);
      return;
    }
    case Op::kReshape: {
      float* da = add_d(0);
      if (da != nullptr) k_add<<<blocks(n), kBlock>>>(g, da, n);
      return;
    }
    case Op::kSlice: {
      float* da = add_d(0);
      if (da == nullptr) return;
      Meta map = meta_of(e.shape);
      const Meta src = meta_of(in_s(0));
      for (int dd = 0; dd < map.rank; ++dd) map.strides[dd] = src.strides[dd];
      k_scatter<<<blocks(n), kBlock>>>(g, da + static_cast<std::size_t>(e.b) * static_cast<std::size_t>(src.strides[e.a]), map, n);
      return;
    }
    case Op::kPad: {
      float* da = add_d(0);
      if (da == nullptr) return;
      Meta map;
      map.rank = static_cast<int>(in_s(0).size());
      const Meta in_meta = meta_of(in_s(0)), out_meta = meta_of(e.shape);
      for (int dd = 0; dd < map.rank; ++dd) {
        map.shape[dd] = in_meta.shape[dd];
        map.strides[dd] = out_meta.strides[dd];
      }
      k_gather_add<<<blocks(prod(in_s(0))), kBlock>>>(
          g + static_cast<std::size_t>(e.b) * static_cast<std::size_t>(out_meta.strides[e.a]), da, map, prod(in_s(0)));
      return;
    }
    case Op::kConcat: {
      const Meta out_meta = meta_of(e.shape);
      int off = 0;
      for (std::size_t k = 0; k < e.in.size(); ++k) {
        const int part = e.in[k];
        Entry& pe = nodes[static_cast<std::size_t>(part)];
        const Shape& ps = pe.shape;
        float* dp = add_d(k);
        Meta map;
        map.rank = static_cast<int>(ps.size());
        const Meta pmeta = meta_of(ps);
        for (int dd = 0; dd < map.rank; ++dd) {
          map.shape[dd] = pmeta.shape[dd];
          map.strides[dd] = out_meta.strides[dd];
        }
        if (dp != nullptr) {
          k_gather_add<<<blocks(prod(ps)), kBlock>>>(
              g + static_cast<std::size_t>(off) * static_cast<std::size_t>(out_meta.strides[e.a]), dp, map, prod(ps));
        }
        off += ps[static_cast<std::size_t>(e.a)];
      }
      return;
    }
    case Op::kGather: {
      float* da = add_d(0);
      if (da == nullptr) return;
      const GatherMeta m = gather_meta(in_s(0), in_s(1), e.a);
      k_gather_bwd<<<blocks(n), kBlock>>>(g, nodes[static_cast<std::size_t>(e.in[1])].iv, da, m, n);
      return;
    }
    case Op::kSoftmax: {
      float* da = add_d(0);
      if (da == nullptr) return;
      const Shape& s = in_s(0);
      const int dim = s[static_cast<std::size_t>(e.a)];
      const int inner = static_cast<int>(prod(Shape(s.begin() + e.a + 1, s.end())));
      const std::size_t rows = prod(s) / static_cast<std::size_t>(dim);
      k_softmax_bwd<<<blocks(rows), kBlock>>>(e.f, g, da, dim, inner, rows);
      return;
    }
    case Op::kSoftmaxCE: {
      float* da = add_d(0);
      if (da == nullptr) return;
      const Shape& s = in_s(0);
      const int dim = s.back();
      const std::size_t rows = prod(s) / static_cast<std::size_t>(dim);
      k_ce_bwd<<<blocks(rows), kBlock>>>(in_f(0), in_f(1), g, da, dim, rows);
      return;
    }
  }
}

void Graph::Impl::backward(const Task& t) {
  std::vector<float*> d(nodes.size(), nullptr);
  const std::size_t seed_n = prod(nodes[static_cast<std::size_t>(t.loss)].shape);
  d[static_cast<std::size_t>(t.loss)] = alloc_floats(seed_n);
  std::fill(d[static_cast<std::size_t>(t.loss)], d[static_cast<std::size_t>(t.loss)] + seed_n, 1.0f);
  for (int i = t.loss; i >= 0; --i) vjp(i, d);
  check(cudaDeviceSynchronize(), "sync");
  for (std::size_t k = 0; k < t.wrt.size(); ++k) {
    const int wid = t.wrt[k];
    const int oid = t.out[k];
    nodes[static_cast<std::size_t>(oid)].f = nodes[static_cast<std::size_t>(oid)].f != nullptr
                                                 ? nodes[static_cast<std::size_t>(oid)].f
                                                 : alloc_floats(prod(nodes[static_cast<std::size_t>(oid)].shape));
    const std::size_t n = prod(nodes[static_cast<std::size_t>(oid)].shape);
    if (d[static_cast<std::size_t>(wid)] == nullptr) {
      check(cudaMemset(nodes[static_cast<std::size_t>(oid)].f, 0, n * sizeof(float)), "zero grad");
    } else {
      check(cudaMemcpy(nodes[static_cast<std::size_t>(oid)].f, d[static_cast<std::size_t>(wid)], n * sizeof(float),
                       cudaMemcpyDeviceToDevice), "grad copy");
    }
  }
  for (float* p : d) {
    if (p != nullptr) cudaFree(p);
  }
}

bool available() {
  static const bool ok = [] {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
  }();
  return ok;
}
std::size_t allocated_bytes() { return allocated; }

Graph::Graph() : impl_(std::make_unique<Impl>()) {
  if (!available()) throw std::runtime_error("zf::cuda: no CUDA device");
}
Graph::~Graph() = default;
Graph::Graph(Graph&&) noexcept = default;
Graph& Graph::operator=(Graph&&) noexcept = default;

Node Graph::input(const Shape& shape) {
  Impl::Entry e{Op::kInput, shape};
  return Node{impl_->push(std::move(e))};
}
Node Graph::input_ints(const Shape& shape) {
  Impl::Entry e{Op::kInputInts, shape};
  e.ints = true;
  return Node{impl_->push(std::move(e))};
}

Shape Graph::shape(Node n) const { return impl_->at(n).shape; }
std::size_t Graph::elements(Node n) const { return prod(impl_->at(n).shape); }

Node Graph::constant(double v) {
  Impl::Entry e{Op::kConstant, {1}};
  e.v = v;
  return Node{impl_->push(std::move(e))};
}
Node Graph::zeros(const Shape& shape) {
  Impl::Entry e{Op::kZeros, shape};
  return Node{impl_->push(std::move(e))};
}

#define ZF_CUDA_BINARY(name, op)                                                                 \
  Node Graph::name(Node a, Node b) {                                                             \
    Impl::Entry e{Op::op, broadcast_shape(impl_->at(a).shape, impl_->at(b).shape)};              \
    e.in = {a.id, b.id};                                                                         \
    return Node{impl_->push(std::move(e))};                                                      \
  }
ZF_CUDA_BINARY(add, kAdd)
ZF_CUDA_BINARY(sub, kSub)
ZF_CUDA_BINARY(mul, kMul)
ZF_CUDA_BINARY(div, kDiv)
ZF_CUDA_BINARY(maximum, kMaximum)
ZF_CUDA_BINARY(minimum, kMinimum)
#undef ZF_CUDA_BINARY

#define ZF_CUDA_UNARY(name, op)                             \
  Node Graph::name(Node a) {                                \
    Impl::Entry e{Op::op, impl_->at(a).shape};              \
    e.in = {a.id};                                          \
    return Node{impl_->push(std::move(e))};                 \
  }
ZF_CUDA_UNARY(neg, kNeg)
ZF_CUDA_UNARY(exp, kExp)
ZF_CUDA_UNARY(log, kLog)
ZF_CUDA_UNARY(abs, kAbs)
ZF_CUDA_UNARY(sqrt, kSqrt)
ZF_CUDA_UNARY(rsqrt, kRsqrt)
ZF_CUDA_UNARY(square, kSquare)
ZF_CUDA_UNARY(relu, kRelu)
ZF_CUDA_UNARY(sigmoid, kSigmoid)
ZF_CUDA_UNARY(stop_gradient, kStopGradient)
#undef ZF_CUDA_UNARY

Node Graph::greater(Node a, Node b) {
  Impl::Entry e{Op::kGreater, broadcast_shape(impl_->at(a).shape, impl_->at(b).shape)};
  e.in = {a.id, b.id};
  return Node{impl_->push(std::move(e))};
}

Node Graph::sum(Node a, const std::vector<int>& axes) {
  Shape out;
  norm_axes(impl_->at(a).shape, axes, &out);
  Impl::Entry e{Op::kSum, out};
  e.in = {a.id};
  e.axes = axes;
  return Node{impl_->push(std::move(e))};
}
Node Graph::max(Node a, const std::vector<int>& axes) {
  Shape out;
  norm_axes(impl_->at(a).shape, axes, &out);
  Impl::Entry e{Op::kMax, out};
  e.in = {a.id};
  e.axes = axes;
  return Node{impl_->push(std::move(e))};
}
Node Graph::sum_all(Node a) {
  Impl::Entry e{Op::kSumAll, {1}};
  e.in = {a.id};
  return Node{impl_->push(std::move(e))};
}

Node Graph::matmul(Node a, Node b) {
  const Shape& as = impl_->at(a).shape;
  const Shape& bs = impl_->at(b).shape;
  if (as.size() < 2 || bs.size() < 2) throw std::invalid_argument("zf::cuda: matmul of a vector");
  Shape out = broadcast_shape(Shape(as.begin(), as.end() - 2), Shape(bs.begin(), bs.end() - 2));
  out.push_back(as[as.size() - 2]);
  out.push_back(bs.back());
  Impl::Entry e{Op::kMatmul, out};
  e.in = {a.id, b.id};
  return Node{impl_->push(std::move(e))};
}
Node Graph::transpose(Node a, int axis0, int axis1) {
  Shape out = impl_->at(a).shape;
  const int a0 = norm_axis(out, axis0), a1 = norm_axis(out, axis1);
  std::swap(out[static_cast<std::size_t>(a0)], out[static_cast<std::size_t>(a1)]);
  Impl::Entry e{Op::kTranspose, out};
  e.in = {a.id};
  e.a = a0;
  e.b = a1;
  return Node{impl_->push(std::move(e))};
}
Node Graph::reshape(Node a, const Shape& shape) {
  if (prod(impl_->at(a).shape) != prod(shape)) throw std::invalid_argument("zf::cuda: reshape size");
  Impl::Entry e{Op::kReshape, shape};
  e.in = {a.id};
  return Node{impl_->push(std::move(e))};
}
Node Graph::slice(Node a, int axis, int start, int length) {
  Shape out = impl_->at(a).shape;
  const int ax = norm_axis(out, axis);
  if (start < 0 || start + length > out[static_cast<std::size_t>(ax)]) throw std::invalid_argument("zf::cuda: slice");
  out[static_cast<std::size_t>(ax)] = length;
  Impl::Entry e{Op::kSlice, out};
  e.in = {a.id};
  e.a = ax;
  e.b = start;
  return Node{impl_->push(std::move(e))};
}
Node Graph::pad(Node a, int axis, int before, int after) {
  Shape out = impl_->at(a).shape;
  const int ax = norm_axis(out, axis);
  out[static_cast<std::size_t>(ax)] += before + after;
  Impl::Entry e{Op::kPad, out};
  e.in = {a.id};
  e.a = ax;
  e.b = before;
  return Node{impl_->push(std::move(e))};
}
Node Graph::concat(const std::vector<Node>& parts, int axis) {
  if (parts.empty()) throw std::invalid_argument("zf::cuda: concat of nothing");
  Shape out = impl_->at(parts[0]).shape;
  const int ax = norm_axis(out, axis);
  int total = 0;
  for (Node p : parts) {
    const Shape& s = impl_->at(p).shape;
    if (s.size() != out.size()) throw std::invalid_argument("zf::cuda: concat shapes");
    for (std::size_t d = 0; d < s.size(); ++d) {
      if (static_cast<int>(d) != ax && s[d] != out[d]) throw std::invalid_argument("zf::cuda: concat shapes");
    }
    total += s[static_cast<std::size_t>(ax)];
  }
  out[static_cast<std::size_t>(ax)] = total;
  Impl::Entry e{Op::kConcat, out};
  e.a = ax;
  for (Node p : parts) e.in.push_back(p.id);
  return Node{impl_->push(std::move(e))};
}
Node Graph::one_hot(Node ids, int depth) {
  Shape out = impl_->at(ids).shape;
  out.push_back(depth);
  Impl::Entry e{Op::kOneHot, out};
  e.in = {ids.id};
  e.b = depth;
  return Node{impl_->push(std::move(e))};
}
Node Graph::gather(Node a, Node ids, int axis) {
  const Shape& as = impl_->at(a).shape;
  const Shape& is = impl_->at(ids).shape;
  const int ax = norm_axis(as, axis);
  Shape out(as.begin(), as.begin() + ax);
  out.insert(out.end(), is.begin(), is.end());
  out.insert(out.end(), as.begin() + ax + 1, as.end());
  Impl::Entry e{Op::kGather, out};
  e.in = {a.id, ids.id};
  e.a = ax;
  return Node{impl_->push(std::move(e))};
}
Node Graph::softmax(Node a, int axis) {
  const Shape& s = impl_->at(a).shape;
  Impl::Entry e{Op::kSoftmax, s};
  e.in = {a.id};
  e.a = norm_axis(s, axis);
  return Node{impl_->push(std::move(e))};
}
Node Graph::softmax_ce(Node logits, Node target) {
  Shape out = impl_->at(logits).shape;
  if (out.empty()) throw std::invalid_argument("zf::cuda: softmax_ce of a scalar");
  out.back() = 1;
  Impl::Entry e{Op::kSoftmaxCE, out};
  e.in = {logits.id, target.id};
  return Node{impl_->push(std::move(e))};
}

std::vector<Node> Graph::gradients(Node loss, const std::vector<Node>& wrt) {
  if (prod(impl_->at(loss).shape) != 1) throw std::invalid_argument("zf::cuda: gradients of a non-scalar");
  Impl::Task t;
  t.loss = loss.id;
  std::vector<Node> out;
  for (Node n : wrt) {
    Impl::Entry e{Op::kGradient, impl_->at(n).shape};
    const int d = impl_->push(std::move(e));
    t.wrt.push_back(n.id);
    t.out.push_back(d);
    out.push_back(Node{d});
  }
  impl_->tasks.push_back(std::move(t));
  return out;
}

void Graph::run(const std::vector<Bind>& inputs, const std::vector<Bind>& outputs) {
  Impl& g = *impl_;
  std::vector<bool> fed(g.nodes.size(), false);
  for (const Bind& b : inputs) {
    const Impl::Entry& e = g.at(b.node);
    if (e.op != Op::kInput && e.op != Op::kInputInts) throw std::invalid_argument("zf::cuda: not an input");
    const bool ints = b.buffer.type() == Buffer::Type::kInt;
    if (ints != e.ints) throw std::invalid_argument("zf::cuda: buffer type");
    if (b.buffer.size() != prod(e.shape)) throw std::invalid_argument("zf::cuda: buffer size");
    g.ensure(b.node.id);
    if (ints) {
      std::copy(b.buffer.ints(), b.buffer.ints() + b.buffer.size(), g.nodes[static_cast<std::size_t>(b.node.id)].iv);
    } else {
      std::copy(b.buffer.data(), b.buffer.data() + b.buffer.size(), g.nodes[static_cast<std::size_t>(b.node.id)].f);
    }
    fed[static_cast<std::size_t>(b.node.id)] = true;
  }
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    Impl::Entry& e = g.nodes[i];
    if (e.op == Op::kInput || e.op == Op::kInputInts) {
      g.ensure(static_cast<int>(i));
      if (!fed[i]) {
        if (e.ints) std::fill(e.iv, e.iv + prod(e.shape), 0);
        else std::fill(e.f, e.f + prod(e.shape), 0.0f);
      }
    }
  }
  // Forward: every non-gradient node from its inputs (creation order is a
  // topological order).
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    const Impl::Entry& e = g.nodes[i];
    if (e.op == Op::kInput || e.op == Op::kInputInts || e.op == Op::kGradient || e.ints) continue;
    g.forward(static_cast<int>(i));
  }
  for (const Impl::Task& t : g.tasks) {
    // The gradient nodes are outputs of the sweep.
    g.backward(t);
  }
  check(cudaDeviceSynchronize(), "run");
  for (const Bind& b : outputs) {
    const Impl::Entry& e = g.at(b.node);
    const bool ints = b.buffer.type() == Buffer::Type::kInt;
    if (ints != e.ints) throw std::invalid_argument("zf::cuda: buffer type");
    if (b.buffer.size() != prod(e.shape)) throw std::invalid_argument("zf::cuda: buffer size");
    g.ensure(b.node.id);
    if (ints) {
      std::copy(g.nodes[static_cast<std::size_t>(b.node.id)].iv,
                g.nodes[static_cast<std::size_t>(b.node.id)].iv + b.buffer.size(), b.buffer.ints());
    } else {
      std::copy(g.nodes[static_cast<std::size_t>(b.node.id)].f,
                g.nodes[static_cast<std::size_t>(b.node.id)].f + b.buffer.size(), b.buffer.data());
    }
  }
}

}  // namespace cuda
}  // namespace zf
