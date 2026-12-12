// zf::cpu::Graph: the CPU backend of the backend-neutral graph API, against
// zf::apple::Graph's semantics. See cpu/graph.h.

#include "cpu/graph.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace zf {
namespace cpu {

namespace {

std::size_t prod(const Shape& s) {
  std::size_t n = 1;
  for (int d : s) n *= static_cast<std::size_t>(d);
  return n;
}

std::vector<std::size_t> strides_of(const Shape& s) {
  std::vector<std::size_t> st(s.size(), 1);
  for (std::size_t d = s.size(); d-- > 1;) st[d - 1] = st[d] * static_cast<std::size_t>(s[d]);
  return st;
}

Shape broadcast_shape(const Shape& a, const Shape& b) {
  const std::size_t rank = std::max(a.size(), b.size());
  Shape out(rank, 1);
  for (std::size_t d = 0; d < rank; ++d) {
    const int da = d + a.size() >= rank ? a[d + a.size() - rank] : 1;
    const int db = d + b.size() >= rank ? b[d + b.size() - rank] : 1;
    if (da != db && da != 1 && db != 1) throw std::invalid_argument("zf::cpu: shapes do not broadcast");
    out[d] = std::max(da, db);
  }
  return out;
}

// The input index at output coordinate `c` (broadcasting `from` over `out`).
std::size_t mapped_index(const Shape& from, const std::vector<std::size_t>& st, const std::vector<int>& c) {
  const std::size_t off = c.size() - from.size();
  std::size_t i = 0;
  for (std::size_t d = 0; d < from.size(); ++d) {
    if (from[d] != 1) i += static_cast<std::size_t>(c[off + d]) * st[d];
  }
  return i;
}

// f(c, linear) for every coordinate c of `s`, row-major.
template <typename F>
void for_coords(const Shape& s, F&& f) {
  std::vector<int> c(s.size(), 0);
  const std::size_t n = prod(s);
  for (std::size_t li = 0; li < n; ++li) {
    f(c, li);
    for (std::size_t d = s.size(); d-- > 0;) {
      if (++c[d] < s[d]) break;
      c[d] = 0;
    }
  }
}

int norm_axis(const Shape& s, int a) {
  const int rank = static_cast<int>(s.size());
  if (a < 0) a += rank;
  if (a < 0 || a >= rank) throw std::invalid_argument("zf::cpu: bad axis");
  return a;
}

std::vector<int> norm_axes(const Shape& s, const std::vector<int>& axes, Shape* out) {
  std::vector<int> a;
  for (int x : axes) a.push_back(norm_axis(s, x));
  *out = s;
  for (int x : a) out->at(static_cast<std::size_t>(x)) = 1;
  return a;
}

}  // namespace

// --- Buffer -------------------------------------------------------------------

struct Buffer::Impl {
  std::size_t n = 0;
  Type type = Type::kFloat;
  std::vector<float> f;
  std::vector<std::int32_t> i;
};

Buffer::Buffer(std::size_t n, Type type) : impl_(std::make_shared<Impl>()) {
  impl_->n = n;
  impl_->type = type;
  if (type == Type::kFloat) {
    impl_->f.assign(n, 0.0f);
  } else {
    impl_->i.assign(n, 0);
  }
}

std::size_t Buffer::size() const { return impl_ ? impl_->n : 0; }
Buffer::Type Buffer::type() const { return impl_ ? impl_->type : Type::kFloat; }
float* Buffer::data() { return impl_->f.data(); }
const float* Buffer::data() const { return impl_->f.data(); }
std::int32_t* Buffer::ints() { return impl_->i.data(); }
const std::int32_t* Buffer::ints() const { return impl_->i.data(); }
void Buffer::zero() {
  std::fill(impl_->f.begin(), impl_->f.end(), 0.0f);
  std::fill(impl_->i.begin(), impl_->i.end(), 0);
}

// --- Graph --------------------------------------------------------------------

struct Graph::Impl {
  enum class Op {
    kInput,
    kInputInts,
    kConstant,
    kZeros,
    kAdd,
    kSub,
    kMul,
    kDiv,
    kMaximum,
    kMinimum,
    kNeg,
    kExp,
    kLog,
    kAbs,
    kSqrt,
    kRsqrt,
    kSquare,
    kRelu,
    kSigmoid,
    kGreater,
    kStopGradient,
    kSum,
    kMax,
    kSumAll,
    kMatmul,
    kTranspose,
    kReshape,
    kSlice,
    kPad,
    kConcat,
    kOneHot,
    kGather,
    kSoftmax,
    kSoftmaxCE,
    kGradient,
  };

  struct Entry {
    Op op;
    Shape shape;
    bool ints = false;
    std::vector<int> in;
    double v = 0.0;
    std::vector<int> axes;
    int a = 0, b = 0;
  };
  struct Task {
    int loss = -1;
    std::vector<int> wrt, out;
  };

  std::vector<Entry> nodes;
  std::vector<std::vector<float>> f;
  std::vector<std::vector<std::int32_t>> iv;
  std::vector<Task> tasks;

  int push(Entry e) {
    const int id = static_cast<int>(nodes.size());
    nodes.push_back(std::move(e));
    f.emplace_back();
    iv.emplace_back();
    return id;
  }
  const Entry& at(Node n) const {
    if (n.id < 0 || n.id >= static_cast<int>(nodes.size())) throw std::invalid_argument("zf::cpu: bad node");
    return nodes[static_cast<std::size_t>(n.id)];
  }
  std::vector<float>& val(Node n) { return f[static_cast<std::size_t>(n.id)]; }
  std::vector<std::int32_t>& ival(Node n) { return iv[static_cast<std::size_t>(n.id)]; }

  // The op's forward, from the values of its inputs.
  void forward(int id);
  // The reverse sweep's one node: accumulates d(loss)/d(parent).
  void backward(int id, std::vector<std::vector<float>>* d);
};

void Graph::Impl::forward(int id) {
  Entry& e = nodes[static_cast<std::size_t>(id)];
  std::vector<float>& y = f[static_cast<std::size_t>(id)];
  const auto in_value = [&](std::size_t i) -> const std::vector<float>& { return f[static_cast<std::size_t>(e.in.at(i))]; };
  switch (e.op) {
    case Op::kInput:
    case Op::kInputInts:
    case Op::kGradient:
      return;  // bound, or filled by a backward sweep
    case Op::kConstant:
      y.assign(prod(e.shape), static_cast<float>(e.v));
      return;
    case Op::kZeros:
      y.assign(prod(e.shape), 0.0f);
      return;
    case Op::kAdd:
    case Op::kSub:
    case Op::kMul:
    case Op::kDiv:
    case Op::kMaximum:
    case Op::kMinimum:
    case Op::kGreater: {
      const Shape& as = nodes[static_cast<std::size_t>(e.in[0])].shape;
      const Shape& bs = nodes[static_cast<std::size_t>(e.in[1])].shape;
      const auto sa = strides_of(as), sb = strides_of(bs);
      const std::vector<float>& a = in_value(0);
      const std::vector<float>& b = in_value(1);
      y.resize(prod(e.shape));
      for_coords(e.shape, [&](const std::vector<int>& c, std::size_t li) {
        const float av = a[mapped_index(as, sa, c)], bv = b[mapped_index(bs, sb, c)];
        switch (e.op) {
          case Op::kAdd: y[li] = av + bv; break;
          case Op::kSub: y[li] = av - bv; break;
          case Op::kMul: y[li] = av * bv; break;
          case Op::kDiv: y[li] = av / bv; break;
          case Op::kMaximum: y[li] = std::max(av, bv); break;
          case Op::kMinimum: y[li] = std::min(av, bv); break;
          default: y[li] = av > bv ? 1.0f : 0.0f; break;
        }
      });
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
    case Op::kSigmoid:
    case Op::kStopGradient: {
      const std::vector<float>& a = in_value(0);
      y.resize(a.size());
      for (std::size_t i = 0; i < a.size(); ++i) {
        switch (e.op) {
          case Op::kNeg: y[i] = -a[i]; break;
          case Op::kExp: y[i] = std::exp(a[i]); break;
          case Op::kLog: y[i] = std::log(a[i]); break;
          case Op::kAbs: y[i] = std::fabs(a[i]); break;
          case Op::kSqrt: y[i] = std::sqrt(a[i]); break;
          case Op::kRsqrt: y[i] = 1.0f / std::sqrt(a[i]); break;
          case Op::kSquare: y[i] = a[i] * a[i]; break;
          case Op::kRelu: y[i] = a[i] > 0.0f ? a[i] : 0.0f; break;
          case Op::kSigmoid: y[i] = 1.0f / (1.0f + std::exp(-a[i])); break;
          default: y[i] = a[i]; break;
        }
      }
      return;
    }
    case Op::kSum:
    case Op::kMax: {
      const Shape& s = nodes[static_cast<std::size_t>(e.in[0])].shape;
      Shape out;
      const std::vector<int> reduced = norm_axes(s, e.axes, &out);
      std::vector<bool> is_reduced(s.size(), false);
      for (int a : reduced) is_reduced[static_cast<std::size_t>(a)] = true;
      const auto ost = strides_of(out);
      const std::vector<float>& a = in_value(0);
      y.assign(prod(e.shape), e.op == Op::kSum ? 0.0f : -std::numeric_limits<float>::infinity());
      for_coords(s, [&](const std::vector<int>& c, std::size_t li) {
        std::size_t oi = 0;
        for (std::size_t d = 0; d < s.size(); ++d) {
          if (!is_reduced[d]) oi += static_cast<std::size_t>(c[d]) * ost[d];
        }
        if (e.op == Op::kSum) {
          y[oi] += a[li];
        } else {
          y[oi] = std::max(y[oi], a[li]);
        }
      });
      return;
    }
    case Op::kSumAll: {
      const std::vector<float>& a = in_value(0);
      float s = 0.0f;
      for (float v : a) s += v;
      y.assign(1, s);
      return;
    }
    case Op::kMatmul: {
      const Shape& as = nodes[static_cast<std::size_t>(e.in[0])].shape;
      const Shape& bs = nodes[static_cast<std::size_t>(e.in[1])].shape;
      if (as.size() < 2 || bs.size() < 2) throw std::invalid_argument("zf::cpu: matmul of a vector");
      const int n = as[as.size() - 2], k = as.back(), k2 = bs[bs.size() - 2], m = bs.back();
      if (k != k2) throw std::invalid_argument("zf::cpu: matmul shapes");
      const Shape ab(as.begin(), as.end() - 2), bb(bs.begin(), bs.end() - 2);
      const Shape batch = broadcast_shape(ab, bb);
      const auto sta = strides_of(ab), stb = strides_of(bb);
      const std::vector<float>& a = in_value(0);
      const std::vector<float>& b = in_value(1);
      y.assign(prod(e.shape), 0.0f);
      std::size_t ob = 0;
      for_coords(batch, [&](const std::vector<int>& c, std::size_t) {
        const std::size_t abase = mapped_index(ab, sta, c) * static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
        const std::size_t bbase = mapped_index(bb, stb, c) * static_cast<std::size_t>(k) * static_cast<std::size_t>(m);
        for (int i = 0; i < n; ++i) {
          for (int p = 0; p < k; ++p) {
            const float av = a[abase + static_cast<std::size_t>(i) * static_cast<std::size_t>(k) +
                               static_cast<std::size_t>(p)];
            if (av == 0.0f) continue;
            for (int j = 0; j < m; ++j) {
              y[ob + static_cast<std::size_t>(i) * static_cast<std::size_t>(m) + static_cast<std::size_t>(j)] +=
                  av * b[bbase + static_cast<std::size_t>(p) * static_cast<std::size_t>(m) +
                         static_cast<std::size_t>(j)];
            }
          }
        }
        ob += static_cast<std::size_t>(n) * static_cast<std::size_t>(m);
      });
      return;
    }
    case Op::kTranspose: {
      const Shape& s = nodes[static_cast<std::size_t>(e.in[0])].shape;
      const auto st = strides_of(s);
      const std::vector<float>& a = in_value(0);
      y.resize(a.size());
      std::vector<int> ic(s.size(), 0);
      for_coords(e.shape, [&](const std::vector<int>& c, std::size_t li) {
        ic = c;
        std::swap(ic[static_cast<std::size_t>(e.a)], ic[static_cast<std::size_t>(e.b)]);
        std::size_t ii = 0;
        for (std::size_t d = 0; d < s.size(); ++d) ii += static_cast<std::size_t>(ic[d]) * st[d];
        y[li] = a[ii];
      });
      return;
    }
    case Op::kReshape:
      y = in_value(0);
      return;
    case Op::kSlice: {
      const Shape& s = nodes[static_cast<std::size_t>(e.in[0])].shape;
      const auto st = strides_of(s);
      const std::vector<float>& a = in_value(0);
      y.resize(prod(e.shape));
      std::vector<int> ic(s.size(), 0);
      for_coords(e.shape, [&](const std::vector<int>& c, std::size_t li) {
        ic = c;
        ic[static_cast<std::size_t>(e.a)] += e.b;
        std::size_t ii = 0;
        for (std::size_t d = 0; d < s.size(); ++d) ii += static_cast<std::size_t>(ic[d]) * st[d];
        y[li] = a[ii];
      });
      return;
    }
    case Op::kPad: {
      const Shape& s = nodes[static_cast<std::size_t>(e.in[0])].shape;
      const auto st = strides_of(s);
      const std::vector<float>& a = in_value(0);
      y.assign(prod(e.shape), 0.0f);
      std::vector<int> ic(s.size(), 0);
      for_coords(s, [&](const std::vector<int>& c, std::size_t li) {
        ic = c;
        ic[static_cast<std::size_t>(e.a)] += e.b;
        std::size_t oi = 0;
        const auto ost = strides_of(e.shape);
        for (std::size_t d = 0; d < e.shape.size(); ++d) oi += static_cast<std::size_t>(ic[d]) * ost[d];
        y[oi] = a[li];
      });
      return;
    }
    case Op::kConcat: {
      y.assign(prod(e.shape), 0.0f);
      const auto ost = strides_of(e.shape);
      int off = 0;
      for (int part : e.in) {
        const Shape& s = nodes[static_cast<std::size_t>(part)].shape;
        const auto st = strides_of(s);
        const std::vector<float>& a = f[static_cast<std::size_t>(part)];
        for_coords(s, [&](const std::vector<int>& c, std::size_t li) {
          std::size_t oi = 0;
          for (std::size_t d = 0; d < s.size(); ++d) {
            const int cd = static_cast<int>(d) == e.a ? c[d] + off : c[d];
            oi += static_cast<std::size_t>(cd) * ost[d];
          }
          y[oi] = a[li];
        });
        off += s[static_cast<std::size_t>(e.a)];
      }
      return;
    }
    case Op::kOneHot: {
      const Shape& s = nodes[static_cast<std::size_t>(e.in[0])].shape;
      const auto& ids = iv[static_cast<std::size_t>(e.in[0])];
      const int depth = e.b;
      y.assign(prod(e.shape), 0.0f);
      for (std::size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (id >= 0 && id < depth) y[i * static_cast<std::size_t>(depth) + static_cast<std::size_t>(id)] = 1.0f;
      }
      (void)s;
      return;
    }
    case Op::kGather: {
      const Shape& as = nodes[static_cast<std::size_t>(e.in[0])].shape;
      const Shape& is = nodes[static_cast<std::size_t>(e.in[1])].shape;
      const std::vector<float>& a = in_value(0);
      const auto& ids = iv[static_cast<std::size_t>(e.in[1])];
      const int axis = e.a;
      const Shape prefix(as.begin(), as.begin() + axis);
      const Shape suffix(as.begin() + axis + 1, as.end());
      const auto pst = strides_of(prefix), ist = strides_of(is), sst = strides_of(suffix);
      const std::size_t suf = prod(suffix);
      const std::size_t dim = static_cast<std::size_t>(as[static_cast<std::size_t>(axis)]);
      y.resize(prod(e.shape));
      for_coords(e.shape, [&](const std::vector<int>& c, std::size_t li) {
        std::size_t pl = 0, il = 0, sl = 0;
        for (std::size_t d = 0; d < prefix.size(); ++d) pl += static_cast<std::size_t>(c[d]) * pst[d];
        for (std::size_t d = 0; d < is.size(); ++d) il += static_cast<std::size_t>(c[prefix.size() + d]) * ist[d];
        for (std::size_t d = 0; d < suffix.size(); ++d) sl += static_cast<std::size_t>(c[prefix.size() + is.size() + d]) * sst[d];
        const int id = ids[il];
        if (id < 0 || id >= static_cast<int>(dim)) throw std::out_of_range("zf::cpu: gather index");
        y[li] = a[(pl * dim + static_cast<std::size_t>(id)) * suf + sl];
      });
      return;
    }
    case Op::kSoftmax: {
      const Shape& s = nodes[static_cast<std::size_t>(e.in[0])].shape;
      const int axis = e.a;
      const std::vector<float>& a = in_value(0);
      const std::size_t dim = static_cast<std::size_t>(s[static_cast<std::size_t>(axis)]);
      const std::size_t inner = prod(Shape(s.begin() + axis + 1, s.end()));
      const std::size_t outer = prod(Shape(s.begin(), s.begin() + axis));
      y.resize(a.size());
      for (std::size_t o = 0; o < outer; ++o) {
        for (std::size_t q = 0; q < inner; ++q) {
          const std::size_t base = o * dim * inner + q;
          float top = -std::numeric_limits<float>::infinity();
          for (std::size_t j = 0; j < dim; ++j) top = std::max(top, a[base + j * inner]);
          float z = 0.0f;
          for (std::size_t j = 0; j < dim; ++j) z += std::exp(a[base + j * inner] - top);
          for (std::size_t j = 0; j < dim; ++j) y[base + j * inner] = std::exp(a[base + j * inner] - top) / z;
        }
      }
      return;
    }
    case Op::kSoftmaxCE: {
      const Shape& ls = nodes[static_cast<std::size_t>(e.in[0])].shape;
      const std::vector<float>& l = in_value(0);
      const std::vector<float>& t = in_value(1);
      const std::size_t dim = static_cast<std::size_t>(ls.back());
      const std::size_t rows = l.size() / dim;
      y.resize(rows);
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t base = r * dim;
        float top = -std::numeric_limits<float>::infinity();
        for (std::size_t j = 0; j < dim; ++j) top = std::max(top, l[base + j]);
        float z = 0.0f;
        for (std::size_t j = 0; j < dim; ++j) z += std::exp(l[base + j] - top);
        const float lse = top + std::log(z);
        float ce = 0.0f;
        for (std::size_t j = 0; j < dim; ++j) ce += t[base + j] * (lse - l[base + j]);
        y[r] = ce;
      }
      return;
    }
  }
  throw std::logic_error("zf::cpu: unknown op");
}

void Graph::Impl::backward(int id, std::vector<std::vector<float>>* d) {
  const Entry& e = nodes[static_cast<std::size_t>(id)];
  std::vector<float>& g = (*d)[static_cast<std::size_t>(id)];
  if (g.empty()) return;
  const auto add_to = [&](int parent, const std::vector<float>& from) {
    Entry& p = nodes[static_cast<std::size_t>(parent)];
    if (p.ints) return;
    std::vector<float>& dst = (*d)[static_cast<std::size_t>(parent)];
    if (dst.empty()) dst.assign(prod(p.shape), 0.0f);
    if (dst.size() != from.size()) throw std::logic_error("zf::cpu: gradient shape");
    for (std::size_t i = 0; i < dst.size(); ++i) dst[i] += from[i];
  };
  const auto in_of = [&](std::size_t i) -> const std::vector<float>& {
    return f[static_cast<std::size_t>(e.in.at(i))];
  };
  const auto shape_in = [&](std::size_t i) -> const Shape& {
    return nodes[static_cast<std::size_t>(e.in.at(i))].shape;
  };
  switch (e.op) {
    case Op::kInput:
    case Op::kInputInts:
    case Op::kConstant:
    case Op::kZeros:
    case Op::kGradient:
      return;
    case Op::kStopGradient:
      return;
    case Op::kAdd:
    case Op::kSub: {
      const Shape& as = shape_in(0);
      const Shape& bs = shape_in(1);
      const auto sa = strides_of(as), sb = strides_of(bs);
      std::vector<float> da(prod(as), 0.0f), db(prod(bs), 0.0f);
      for_coords(e.shape, [&](const std::vector<int>& c, std::size_t li) {
        const float v = e.op == Op::kAdd ? g[li] : g[li];
        da[mapped_index(as, sa, c)] += v;
        db[mapped_index(bs, sb, c)] += e.op == Op::kAdd ? v : -v;
      });
      add_to(e.in[0], da);
      add_to(e.in[1], db);
      return;
    }
    case Op::kMul:
    case Op::kDiv:
    case Op::kMaximum:
    case Op::kMinimum:
    case Op::kGreater: {
      const Shape& as = shape_in(0);
      const Shape& bs = shape_in(1);
      const auto sa = strides_of(as), sb = strides_of(bs);
      const std::vector<float>& a = in_of(0);
      const std::vector<float>& b = in_of(1);
      std::vector<float> da(prod(as), 0.0f), db(prod(bs), 0.0f);
      for_coords(e.shape, [&](const std::vector<int>& c, std::size_t li) {
        const std::size_t ia = mapped_index(as, sa, c), ib = mapped_index(bs, sb, c);
        const float av = a[ia], bv = b[ib];
        switch (e.op) {
          case Op::kMul:
            da[ia] += g[li] * bv;
            db[ib] += g[li] * av;
            break;
          case Op::kDiv:
            da[ia] += g[li] / bv;
            db[ib] -= g[li] * av / (bv * bv);
            break;
          case Op::kMaximum:
            if (av >= bv) da[ia] += g[li]; else db[ib] += g[li];
            break;
          case Op::kMinimum:
            if (av <= bv) da[ia] += g[li]; else db[ib] += g[li];
            break;
          default:
            break;  // greater: no gradient
        }
      });
      add_to(e.in[0], da);
      add_to(e.in[1], db);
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
      const std::vector<float>& a = in_of(0);
      const std::vector<float>& y = f[static_cast<std::size_t>(id)];
      std::vector<float> da(a.size());
      for (std::size_t i = 0; i < a.size(); ++i) {
        switch (e.op) {
          case Op::kNeg: da[i] = -g[i]; break;
          case Op::kExp: da[i] = g[i] * y[i]; break;
          case Op::kLog: da[i] = g[i] / a[i]; break;
          case Op::kAbs: da[i] = g[i] * (a[i] > 0.0f ? 1.0f : (a[i] < 0.0f ? -1.0f : 0.0f)); break;
          case Op::kSqrt: da[i] = g[i] / (2.0f * y[i]); break;
          case Op::kRsqrt: da[i] = -0.5f * g[i] * y[i] * y[i] * y[i]; break;
          case Op::kSquare: da[i] = 2.0f * g[i] * a[i]; break;
          case Op::kRelu: da[i] = a[i] > 0.0f ? g[i] : 0.0f; break;
          default: da[i] = g[i] * y[i] * (1.0f - y[i]); break;
        }
      }
      add_to(e.in[0], da);
      return;
    }
    case Op::kSum:
    case Op::kSumAll: {
      const Shape& s = shape_in(0);
      std::vector<float> da(prod(s), 0.0f);
      if (e.op == Op::kSumAll) {
        for (float& v : da) v = g[0];
      } else {
        Shape out;
        const std::vector<int> reduced = norm_axes(s, e.axes, &out);
        std::vector<bool> is_reduced(s.size(), false);
        for (int a : reduced) is_reduced[static_cast<std::size_t>(a)] = true;
        const auto ost = strides_of(out);
        for_coords(s, [&](const std::vector<int>& c, std::size_t li) {
          std::size_t oi = 0;
          for (std::size_t dd = 0; dd < s.size(); ++dd) {
            if (!is_reduced[dd]) oi += static_cast<std::size_t>(c[dd]) * ost[dd];
          }
          da[li] += g[oi];
        });
      }
      add_to(e.in[0], da);
      return;
    }
    case Op::kMax: {
      for (float v : g) {
        if (v != 0.0f) throw std::logic_error("zf::cpu: max has no gradient");
      }
      return;
    }
    case Op::kMatmul: {
      const Shape& as = shape_in(0);
      const Shape& bs = shape_in(1);
      const int n = as[as.size() - 2], k = as.back(), m = bs.back();
      const Shape ab(as.begin(), as.end() - 2), bb(bs.begin(), bs.end() - 2);
      const Shape batch = broadcast_shape(ab, bb);
      const auto sta = strides_of(ab), stb = strides_of(bb);
      const std::vector<float>& a = in_of(0);
      const std::vector<float>& b = in_of(1);
      std::vector<float> da(prod(as), 0.0f), db(prod(bs), 0.0f);
      std::size_t ob = 0;
      for_coords(batch, [&](const std::vector<int>& c, std::size_t) {
        const std::size_t abase = mapped_index(ab, sta, c) * static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
        const std::size_t bbase = mapped_index(bb, stb, c) * static_cast<std::size_t>(k) * static_cast<std::size_t>(m);
        for (int i = 0; i < n; ++i) {
          for (int p = 0; p < k; ++p) {
            float ga = 0.0f;
            for (int j = 0; j < m; ++j) {
              ga += g[ob + static_cast<std::size_t>(i) * static_cast<std::size_t>(m) + static_cast<std::size_t>(j)] *
                    b[bbase + static_cast<std::size_t>(p) * static_cast<std::size_t>(m) + static_cast<std::size_t>(j)];
            }
            da[abase + static_cast<std::size_t>(i) * static_cast<std::size_t>(k) + static_cast<std::size_t>(p)] += ga;
          }
        }
        for (int p = 0; p < k; ++p) {
          for (int j = 0; j < m; ++j) {
            float gb = 0.0f;
            for (int i = 0; i < n; ++i) {
              gb += a[abase + static_cast<std::size_t>(i) * static_cast<std::size_t>(k) + static_cast<std::size_t>(p)] *
                    g[ob + static_cast<std::size_t>(i) * static_cast<std::size_t>(m) + static_cast<std::size_t>(j)];
            }
            db[bbase + static_cast<std::size_t>(p) * static_cast<std::size_t>(m) + static_cast<std::size_t>(j)] += gb;
          }
        }
        ob += static_cast<std::size_t>(n) * static_cast<std::size_t>(m);
      });
      add_to(e.in[0], da);
      add_to(e.in[1], db);
      return;
    }
    case Op::kTranspose: {
      const Shape& s = shape_in(0);
      const auto st = strides_of(s);
      std::vector<float> da(prod(s), 0.0f);
      std::vector<int> ic(s.size(), 0);
      for_coords(e.shape, [&](const std::vector<int>& c, std::size_t li) {
        ic = c;
        std::swap(ic[static_cast<std::size_t>(e.a)], ic[static_cast<std::size_t>(e.b)]);
        std::size_t ii = 0;
        for (std::size_t dd = 0; dd < s.size(); ++dd) ii += static_cast<std::size_t>(ic[dd]) * st[dd];
        da[ii] += g[li];
      });
      add_to(e.in[0], da);
      return;
    }
    case Op::kReshape: {
      // The same values in row-major order: the gradient reshaped back.
      add_to(e.in[0], g);
      return;
    }
    case Op::kSlice: {
      const Shape& s = shape_in(0);
      const auto st = strides_of(s);
      std::vector<float> da(prod(s), 0.0f);
      std::vector<int> ic(s.size(), 0);
      for_coords(e.shape, [&](const std::vector<int>& c, std::size_t li) {
        ic = c;
        ic[static_cast<std::size_t>(e.a)] += e.b;
        std::size_t ii = 0;
        for (std::size_t dd = 0; dd < s.size(); ++dd) ii += static_cast<std::size_t>(ic[dd]) * st[dd];
        da[ii] += g[li];
      });
      add_to(e.in[0], da);
      return;
    }
    case Op::kPad: {
      const Shape& s = shape_in(0);
      const auto st = strides_of(s);
      const auto ost = strides_of(e.shape);
      std::vector<float> da(prod(s), 0.0f);
      std::vector<int> oc(e.shape.size(), 0);
      for_coords(s, [&](const std::vector<int>& c, std::size_t li) {
        oc = c;
        oc[static_cast<std::size_t>(e.a)] += e.b;
        std::size_t oi = 0;
        for (std::size_t dd = 0; dd < e.shape.size(); ++dd) oi += static_cast<std::size_t>(oc[dd]) * ost[dd];
        da[li] += g[oi];
      });
      (void)st;
      add_to(e.in[0], da);
      return;
    }
    case Op::kConcat: {
      for (std::size_t k = 0; k < e.in.size(); ++k) {
        const int part = e.in[k];
        const Shape& s = nodes[static_cast<std::size_t>(part)].shape;
        std::vector<float> da(prod(s), 0.0f);
        std::size_t off = 0;
        for (std::size_t q = 0; q < k; ++q) {
          off += static_cast<std::size_t>(nodes[static_cast<std::size_t>(e.in[q])].shape[static_cast<std::size_t>(e.a)]);
        }
        const auto ost = strides_of(e.shape);
        for_coords(s, [&](const std::vector<int>& c, std::size_t li) {
          std::size_t oi = 0;
          for (std::size_t dd = 0; dd < s.size(); ++dd) {
            const std::size_t cd = static_cast<std::size_t>(static_cast<int>(dd) == e.a ? c[dd] + static_cast<int>(off) : c[dd]);
            oi += cd * ost[dd];
          }
          da[li] += g[oi];
        });
        add_to(part, da);
      }
      return;
    }
    case Op::kOneHot:
      return;  // integer ids
    case Op::kGather: {
      const Shape& as = shape_in(0);
      const Shape& is = shape_in(1);
      const auto& ids = iv[static_cast<std::size_t>(e.in[1])];
      const int axis = e.a;
      const Shape prefix(as.begin(), as.begin() + axis);
      const Shape suffix(as.begin() + axis + 1, as.end());
      const auto pst = strides_of(prefix), ist = strides_of(is), sst = strides_of(suffix);
      const std::size_t suf = prod(suffix);
      const std::size_t dim = static_cast<std::size_t>(as[static_cast<std::size_t>(axis)]);
      std::vector<float> da(prod(as), 0.0f);
      for_coords(e.shape, [&](const std::vector<int>& c, std::size_t li) {
        std::size_t pl = 0, il = 0, sl = 0;
        for (std::size_t d = 0; d < prefix.size(); ++d) pl += static_cast<std::size_t>(c[d]) * pst[d];
        for (std::size_t d = 0; d < is.size(); ++d) il += static_cast<std::size_t>(c[prefix.size() + d]) * ist[d];
        for (std::size_t d = 0; d < suffix.size(); ++d) sl += static_cast<std::size_t>(c[prefix.size() + is.size() + d]) * sst[d];
        const int id = ids[il];
        if (id < 0 || id >= static_cast<int>(dim)) throw std::out_of_range("zf::cpu: gather index");
        da[(pl * dim + static_cast<std::size_t>(id)) * suf + sl] += g[li];
      });
      add_to(e.in[0], da);
      return;
    }
    case Op::kSoftmax: {
      const Shape& s = shape_in(0);
      const std::size_t dim = static_cast<std::size_t>(s[static_cast<std::size_t>(e.a)]);
      const std::size_t inner = prod(Shape(s.begin() + e.a + 1, s.end()));
      const std::size_t outer = prod(Shape(s.begin(), s.begin() + e.a));
      const std::vector<float>& y = f[static_cast<std::size_t>(id)];
      std::vector<float> da(y.size());
      for (std::size_t o = 0; o < outer; ++o) {
        for (std::size_t q = 0; q < inner; ++q) {
          const std::size_t base = o * dim * inner + q;
          float dot = 0.0f;
          for (std::size_t j = 0; j < dim; ++j) dot += g[base + j * inner] * y[base + j * inner];
          for (std::size_t j = 0; j < dim; ++j) {
            da[base + j * inner] = y[base + j * inner] * (g[base + j * inner] - dot);
          }
        }
      }
      add_to(e.in[0], da);
      return;
    }
    case Op::kSoftmaxCE: {
      const Shape& ls = shape_in(0);
      const std::vector<float>& l = in_of(0);
      const std::vector<float>& t = in_of(1);
      const std::size_t dim = static_cast<std::size_t>(ls.back());
      const std::size_t rows = l.size() / dim;
      std::vector<float> dl(l.size(), 0.0f), dt(t.size(), 0.0f);
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t base = r * dim;
        float top = -std::numeric_limits<float>::infinity();
        for (std::size_t j = 0; j < dim; ++j) top = std::max(top, l[base + j]);
        float z = 0.0f, sum_t = 0.0f;
        for (std::size_t j = 0; j < dim; ++j) {
          z += std::exp(l[base + j] - top);
          sum_t += t[base + j];
        }
        for (std::size_t j = 0; j < dim; ++j) {
          const float p = std::exp(l[base + j] - top) / z;
          dl[base + j] = g[r] * (p * sum_t - t[base + j]);
        }
      }
      add_to(e.in[0], dl);
      add_to(e.in[1], dt);  // labels: no gradient
      return;
    }
  }
}

bool available() { return true; }
std::size_t allocated_bytes() { return 0; }

Graph::Graph() : impl_(std::make_unique<Impl>()) {}
Graph::~Graph() = default;
Graph::Graph(Graph&&) noexcept = default;
Graph& Graph::operator=(Graph&&) noexcept = default;

Node Graph::input(const Shape& shape) {
  Impl::Entry e{Impl::Op::kInput, shape};
  return Node{impl_->push(std::move(e))};
}
Node Graph::input_ints(const Shape& shape) {
  Impl::Entry e{Impl::Op::kInputInts, shape};
  e.ints = true;
  return Node{impl_->push(std::move(e))};
}

Shape Graph::shape(Node n) const { return impl_->at(n).shape; }
std::size_t Graph::elements(Node n) const { return prod(impl_->at(n).shape); }

namespace {
Graph::Impl::Entry unary(Graph::Impl::Op op, Node a, const Shape& s) {
  Graph::Impl::Entry e{op, s};
  e.in = {a.id};
  return e;
}
}  // namespace

Node Graph::constant(double v) {
  Impl::Entry e{Impl::Op::kConstant, {1}};
  e.v = v;
  return Node{impl_->push(std::move(e))};
}
Node Graph::zeros(const Shape& shape) {
  Impl::Entry e{Impl::Op::kZeros, shape};
  return Node{impl_->push(std::move(e))};
}

#define ZF_CPU_BINARY(name, op)                                            \
  Node Graph::name(Node a, Node b) {                                       \
    Impl::Entry e{Impl::Op::op, broadcast_shape(impl_->at(a).shape, impl_->at(b).shape)}; \
    e.in = {a.id, b.id};                                                   \
    return Node{impl_->push(std::move(e))};                                \
  }
ZF_CPU_BINARY(add, kAdd)
ZF_CPU_BINARY(sub, kSub)
ZF_CPU_BINARY(mul, kMul)
ZF_CPU_BINARY(div, kDiv)
ZF_CPU_BINARY(maximum, kMaximum)
ZF_CPU_BINARY(minimum, kMinimum)
#undef ZF_CPU_BINARY

#define ZF_CPU_UNARY(name, op)                                       \
  Node Graph::name(Node a) {                                         \
    return Node{impl_->push(unary(Impl::Op::op, a, impl_->at(a).shape))}; \
  }
ZF_CPU_UNARY(neg, kNeg)
ZF_CPU_UNARY(exp, kExp)
ZF_CPU_UNARY(log, kLog)
ZF_CPU_UNARY(abs, kAbs)
ZF_CPU_UNARY(sqrt, kSqrt)
ZF_CPU_UNARY(rsqrt, kRsqrt)
ZF_CPU_UNARY(square, kSquare)
ZF_CPU_UNARY(relu, kRelu)
ZF_CPU_UNARY(sigmoid, kSigmoid)
ZF_CPU_UNARY(stop_gradient, kStopGradient)
#undef ZF_CPU_UNARY

Node Graph::greater(Node a, Node b) {
  Impl::Entry e{Impl::Op::kGreater, broadcast_shape(impl_->at(a).shape, impl_->at(b).shape)};
  e.in = {a.id, b.id};
  return Node{impl_->push(std::move(e))};
}

Node Graph::sum(Node a, const std::vector<int>& axes) {
  Shape out;
  norm_axes(impl_->at(a).shape, axes, &out);
  Impl::Entry e{Impl::Op::kSum, out};
  e.in = {a.id};
  e.axes = axes;
  return Node{impl_->push(std::move(e))};
}
Node Graph::max(Node a, const std::vector<int>& axes) {
  Shape out;
  norm_axes(impl_->at(a).shape, axes, &out);
  Impl::Entry e{Impl::Op::kMax, out};
  e.in = {a.id};
  e.axes = axes;
  return Node{impl_->push(std::move(e))};
}
Node Graph::sum_all(Node a) {
  Impl::Entry e{Impl::Op::kSumAll, {1}};
  e.in = {a.id};
  return Node{impl_->push(std::move(e))};
}

Node Graph::matmul(Node a, Node b) {
  const Shape& as = impl_->at(a).shape;
  const Shape& bs = impl_->at(b).shape;
  if (as.size() < 2 || bs.size() < 2) throw std::invalid_argument("zf::cpu: matmul of a vector");
  const Shape ab(as.begin(), as.end() - 2), bb(bs.begin(), bs.end() - 2);
  Shape out = broadcast_shape(ab, bb);
  out.push_back(as[as.size() - 2]);
  out.push_back(bs.back());
  Impl::Entry e{Impl::Op::kMatmul, out};
  e.in = {a.id, b.id};
  return Node{impl_->push(std::move(e))};
}
Node Graph::transpose(Node a, int axis0, int axis1) {
  Shape out = impl_->at(a).shape;
  const int a0 = norm_axis(out, axis0), a1 = norm_axis(out, axis1);
  std::swap(out[static_cast<std::size_t>(a0)], out[static_cast<std::size_t>(a1)]);
  Impl::Entry e{Impl::Op::kTranspose, out};
  e.in = {a.id};
  e.a = a0;
  e.b = a1;
  return Node{impl_->push(std::move(e))};
}
Node Graph::reshape(Node a, const Shape& shape) {
  if (prod(impl_->at(a).shape) != prod(shape)) throw std::invalid_argument("zf::cpu: reshape size");
  Impl::Entry e{Impl::Op::kReshape, shape};
  e.in = {a.id};
  return Node{impl_->push(std::move(e))};
}
Node Graph::slice(Node a, int axis, int start, int length) {
  Shape out = impl_->at(a).shape;
  const int ax = norm_axis(out, axis);
  if (start < 0 || start + length > out[static_cast<std::size_t>(ax)]) throw std::invalid_argument("zf::cpu: slice");
  out[static_cast<std::size_t>(ax)] = length;
  Impl::Entry e{Impl::Op::kSlice, out};
  e.in = {a.id};
  e.a = ax;
  e.b = start;
  return Node{impl_->push(std::move(e))};
}
Node Graph::pad(Node a, int axis, int before, int after) {
  Shape out = impl_->at(a).shape;
  const int ax = norm_axis(out, axis);
  out[static_cast<std::size_t>(ax)] += before + after;
  Impl::Entry e{Impl::Op::kPad, out};
  e.in = {a.id};
  e.a = ax;
  e.b = before;
  return Node{impl_->push(std::move(e))};
}
Node Graph::concat(const std::vector<Node>& parts, int axis) {
  if (parts.empty()) throw std::invalid_argument("zf::cpu: concat of nothing");
  Shape out = impl_->at(parts[0]).shape;
  const int ax = norm_axis(out, axis);
  int total = 0;
  for (Node p : parts) {
    const Shape& s = impl_->at(p).shape;
    if (s.size() != out.size()) throw std::invalid_argument("zf::cpu: concat shapes");
    for (std::size_t d = 0; d < s.size(); ++d) {
      if (static_cast<int>(d) != ax && s[d] != out[d]) throw std::invalid_argument("zf::cpu: concat shapes");
    }
    total += s[static_cast<std::size_t>(ax)];
  }
  out[static_cast<std::size_t>(ax)] = total;
  Impl::Entry e{Impl::Op::kConcat, out};
  e.a = ax;
  for (Node p : parts) e.in.push_back(p.id);
  return Node{impl_->push(std::move(e))};
}
Node Graph::one_hot(Node ids, int depth) {
  Shape out = impl_->at(ids).shape;
  out.push_back(depth);
  Impl::Entry e{Impl::Op::kOneHot, out};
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
  Impl::Entry e{Impl::Op::kGather, out};
  e.in = {a.id, ids.id};
  e.a = ax;
  return Node{impl_->push(std::move(e))};
}
Node Graph::softmax(Node a, int axis) {
  const Shape& s = impl_->at(a).shape;
  Impl::Entry e{Impl::Op::kSoftmax, s};
  e.in = {a.id};
  e.a = norm_axis(s, axis);
  return Node{impl_->push(std::move(e))};
}
Node Graph::softmax_ce(Node logits, Node target) {
  Shape out = impl_->at(logits).shape;
  if (out.empty()) throw std::invalid_argument("zf::cpu: softmax_ce of a scalar");
  out.back() = 1;
  Impl::Entry e{Impl::Op::kSoftmaxCE, out};
  e.in = {logits.id, target.id};
  return Node{impl_->push(std::move(e))};
}

std::vector<Node> Graph::gradients(Node loss, const std::vector<Node>& wrt) {
  if (prod(impl_->at(loss).shape) != 1) throw std::invalid_argument("zf::cpu: gradients of a non-scalar");
  Impl::Task t;
  t.loss = loss.id;
  std::vector<Node> out;
  for (Node n : wrt) {
    Impl::Entry e{Impl::Op::kGradient, impl_->at(n).shape};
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
  // Every input must be fed; the values are copied into the graph.
  std::vector<bool> fed(g.nodes.size(), false);
  for (const Bind& b : inputs) {
    const Impl::Entry& e = g.at(b.node);
    if (e.op != Impl::Op::kInput && e.op != Impl::Op::kInputInts) throw std::invalid_argument("zf::cpu: not an input");
    const bool ints = b.buffer.type() == Buffer::Type::kInt;
    if (ints != e.ints) throw std::invalid_argument("zf::cpu: buffer type");
    if (b.buffer.size() != prod(e.shape)) throw std::invalid_argument("zf::cpu: buffer size");
    if (ints) {
      g.ival(b.node) = std::vector<std::int32_t>(b.buffer.ints(), b.buffer.ints() + b.buffer.size());
    } else {
      g.val(b.node) = std::vector<float>(b.buffer.data(), b.buffer.data() + b.buffer.size());
    }
    fed[static_cast<std::size_t>(b.node.id)] = true;
  }
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    if ((g.nodes[i].op == Impl::Op::kInput || g.nodes[i].op == Impl::Op::kInputInts) && !fed[i]) {
      // An input outside the part of the graph this run uses: zeros. (The
      // Apple backend's MPSGraph refuses a missing feed; the CPU graph is
      // also used to build several independent subgraphs on one Graph.)
      if (g.nodes[i].ints) {
        g.iv[i].assign(prod(g.nodes[i].shape), 0);
      } else {
        g.f[i].assign(prod(g.nodes[i].shape), 0.0f);
      }
    }
  }
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    const Impl::Entry& e = g.nodes[i];
    if (e.ints) {
      if (e.op != Impl::Op::kInputInts && e.op != Impl::Op::kOneHot) g.iv[i].resize(prod(e.shape));
      continue;
    }
    if (e.op == Impl::Op::kGradient) g.f[i].assign(prod(e.shape), 0.0f);
    g.forward(static_cast<int>(i));
  }
  // The tasks: one reverse sweep each. A gradient node is written here, and
  // is not part of the forward graph.
  for (const Impl::Task& t : g.tasks) {
    std::vector<std::vector<float>> d(g.nodes.size());
    d[static_cast<std::size_t>(t.loss)].assign(prod(g.nodes[static_cast<std::size_t>(t.loss)].shape), 1.0f);
    for (int i = t.loss; i >= 0; --i) g.backward(i, &d);
    for (std::size_t k = 0; k < t.wrt.size(); ++k) {
      std::vector<float>& dst = g.f[static_cast<std::size_t>(t.out[k])];
      const std::vector<float>& src = d[static_cast<std::size_t>(t.wrt[k])];
      if (src.empty()) {
        dst.assign(prod(g.nodes[static_cast<std::size_t>(t.out[k])].shape), 0.0f);
      } else {
        dst = src;
      }
    }
  }
  for (const Bind& b : outputs) {
    const Impl::Entry& e = g.at(b.node);
    const bool ints = b.buffer.type() == Buffer::Type::kInt;
    if (ints != e.ints) throw std::invalid_argument("zf::cpu: buffer type");
    if (b.buffer.size() != prod(e.shape)) throw std::invalid_argument("zf::cpu: buffer size");
    if (ints) {
      std::copy(g.iv[static_cast<std::size_t>(b.node.id)].begin(), g.iv[static_cast<std::size_t>(b.node.id)].end(),
                const_cast<std::int32_t*>(b.buffer.ints()));
    } else {
      std::copy(g.f[static_cast<std::size_t>(b.node.id)].begin(), g.f[static_cast<std::size_t>(b.node.id)].end(),
                const_cast<float*>(b.buffer.data()));
    }
  }
}

}  // namespace cpu
}  // namespace zf
