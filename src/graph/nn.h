#pragma once

// Layers, attention, losses and the SGD step, built from a graph's ops. One
// implementation for every backend (zf::apple, zf::cpu, zf::cuda): the
// helpers take any Graph with the backend-neutral op API (input, constant,
// add, matmul, sum, softmax, ...; graph.h in each backend), so a model runs
// the same code on every device. Each computes what its hand-written
// counterpart in ztensor computes: weights are in the CPU layout (a Linear's
// weight is [out, in]), the masked layer norm is zf::LayerNorm's masked
// path, the losses are zf::softmax_ce and zf::bce, and clipped_sgd is the
// clipped step of a batch.

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace zf {
namespace graph {

// x [rows, in] -> x W^T + b, with W [out, in] and b [out] as zf::Linear holds
// them.
template <typename Graph>
typename Graph::Node linear(Graph& g, typename Graph::Node x, typename Graph::Node w, typename Graph::Node b) {
  return g.add(g.matmul(x, g.transpose(w, 0, 1)), b);
}

// zf::LayerNorm's masked path over the last axis: statistics over the slots
// whose mask is 1, and the masked-out slots zero on the output.
//   out = m (gamma (x - mu) / sqrt(var + eps) + beta)
// A row with no slots at all comes out zero.
template <typename Graph>
typename Graph::Node masked_layer_norm(Graph& g, typename Graph::Node x, typename Graph::Node mask,
                                       typename Graph::Node gamma, typename Graph::Node beta, double eps = 1e-5) {
  const auto n = g.maximum(g.sum(mask, {-1}), g.constant(1.0));
  const auto mean = g.div(g.sum(g.mul(x, mask), {-1}), n);
  const auto xc = g.sub(x, mean);
  const auto var = g.div(g.sum(g.mul(mask, g.square(xc)), {-1}), n);
  const auto xhat = g.mul(xc, g.rsqrt(g.add(var, g.constant(eps))));
  return g.mul(mask, g.add(g.mul(xhat, gamma), beta));
}

// The same where every slot is there.
template <typename Graph>
typename Graph::Node layer_norm(Graph& g, typename Graph::Node x, typename Graph::Node gamma, typename Graph::Node beta,
                                double eps = 1e-5) {
  const auto n = g.constant(static_cast<double>(g.shape(x).back()));
  const auto xc = g.sub(x, g.div(g.sum(x, {-1}), n));
  const auto var = g.div(g.sum(g.square(xc), {-1}), n);
  return g.add(g.mul(g.mul(xc, g.rsqrt(g.add(var, g.constant(eps)))), gamma), beta);
}

// Scaled dot-product attention, `batch` passes at once: q is the passes'
// query rows stacked [batch * nq, heads * dim], k and v their key rows
// [batch * nk, heads * dim]. key_bias [batch, 1, 1, nk] is added to the
// scores before the softmax: 0 for a key, a large negative number for
// padding. Returns the context rows, [batch * nq, heads * dim].
template <typename Graph>
typename Graph::Node attention(Graph& g, typename Graph::Node q, typename Graph::Node k, typename Graph::Node v,
                               typename Graph::Node key_bias, int batch, int nq, int nk, int heads) {
  const int hd = g.shape(q).back();
  const int dim = hd / heads;
  const auto split = [&](typename Graph::Node x, int n) {
    return g.transpose(g.reshape(x, {batch, n, heads, dim}), 1, 2);  // [batch, heads, n, dim]
  };
  const auto qh = split(q, nq), kh = split(k, nk), vh = split(v, nk);
  auto s = g.matmul(qh, g.transpose(kh, 2, 3));
  s = g.add(g.mul(s, g.constant(1.0 / std::sqrt(static_cast<double>(dim)))), key_bias);
  const auto ctx = g.matmul(g.softmax(s, 3), vh);  // [batch, heads, nq, dim]
  return g.reshape(g.transpose(ctx, 1, 2), {batch * nq, hd});
}

// zf::bce on logits z and 0/1 targets y, elementwise and stable:
// max(z, 0) - z y + log(1 + exp(-|z|)).
template <typename Graph>
typename Graph::Node bce_logits(Graph& g, typename Graph::Node z, typename Graph::Node y) {
  return g.add(g.sub(g.relu(z), g.mul(z, y)), g.log(g.add(g.constant(1.0), g.exp(g.neg(g.abs(z))))));
}

// One SGD step on `params` with their `grads`, held to a global gradient
// norm of max_norm: p - lr min(1, max_norm / |grads|) g. lr and max_norm
// are inputs of shape [1], so a run can change them. Returns the updated
// parameters, in order.
template <typename Graph>
std::vector<typename Graph::Node> clipped_sgd(Graph& g, const std::vector<typename Graph::Node>& params,
                                              const std::vector<typename Graph::Node>& grads,
                                              typename Graph::Node lr, typename Graph::Node max_norm) {
  typename Graph::Node norm2 = g.constant(0.0);
  for (auto d : grads) norm2 = g.add(norm2, g.sum_all(g.square(d)));
  const auto norm = g.maximum(g.sqrt(norm2), g.constant(1e-30));
  const auto step = g.mul(lr, g.minimum(g.constant(1.0), g.div(max_norm, norm)));
  std::vector<typename Graph::Node> out;
  out.reserve(params.size());
  for (std::size_t i = 0; i < params.size(); ++i) out.push_back(g.sub(params[i], g.mul(step, grads[i])));
  return out;
}

}  // namespace graph
}  // namespace zf
