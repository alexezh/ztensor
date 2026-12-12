#pragma once

// A CPU model's parameters on the Apple GPU: the backend-neutral
// GraphParams (graph/params.h) over zf::apple::Graph. See graph/params.h.

#include <vector>

#include "apple/graph.h"
#include "graph/params.h"

namespace zf {
namespace apple {

using Params = zf::graph::GraphParams<zf::apple::Graph>;

template <typename Model>
void add_grads(const std::vector<Buffer>& grads, Model& model) {
  zf::graph::add_grads<zf::apple::Graph>(grads, model);
}

}  // namespace apple
}  // namespace zf
