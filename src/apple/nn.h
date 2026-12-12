#pragma once

// The graph helpers of zf::apple's backend: linear, masked_layer_norm,
// attention, bce_logits and clipped_sgd are the backend-neutral ones
// (graph/nn.h); this header brings them into zf::apple for the code that
// names that namespace.

#include "graph/nn.h"

namespace zf {
namespace apple {

using zf::graph::attention;
using zf::graph::bce_logits;
using zf::graph::clipped_sgd;
using zf::graph::linear;
using zf::graph::masked_layer_norm;

}  // namespace apple
}  // namespace zf
