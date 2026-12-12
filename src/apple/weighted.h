#pragma once

// Graphs that read a CPU model's weights and hand their gradients back, on
// the Apple GPU: the backend-neutral GraphWeighted / GraphWeightRuns
// (graph/weighted.h) over zf::apple::Graph. See graph/weighted.h.
//
// Built only with ztensor's GPU target (ZTENSOR_APPLE_GPU).

#if defined(ZTENSOR_APPLE_GPU)

#include "apple/graph.h"
#include "apple/params.h"
#include "graph/weighted.h"

namespace zf {
namespace apple {

using Weighted = zf::graph::GraphWeighted<zf::apple::Graph>;
using WeightRuns = zf::graph::GraphWeightRuns<zf::apple::Graph>;

}  // namespace apple
}  // namespace zf

#endif  // ZTENSOR_APPLE_GPU
