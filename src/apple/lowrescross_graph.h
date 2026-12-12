#pragma once

// The pieces of LowResCross as a zf::apple graph, for the GPU
// implementation (lowrescross_apple.h) to put together. The builders are
// backend-neutral (graph/lowrescross.h); this header names them over
// zf::apple::Graph, which is what ztensor and its users have always used
// (zf::LowResGraphInputs, zf::LowResHeadsGraph, zf::LowResCrossGraph).
//
// Built only with ztensor's GPU target (ZTENSOR_APPLE_GPU).

#if defined(ZTENSOR_APPLE_GPU)

#include "apple/graph.h"
#include "apple/nn.h"
#include "apple/params.h"
#include "graph/lowrescross.h"

namespace zf {

using LowResGraphInputs = zf::graph::GraphInputs<zf::apple::Graph>;
using LowResGraphOutputs = zf::graph::GraphOutputs<zf::apple::Graph>;
using LowResHeadsGraph = zf::graph::HeadsGraph<zf::apple::Graph>;

template <typename T, typename Layout, std::size_t Heads, std::size_t HD>
using LowResCrossGraph = zf::graph::LowResCrossGraph<zf::apple::Graph, T, Layout, Heads, HD>;

}  // namespace zf

#endif  // ZTENSOR_APPLE_GPU
