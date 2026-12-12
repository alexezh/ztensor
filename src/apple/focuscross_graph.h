#pragma once

// FocusCross as a zf::apple graph, for the GPU implementation
// (focuscross_apple.h). The builder is backend-neutral
// (graph/focuscross.h); this header names it over zf::apple::Graph, which
// is what ztensor and its users have always used (zf::FocusCrossGraph).
//
// Built only with ztensor's GPU target (ZTENSOR_APPLE_GPU).

#if defined(ZTENSOR_APPLE_GPU)

#include "apple/graph.h"
#include "apple/lowrescross_graph.h"
#include "apple/params.h"
#include "graph/focuscross.h"

namespace zf {

template <typename T, typename Layout, std::size_t Heads, std::size_t HD>
using FocusCrossGraph = zf::graph::FocusCrossGraph<zf::apple::Graph, T, Layout, Heads, HD>;

}  // namespace zf

#endif  // ZTENSOR_APPLE_GPU
