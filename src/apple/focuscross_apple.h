#pragma once

// FocusCross on the Apple GPU (the facade is focuscross.h), on ztensor's
// zf::apple graphs. The implementation is the backend-neutral
// graph/focuscross_impl.h, instantiated on zf::apple::Graph; the same code
// runs on the CPU graph and on CUDA.
//
// Built only with ztensor's GPU target (ZTENSOR_APPLE_GPU).

#if defined(ZTENSOR_APPLE_GPU)

#include "apple/focuscross_graph.h"
#include "apple/graph.h"
#include "apple/lowrescross_graph.h"
#include "apple/weighted.h"
#include "graph/focuscross_impl.h"

namespace zf {

template <typename T, typename Layout, std::size_t Q, std::size_t M, std::size_t Heads,
          std::size_t HeadDim, std::size_t Ffn>
using FocusCrossApple = zf::graph::FocusCrossGraphImpl<zf::apple::Graph, T, Layout, Q, M, Heads, HeadDim, Ffn>;

}  // namespace zf

#endif  // ZTENSOR_APPLE_GPU
