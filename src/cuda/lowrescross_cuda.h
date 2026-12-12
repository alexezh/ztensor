#pragma once

// LowResCross on the CUDA GPU (the facade is lowrescross.h). The
// implementation is the backend-neutral graph/lowrescross_impl.h,
// instantiated on zf::cuda::Graph -- the same code the Apple GPU and the
// CPU graph run.
//
// Built only with ztensor's CUDA target (ZTENSOR_CUDA).

#if defined(ZTENSOR_CUDA)

#include "cuda/graph.h"
#include "graph/lowrescross_impl.h"

namespace zf {

template <typename T, typename Layout, std::size_t Q, std::size_t M, std::size_t Heads,
          std::size_t HeadDim, std::size_t Ffn>
using LowResCrossCuda = zf::graph::LowResCrossGraphImpl<zf::cuda::Graph, T, Layout, Q, M, Heads, HeadDim, Ffn>;

}  // namespace zf

#endif  // ZTENSOR_CUDA
