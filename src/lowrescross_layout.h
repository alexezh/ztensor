#pragma once

// What every LowResCross implementation shares (lowrescross.h is the
// facade): the Layout contract, a pass's inputs, the weights and where a
// batch runs. The implementations (cpu/lowrescross_cpu.h, and on the GPU
// apple/lowrescross_apple.h and cuda/lowrescross_cuda.h) hold only their activations and caches; the
// weights are the facade's, so saving, loading and the optimizer see one
// model whatever ran it.
//
// LowResCross knows nothing of what a row means. A row is a wide, sparse
// vector of kWidth floats -- most of it absent for any one row -- with a
// read mask saying which slots are present. The transformer reads a row
// through low-dimensional projections (attention in Heads x HeadDim, the
// feed-forward in Ffn) and restores what it computes into the row's state
// slots [kStateOffset, kStateOffset + kState), only where the row's write
// mask allows. The model supplies the meaning as a Layout:
//
//   struct Layout {
//     using Input = ...;      // what describes one row (the caller's token)
//     using StateGrad = ...;  // the gradient on a query row's input state,
//                             // as the caller wants it back
//     static constexpr std::size_t kWidth;        // the row
//     static constexpr std::size_t kStateOffset;  // where the state starts
//     static constexpr std::size_t kState;        // its width
//     // Learned ids: kIdSlots ids per row, slot s looked up in its own
//     // table of kIds x kIdDim and added into the row at kIdAt[s].
//     static constexpr std::size_t kIds, kIdDim, kIdSlots;
//     static constexpr std::array<std::size_t, kIdSlots> kIdAt;
//     // Optional: slots that share a table. Slot s is looked up in table
//     // kIdTable[s], of kIdTables (every table is some slot's).
//     static constexpr std::size_t kIdTables;
//     static constexpr std::array<std::size_t, kIdSlots> kIdTable;
//     // Optional: each table's starting scale (its values' deviation; the
//     // Embedding's own small one otherwise). An id that stands for a
//     // one-hot field wants 1 / sqrt(kIdDim): as long as the one-hot was.
//     static constexpr std::array<float, kIdTables> kIdInit;
//
//     template <typename T> static void put(T* row, const Input&);
//         // the row's fixed part, over a zeroed row (kWidth)
//     template <typename T> static void put_mask(T* mask, const Input&);
//         // which slots are present (kWidth), over zeros
//     template <typename T> static void put_write_mask(T* mask, const Input&);
//         // which state slots the layers may write (kState), over zeros
//     static int id(const Input&, std::size_t slot);  // -1 for none
//     template <typename T> static StateGrad state_grad(const T* d_state, const Input&);
//         // the gradient on the row's state (kState), handed back
//   };
//
// A split Layout keeps the state at full width in the attention: it has
//
//     static constexpr bool kSplitState = true;
//
// and its row is [fixed | state] (kStateOffset + kState == kWidth). Each Q,
// K and V is then two matrices of its layer's own, one that takes the fixed
// part to HD - kState and a square one on the state (splitlinear.h); HD, the
// attention's width, is the two together.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

#include "layers.h"
#include "splitlinear.h"
#include "tensor.h"

// The environment variable that turns the GPU on (1) or off (0). A program
// may name its own before including this.
#ifndef ZTENSOR_LOWRES_GPU_ENV
#define ZTENSOR_LOWRES_GPU_ENV "ZTENSOR_GPU"
#endif
// On or off when the variable is not set. A program may turn it on (1).
#ifndef ZTENSOR_LOWRES_GPU_DEFAULT
#define ZTENSOR_LOWRES_GPU_DEFAULT 0
#endif

namespace zf {

template <typename Layout>
constexpr bool lowres_split_state() {
  if constexpr (requires { Layout::kSplitState; }) return Layout::kSplitState;
  else return false;
}

// The id tables, and the one slot s is looked up in: its own, unless the
// Layout says which slots share.
template <typename Layout>
constexpr std::size_t lowres_id_tables() {
  if constexpr (requires { Layout::kIdTables; }) return Layout::kIdTables;
  else return Layout::kIdSlots;
}
template <typename Layout>
constexpr std::size_t lowres_id_table(std::size_t s) {
  if constexpr (requires { Layout::kIdTables; }) return Layout::kIdTable[s];
  else return s;
}

// `Stack` projections of a row to the attention's HD, side by side.
template <typename T, typename Layout, std::size_t HD, std::size_t Heads, std::size_t Stack, bool Split>
struct LowResProjOf {
  using type = Linear<T, Layout::kWidth, Stack * HD>;
};
template <typename T, typename Layout, std::size_t HD, std::size_t Heads, std::size_t Stack>
struct LowResProjOf<T, Layout, HD, Heads, Stack, true> {
  static_assert(Layout::kStateOffset + Layout::kState == Layout::kWidth, "a split row is [fixed | state]");
  static_assert(HD > Layout::kState, "the attention holds the state and the fixed part's low width");
  using type = SplitLinear<T, Layout::kStateOffset, Layout::kState, HD - Layout::kState, Heads, Stack>;
};
template <typename T, typename Layout, std::size_t HD, std::size_t Heads, std::size_t Stack = 1>
using LowResProj = typename LowResProjOf<T, Layout, HD, Heads, Stack, lowres_split_state<Layout>()>::type;

// A projection's Linears: itself, or a split one's two.
template <typename P, typename Visit>
void visit_proj(P& p, Visit&& visit) {
  if constexpr (requires { p.a; p.b; }) {
    visit(p.a);
    visit(p.b);
  } else {
    visit(p);
  }
}

// One pass of a batch: its query rows over its memory rows. Both must
// outlive the pass's backward().
template <typename Input>
struct LowResPass {
  const std::vector<Input>* queries = nullptr;
  const std::vector<Input>* memory = nullptr;
};

// --- where a batch runs ------------------------------------------------------
//
// Every device implements the whole model: the same forward, backward,
// memories' cache and whole step, through a backend graph (zf::apple,
// zf::cpu, zf::cuda). There is no fallback from one implementation to
// another: a batch runs on the device it was picked for, and a device that
// is asked for but not built (or not present) throws.
//
// A GPU run has a fixed cost of a few milliseconds, whatever its size, so
// the GPU pays only for big batches: with the GPU on, a batch of
// kLowResGpuMinPasses passes or more runs there, and anything smaller runs
// on the CPU -- with the same graph code, so the two paths are the same
// implementation on different devices, not one falling back to the other.

enum class LowResDevice {
  kAuto,  // by batch size (lowres_device_for)
  kCpu,
  kApple,
  kCuda,
};

// The compiled, available GPU devices report themselves; the layout only
// knows their names.
#if defined(ZTENSOR_APPLE_GPU)
namespace apple {
bool available();
}
#endif
#if defined(ZTENSOR_CUDA)
namespace cuda {
bool available();
}
#endif

// The GPU this build runs on: CUDA when it is there, else Apple, else none
// (kCpu).
inline LowResDevice lowres_gpu_device() {
#if defined(ZTENSOR_CUDA)
  if (zf::cuda::available()) return LowResDevice::kCuda;
#endif
#if defined(ZTENSOR_APPLE_GPU)
  if (zf::apple::available()) return LowResDevice::kApple;
#endif
  return LowResDevice::kCpu;
}

// On a build with a GPU target: ZTENSOR_LOWRES_GPU_ENV from the
// environment (1 on, 0 off), else ZTENSOR_LOWRES_GPU_DEFAULT.
inline bool lowres_gpu_enabled() {
#if defined(ZTENSOR_APPLE_GPU) || defined(ZTENSOR_CUDA)
  static const bool on = [] {
    const char* env = std::getenv(ZTENSOR_LOWRES_GPU_ENV);
    if (env == nullptr || *env == '\0') return ZTENSOR_LOWRES_GPU_DEFAULT != 0;
    return std::strtol(env, nullptr, 10) > 0;
  }();
  return on;
#else
  return false;
#endif
}

inline constexpr std::size_t kLowResGpuMinPasses = 64;

// The GPU's training batch: a step costs about 4 ms whatever its size.
inline constexpr std::size_t kLowResGpuBatch = 256;

inline LowResDevice lowres_device_for(std::size_t passes) {
  if (!lowres_gpu_enabled() || passes < kLowResGpuMinPasses) return LowResDevice::kCpu;
  return lowres_gpu_device();
}

// A facade's GPU implementation, made on first use. A copy of the model
// starts without one (the GPU's buffers are not the copy's).
template <typename Gpu>
struct LowResGpuSlot {
  LowResGpuSlot() = default;
  LowResGpuSlot(const LowResGpuSlot&) {}
  LowResGpuSlot& operator=(const LowResGpuSlot&) {
    p.reset();
    return *this;
  }
  Gpu& get() const {
    if (p == nullptr) p = std::make_shared<Gpu>();
    return *p;
  }
  mutable std::shared_ptr<Gpu> p;
};

// --- the weights -------------------------------------------------------------

// The id embeddings, then each layer. HD is the attention width (heads x
// head dim), Ffn the feed-forward's. Every map reads the whole row and the
// output maps write only the state.
template <typename T, typename Layout, std::size_t HD, std::size_t Ffn, std::size_t Heads>
struct LowResCrossWeights {
  static constexpr std::size_t kWidth = Layout::kWidth;
  static constexpr std::size_t kState = Layout::kState;
  using Input = typename Layout::Input;
  using Proj = LowResProj<T, Layout, HD, Heads>;
  struct Layer {
    LayerNorm<T, kWidth> n1, n2, nm, n3;
    Proj qs, ks, vs, qc, kc, vc;
    Linear<T, HD, kState> os, oc;
    Linear<T, kWidth, Ffn> f1;
    Linear<T, Ffn, kState> f2;
  };

  explicit LowResCrossWeights(std::size_t levels) : layers(levels) {}

  template <typename Rng>
  void randomize(Rng& rng) {
    for (std::size_t t = 0; t < ids.size(); ++t) {
      if constexpr (requires { Layout::kIdInit; }) ids[t].randomize(rng, static_cast<T>(Layout::kIdInit[t]));
      else ids[t].randomize(rng);
    }
    for (Layer& l : layers) {
      for (auto* p : {&l.qs, &l.ks, &l.vs, &l.qc, &l.kc, &l.vc}) p->randomize(rng);
      l.os.randomize(rng);
      l.oc.randomize(rng);
      l.f1.randomize(rng);
      l.f2.randomize(rng);
      // Start each layer near the identity: small writes into the state.
      scale_weights(l.os, T{0.1});
      scale_weights(l.oc, T{0.1});
      scale_weights(l.f2, T{0.1});
    }
  }

  // The order every implementation takes them in (and the files keep).
  template <typename Visit>
  void visit_layers(Visit&& visit) {
    for (auto& e : ids) visit(e);
    for (Layer& l : layers) {
      for (auto* n : {&l.n1, &l.n2, &l.nm, &l.n3}) visit(*n);
      for (auto* p : {&l.qs, &l.ks, &l.vs, &l.qc, &l.kc, &l.vc}) visit_proj(*p, visit);
      visit(l.os);
      visit(l.oc);
      visit(l.f1);
      visit(l.f2);
    }
  }

  // A whole row: its fixed part, then the learned id fields.
  void put(T* x, const Input& t) const {
    Layout::put(x, t);
    for (std::size_t s = 0; s < Layout::kIdSlots; ++s) {
      const int id = Layout::id(t, s);
      if (id < 0) continue;
      const auto e = ids[lowres_id_table<Layout>(s)].forward(static_cast<std::size_t>(id));
      T* at = x + Layout::kIdAt[s];
      for (std::size_t k = 0; k < Layout::kIdDim; ++k) at[k] += e(k);
    }
  }

  // The gradient on a row (kWidth) into its id embeddings.
  void identity_backward(const Input& t, const T* d) {
    Tensor<T, Layout::kIdDim> g;
    for (std::size_t s = 0; s < Layout::kIdSlots; ++s) {
      const int id = Layout::id(t, s);
      if (id < 0) continue;
      for (std::size_t k = 0; k < Layout::kIdDim; ++k) g(k) = d[Layout::kIdAt[s] + k];
      ids[lowres_id_table<Layout>(s)].backward(static_cast<std::size_t>(id), g);
    }
  }

  std::array<Embedding<T, Layout::kIds, Layout::kIdDim>, lowres_id_tables<Layout>()> ids;
  std::vector<Layer> layers;
  // Moves on every change of the weights (the facade moves it). What an
  // implementation made from them -- the GPU's copy, the cache's K and V --
  // is good while it stands.
  std::uint64_t version = 1;

 private:
  template <typename L>
  static void scale_weights(L& l, T s) {
    for (std::size_t i = 0; i < l.weight().size(); ++i) l.weight().data()[i] *= s;
  }
};

}  // namespace zf
