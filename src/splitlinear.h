#pragma once

// SplitLinear: the Q, K or V projection of a row that keeps its state at full
// width (lowrescross_layout.h, a split Layout). A row is [fixed | state]; the
// wide, sparse fixed part goes to a low width through one matrix, the state
// through a square one of its own:
//
//   out = [A · fixed (Low) | B · state (State)]
//
// Every layer has its own A and B for each of Q, K and V. The two are dealt
// over the attention's heads, so each head scores on both: head h's slice is
// [A's h-th Low / Heads values | B's h-th State / Heads values].
//
// `Stack` of them read the same rows at once, their outputs side by side
// (each Low + State wide): the CPU's Q, K and V in one product.
//
// It has a Linear's interface for rows; its parts (a, b) are the layers an
// optimizer or a file visits.

#include <algorithm>
#include <cstddef>
#include <vector>

#include "layers.h"

namespace zf {

template <typename T, std::size_t Fixed, std::size_t State, std::size_t Low, std::size_t Heads, std::size_t Stack = 1>
struct SplitLinear {
  static_assert(Low % Heads == 0 && State % Heads == 0, "both parts dealt evenly over the heads");
  static constexpr std::size_t kOne = Low + State;  // one projection's width
  static constexpr std::size_t in_dim = Fixed + State;
  static constexpr std::size_t out_dim = Stack * kOne;
  static constexpr std::size_t kLowHead = Low / Heads, kStateHead = State / Heads, kHead = kLowHead + kStateHead;

  Linear<T, Fixed, Stack * Low> a;
  Linear<T, State, Stack * State> b;

  // B starts as the identity: the state read as it is.
  template <typename Rng>
  void randomize(Rng& rng) {
    a.randomize(rng);
    b.randomize(rng);  // (its bias zeroed)
    b.weight().fill(T{});
    for (std::size_t o = 0; o < Stack * State; ++o) b.weight().data()[o * State + o % State] = T{1};
  }

  void forward_into(const T* x, T* out, std::size_t rows) const {
    std::vector<T> xa, xb, oa(rows * Stack * Low), ob(rows * Stack * State);
    split(x, rows, &xa, &xb);
    a.forward_into(xa.data(), oa.data(), rows);
    b.forward_into(xb.data(), ob.data(), rows);
    for (std::size_t i = 0; i < rows; ++i) {
      each_piece([&](std::size_t to, std::size_t from, std::size_t n, bool low) {
        const T* f = low ? oa.data() + i * Stack * Low : ob.data() + i * Stack * State;
        std::copy(f + from, f + from + n, out + i * out_dim + to);
      });
    }
  }

  // Adds into *dx and into the parts' gradients, as Linear's.
  void backward_into(const T* x, const T* d_out, T* dx, std::size_t rows) {
    std::vector<T> xa, xb, ga(rows * Stack * Low), gb(rows * Stack * State);
    split(x, rows, &xa, &xb);
    for (std::size_t i = 0; i < rows; ++i) {
      each_piece([&](std::size_t to, std::size_t from, std::size_t n, bool low) {
        const T* d = d_out + i * out_dim + to;
        std::copy(d, d + n, (low ? ga.data() + i * Stack * Low : gb.data() + i * Stack * State) + from);
      });
    }
    std::vector<T> dxa(rows * Fixed), dxb(rows * State);
    a.backward_into(xa.data(), ga.data(), dxa.data(), rows);
    b.backward_into(xb.data(), gb.data(), dxb.data(), rows);
    for (std::size_t i = 0; i < rows; ++i) {
      T* d = dx + i * in_dim;
      for (std::size_t k = 0; k < Fixed; ++k) d[k] += dxa[i * Fixed + k];
      for (std::size_t k = 0; k < State; ++k) d[Fixed + k] += dxb[i * State + k];
    }
  }

  template <typename Visit>
  void visit_layers(Visit&& visit) {
    visit(a);
    visit(b);
  }

 private:
  static void split(const T* x, std::size_t rows, std::vector<T>* xa, std::vector<T>* xb) {
    xa->resize(rows * Fixed);
    xb->resize(rows * State);
    for (std::size_t i = 0; i < rows; ++i) {
      const T* r = x + i * in_dim;
      std::copy(r, r + Fixed, xa->data() + i * Fixed);
      std::copy(r + Fixed, r + in_dim, xb->data() + i * State);
    }
  }
  // f(place in out, place in a's or b's output, how many, a's): every piece
  // of a row's output.
  template <typename F>
  static void each_piece(F&& f) {
    for (std::size_t s = 0; s < Stack; ++s) {
      for (std::size_t h = 0; h < Heads; ++h) {
        const std::size_t to = s * kOne + h * kHead;
        f(to, s * Low + h * kLowHead, kLowHead, true);
        f(to + kLowHead, s * State + h * kStateHead, kStateHead, false);
      }
    }
  }
};

}  // namespace zf
