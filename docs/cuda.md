# CUDA GPU

`src/cuda/`: the same training graphs on CUDA. Off by default; a build with
the CUDA toolkit gets it with `-DZTENSOR_CUDA=ON`. The target is
`ztensor_cuda`, and it defines `ZTENSOR_CUDA` for whatever links it. Builds
without CUDA don't change.

The three devices run one implementation. `graph/` holds the backend-neutral
builders (`linear`, `masked_layer_norm`, `attention`, `bce_logits`,
`clipped_sgd`, `LowResCrossGraph`, `FocusCrossGraph`, `HeadsGraph`,
`Params`, `Weighted`, `WeightRuns`), written against a graph's op API.
`zf::apple::Graph` (MPSGraph), `zf::cpu::Graph` (the host reference) and
`zf::cuda::Graph` provide that API, so the same model code and the same
whole-step heads run on every device -- no backend is simulated by another.

## Graphs

```cpp
zf::cuda::Graph g;
const Node x = g.input({rows, in});
const Node y = zf::graph::linear(g, x, w, b);
const Node loss = g.sum_all(g.softmax_ce(y, target));
const auto grads = g.gradients(loss, {w, b});
g.run({{x, xb}, {w, wb}, {b, bb}, {target, tb}}, {{grads[0], dwb}, {grads[1], dbb}});
```

- Shapes are fixed when the graph is built; a batch is padded to them and
  masks keep the padding out. Everything is float32 except integer ids
  (`input_ints`, `one_hot`, `gather`).
- `Buffer` is CUDA managed memory: host and device both address it, so
  feeding an input and reading a result are plain stores and loads.
  `Graph::run` synchronizes before it returns.
- The op set, the masks and the gradients are the CPU reference's
  (`src/cpu/graph.cpp`): elementwise with broadcasting, reductions (max has
  no gradient), matmul, transpose/reshape/slice/pad/concat, one-hot, gather,
  softmax, softmax cross entropy, `stop_gradient`.
- The autodiff is the same op-level vjp rules as the CPU graph; the kernels
  and the reverse sweep live in `src/cuda/graph.cu`.

## LowResCross and FocusCross

`cuda/lowrescross_cuda.h` and `cuda/focuscross_cuda.h` instantiate the
backend-neutral implementations (`graph/lowrescross_impl.h`,
`graph/focuscross_impl.h`) on `zf::cuda::Graph`. The facade picks
`LowResDevice::kCuda` for a batch when the CUDA target is built, a device is
present and the batch is large enough (`lowres_device_for`), or when
`set_device(kCuda)` asks for it.

Weights stay on the CPU model (the master copy); `GraphWeightRuns` uploads
them when their version moves, and gradients come back into the model's at
the end of a sequence. `step_batch` runs the stack, the model's heads and
every gradient in one run, as on Apple.

## Build

```sh
cmake --preset release -DZTENSOR_CUDA=ON
cmake --build build/release
```

The toolkit is found with CMake's `CUDAToolkit` module; the backend uses
`cudart` only. (vcpkg's `cuda` port is CUDA 10.1 and is not used; point
`CUDAToolkit_ROOT` at a current toolkit if CMake cannot find one.)

The CUDA path is compile-gated: machines without CUDA build and test the
CPU and Apple backends exactly as before.
