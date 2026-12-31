![Axel](docs/axel.svg)

# Axel Native

**Single-GPU BF16 training on Intel Arc Pro B70.** Build a fixed-shape model in C++17. Axel records the forward pass, reverse-mode gradients, clipping and parameter update into a Level Zero command list for replay.

[简体中文](README.zh-CN.md) · [Download dev.17](https://github.com/Xu-git-hahaha/axel-native/releases/tag/v0.12.0-dev.17) · [Run a benchmark](benchmarks/README.md) · [Inspect the measurements](benchmarks/results/README.md)

## Training throughput

| Workload | Optimizer | B70 · Axel | RTX 4090 · PyTorch | B70 / 4090 |
|:--|:--|--:|--:|--:|
| ResNet-50 · CIFAR-10 | AdamW | 26,288.17 images/s | 25,948.49 images/s | **101.31%** |
| ResNet-50 · CIFAR-10 | SGD | 27,360.19 images/s | 25,898.24 images/s | **105.64%** |
| Qwen4 1B · FineWeb | AdamW | 9,307.52 tokens/s | 11,400.85 tokens/s | **81.64%** |
| Qwen4 1B · FineWeb | Muon | 4,526.67 tokens/s | 4,458.86 tokens/s | **101.52%** |

These are **32-step training windows** on two different systems. Throughput uses steps 6–32 and includes input copies, forward and backward passes, clipping, the optimizer and synchronized metric reads. ResNet-50 uses **32×32** images at batch 128. Qwen4 uses one 1,024-token sequence per step.

Axel's ResNet-50 rates pool three trials. The other rates use one trace each. The RTX references came from earlier optimized graph runs. Small leads may fall within run-to-run variation. See [timing definitions, hardware and caveats](benchmarks/README.md#measurement-protocol).

## Training loss

All 32 steps are shown without smoothing. The lower plots show the signed difference at each step. The two devices follow similar trends with **different numerical trajectories**. These runs do not establish final accuracy or long-run convergence.

![ResNet-50 cross-entropy and signed loss difference on CIFAR-10](benchmarks/results/resnet50.svg)

![Qwen4 total training loss and signed difference on FineWeb](benchmarks/results/qwen4.svg)

On B70, the logged loss, pre-clip gradient norm and learning rate match the prior native versions at every step for all four configurations. [Inspect the per-step CSVs](benchmarks/results/README.md) or check the artifacts locally with `python3 benchmarks/report.py --check`. This check needs only the Python standard library.

## Build and run

The current target is Linux x86-64 and Intel Arc Pro B70 (Xe2, device ID `0xe223`). Install an Intel GPU driver, the Level Zero headers and loader, an `ocloc` that targets the device, a C++17 compiler, Bash and `ar`. The nGEN headers are included.

```bash
git clone https://github.com/Xu-git-hahaha/axel-native.git
cd axel-native
bash build.sh
build/train adamw 6
build/train muon 6
```

Run from the project root so the executables can load the device binaries in `build/`. Set `CXX`, `AR` or `OCLOC` to select tools. Building and running the engine requires no Python, PyTorch, Triton or oneDNN runtime.

| Example | Entry point | Input |
|:--|:--|:--|
| Small training graph | [train.cpp](examples/train.cpp) | Generated in memory |
| ResNet-50 v1.5 | [resnet50.cpp](examples/resnet50.cpp) | CIFAR-10 binary batch |
| 999,663,720-parameter language model | [pretrain.cpp](examples/pretrain.cpp) · [qwen4.hpp](examples/qwen4.hpp) | Little-endian int32 token IDs |

The [benchmark guide](benchmarks/README.md) covers inputs, initialization, optimizer settings and replay checks. To exercise the core tests after building, run `bash tests/run.sh`.

## How it works

- [Tape](include/axel/tape.hpp) records training once for fixed tensor shapes. Step inputs are copied into stable buffers before replay.
- [XMX scheduling](src/xmx.cpp) selects matrix tiles from the output dimensions and reduction length. Independent gradient products can share a dispatch. Each workgroup retains the original reduction order for its output tile.
- [Vision operations](src/vision.cpp) use NHWC data and can fuse batch normalization, a residual addition and ReLU while preserving the two BF16 rounding points.
- [Optimizers](src/train.cpp) support AdamW, momentum SGD and Muon. Gradient norm grouping preserves tile order. The language example uses compact storage for eligible parameters.
- [Native device code](native/) combines Xe2 instructions emitted through nGEN with offline-compiled OpenCL C. The runtime is single-device and does not implement distributed training.

## License

Original Axel Native code is available under the [MIT License](LICENSE). Bundled and adapted components retain their own terms. See [third-party notices](THIRD_PARTY.md).
