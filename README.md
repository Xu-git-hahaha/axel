<p><img src="docs/axel.svg" alt="Axel" width="320" height="100"></p>

# Axel

**Axel is a general-purpose training engine for Intel GPUs.** [Define your model and loss in C++17](examples/train.cpp), choose AdamW, SGD or Muon, and call `Tape::step()` for each batch. Axel uses automatic differentiation to build the backward pass and records the full training step, including gradient clipping and parameter updates, for replay through Level Zero.

Axel 1.1 supports general BF16 training and evaluation on a single Intel Arc Pro B70, including multi-`Tape` shared optimizers across shape buckets, variable-length packed sequences (`doc_ids` and dynamic `pos_ids` RoPE), N-D tensor views and 4D permutations, and chunked `> INT32_MAX` vocabulary losses. In [four 32-step reference benchmarks](#training-throughput) spanning ResNet-50 image classification and Qwen4 1B pretraining, Axel delivered 81.63% to 105.88% of the throughput measured with PyTorch on an RTX 4090, and sustained matching rates across [1,024-step training runs](#1024-step-sustained-training).

[简体中文](README.zh-CN.md) · [Download 1.1.0](https://github.com/Xu-git-hahaha/axel/releases/tag/v1.1.0) · [Run a benchmark](benchmarks/README.md) · [Inspect the measurements](benchmarks/results/README.md)

## Build and run

The current target is Linux x86-64 and Intel Arc Pro B70 (Xe2, device ID `0xe223`). Install an Intel GPU driver, the Level Zero headers and loader, an `ocloc` that targets the device, a C++17 compiler, Bash and `ar`. The nGEN headers are included.

```bash
git clone https://github.com/Xu-git-hahaha/axel.git
cd axel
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

- [Tape and shared Optimizer](include/axel/tape.hpp) record static Level Zero command lists per graph shape while allowing multiple `Tape` instances (such as multi-bucket training shapes and live `eval_only` validation graphs via `Tape::bind`) to share one GPU `Optimizer` and live `Parameter` weights (`Parameter::read_floats` / `write_floats`). Supports per-segment `checkpoint()` recomputation, micro-batch `accumulate()`, parameterless input-gradient graphs, and pooled `Device` memory caching.
- [XMX scheduling](src/xmx.cpp) selects matrix tiles and hardware-aware dynamic Split-K partitions from the output geometry, reduction depth (`K` up to and beyond `65,536`) and Xe2 core count, with optional runtime `autotune` and SLM-tiled XMX DPAS or selective 32-aligned padding for unaligned dimensions.
- [Sequence and attention kernels](src/attention.cpp) include 128-thread `64×32` BF16 XMX `flash_attention`, 2D-padded Xe2 nGEN `delta_rule` across all `1..128` head widths and arbitrary sequence lengths, general `O(T·g)` `index_mask` routing at arbitrary/4k+ sequence lengths and compression ratios, and packed multi-document sequence masking (`doc_ids` in `flash_attention`, `causal_conv` and `delta_rule` plus GPU `pos_ids` `rotary`).
- [N-D views, vision and universal ops](src/vision.cpp) provide N-D `Shape` metadata (`reshape`, 1D–4D `permute`), `O(1)`-memory counter-based Philox GPU `dropout`, `softmax` / `log_softmax`, axis `reduce_sum` / `reduce_mean` / `reduce_max`, `clamp`, `masked_fill`, `where`, `layer_norm`, `group_norm`, `gelu`, `bmm`, `conv1d`, generalized `conv2d`, `conv_transpose2d`, `upsample2d`, and `batch_norm` with optional residual+ReLU fusion and frozen running-stat evaluation (`batch >= 1`).
- [Optimizers and losses](src/train.cpp) support AdamW, momentum SGD and Muon with configurable hyperparameters and schedules, register-resident `token_loss`, negative `ignore_index` target masking, and chunked fused `linear_token_loss` for long-context (`> INT32_MAX` virtual logit) language training in bounded scratch memory.
- [Device code](native/) combines Xe2 instructions emitted through nGEN with offline-compiled OpenCL C. The runtime is single-device and does not implement distributed training.

## Training throughput

| Workload | Optimizer | B70 · Axel 1.1 | RTX 4090 · PyTorch | B70 / 4090 |
|:--|:--|--:|--:|--:|
| ResNet-50 · CIFAR-10 | AdamW | 26,232.11 images/s | 25,948.49 images/s | **101.09%** |
| ResNet-50 · CIFAR-10 | SGD | 27,422.04 images/s | 25,898.24 images/s | **105.88%** |
| Qwen4 1B · FineWeb | AdamW | 9,306.84 tokens/s | 11,400.85 tokens/s | **81.63%** |
| Qwen4 1B · FineWeb | Muon | 4,523.65 tokens/s | 4,458.86 tokens/s | **101.45%** |

These are **32-step reference windows** on two different systems. Throughput uses steps 6–32 and includes input copies, forward and backward passes, clipping, the optimizer and synchronized metric reads. ResNet-50 uses **32×32** images at batch 128. Qwen4 uses one 1,024-token sequence per step.

Axel's ResNet-50 rates pool three trials. The other rates use one trace each. The RTX references came from earlier optimized graph runs. Small leads may fall within run-to-run variation. See [timing definitions, hardware and caveats](benchmarks/README.md#measurement-protocol).

## 1,024-step sustained training

| Workload | Optimizer | Sustained rate (steps 6–1,024) | Mean step | Step 1 loss | Step 512 loss | Step 1,024 loss |
|:--|:--|--:|--:|--:|--:|--:|
| ResNet-50 · CIFAR-10 | AdamW | 26,295.32 images/s | 4.87 ms | 2.552857 | 0.913825 | 0.236331 |
| ResNet-50 · CIFAR-10 | SGD | 27,058.03 images/s | 4.73 ms | 2.552857 | 2.256922 | 2.025882 |
| Qwen4 1B · FineWeb | AdamW | 9,234.11 tokens/s | 110.89 ms | 12.528058 | 6.512765 | 6.424461 |
| Qwen4 1B · FineWeb | Muon | 4,437.49 tokens/s | 230.76 ms | 12.528058 | 6.455682 | 6.363317 |

![1,024-step sustained training loss on Intel Arc Pro B70](benchmarks/results/long1024.svg)

## Training loss

All 32 steps are shown without smoothing. The lower plots show the signed difference at each step. The two devices follow similar trends with **different numerical trajectories**. These runs do not establish final accuracy or long-run convergence.

![ResNet-50 cross-entropy and signed loss difference on CIFAR-10](benchmarks/results/resnet50.svg)

![Qwen4 total training loss and signed difference on FineWeb](benchmarks/results/qwen4.svg)

On B70, repeated trials record identical logged loss, pre-clip gradient norm and learning rate at every step. [Inspect the per-step CSVs](benchmarks/results/README.md) or check the artifacts locally with `python3 benchmarks/report.py --check`. This check needs only the Python standard library.

## License

Original Axel code is available under the [MIT License](LICENSE). Bundled and adapted components retain their own terms. See [third-party notices](THIRD_PARTY.md).
