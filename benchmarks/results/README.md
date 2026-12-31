# Recorded training runs

Rates use steps 6–32. Loss differences use all 32 steps. Each link opens the step records for that configuration.

## ResNet-50 / CIFAR-10

Throughput in images/s. The ratio divides Axel 1.0 on B70 by the RTX 4090 reference.

| Optimizer | B70 · Axel 1.0 | RTX 4090 | Ratio | Individual B70 runs |
|:--|--:|--:|--:|--:|
| [AdamW](resnet50/adamw/) | 26,332.17 | 25,948.49 | 101.48% | 26,353.92 · 26,296.17 · 26,346.49 |
| [SGD](resnet50/sgd/) | 27,434.98 | 25,898.24 | 105.93% | 27,405.90 · 27,444.59 · 27,454.49 |

| Optimizer | B70 final loss | RTX final loss | Mean absolute gap | Max absolute gap |
|:--|--:|--:|--:|--:|
| AdamW | 2.196073 | 2.244775 | 0.161357 | 0.616879 |
| SGD | 2.518603 | 2.430690 | 0.060406 | 0.265424 |

![Per-step loss and signed difference for ResNet-50 / CIFAR-10](resnet50.svg)

All repeated B70 trials match on every logged loss, gradient norm and learning rate.

| Optimizer | B70 PyTorch XPU | B70 · Axel 1.0 |
|:--|--:|--:|
| AdamW | 20,005.25 | 26,332.17 |
| SGD | 20,767.57 | 27,434.98 |

## Qwen4 1B / FineWeb

Throughput in tokens/s. The ratio divides Axel 1.0 on B70 by the RTX 4090 reference.

| Optimizer | B70 · Axel 1.0 | RTX 4090 | Ratio | Individual B70 runs |
|:--|--:|--:|--:|--:|
| [AdamW](qwen4/adamw/) | 9,303.22 | 11,400.85 | 81.60% | 9,303.22 |
| [Muon](qwen4/muon/) | 4,524.04 | 4,458.86 | 101.46% | 4,524.04 |

| Optimizer | B70 final loss | RTX final loss | Mean absolute gap | Max absolute gap |
|:--|--:|--:|--:|--:|
| AdamW | 8.781494 | 8.782578 | 0.002966 | 0.009952 |
| Muon | 11.652864 | 11.655129 | 0.001536 | 0.004379 |

![Per-step loss and signed difference for Qwen4 1B / FineWeb](qwen4.svg)

The older RTX timer included input wait (AdamW 11,375.25, Muon 4,451.36 tokens/s). The table above uses training time on both devices.

[Protocol and interpretation](../README.md)
