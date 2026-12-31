# Recorded training runs

Rates use steps 6–32. Loss differences use all 32 steps. Each link opens the step records for that configuration.

## ResNet-50 / CIFAR-10

Throughput in images/s. The ratio divides Axel on B70 by the RTX 4090 reference.

| Optimizer | B70 dev.17 | RTX 4090 | Ratio | Individual B70 runs |
|:--|--:|--:|--:|--:|
| [AdamW](resnet50/adamw/) | 26,288.17 | 25,948.49 | 101.31% | 26,294.90 · 26,276.52 · 26,293.09 |
| [SGD](resnet50/sgd/) | 27,360.19 | 25,898.24 | 105.64% | 27,407.33 · 27,305.24 · 27,368.20 |

| Optimizer | B70 final loss | RTX final loss | Mean absolute gap | Max absolute gap |
|:--|--:|--:|--:|--:|
| AdamW | 2.193925 | 2.244775 | 0.160090 | 0.616879 |
| SGD | 2.562290 | 2.430690 | 0.066875 | 0.265424 |

![Per-step loss and signed difference for ResNet-50 / CIFAR-10](resnet50.svg)

All dev.17 trials match B70 dev.15 on every logged loss, gradient norm and learning rate.

| Optimizer | B70 dev.15 | B70 PyTorch XPU | B70 dev.17 |
|:--|--:|--:|--:|
| AdamW | 14,247.97 | 20,005.25 | 26,288.17 |
| SGD | 14,630.67 | 20,767.57 | 27,360.19 |

## Qwen4 1B / FineWeb

Throughput in tokens/s. The ratio divides Axel on B70 by the RTX 4090 reference.

| Optimizer | B70 dev.17 | RTX 4090 | Ratio | Individual B70 runs |
|:--|--:|--:|--:|--:|
| [AdamW](qwen4/adamw/) | 9,307.52 | 11,400.85 | 81.64% | 9,307.52 |
| [Muon](qwen4/muon/) | 4,526.67 | 4,458.86 | 101.52% | 4,526.67 |

| Optimizer | B70 final loss | RTX final loss | Mean absolute gap | Max absolute gap |
|:--|--:|--:|--:|--:|
| AdamW | 8.781494 | 8.782578 | 0.002966 | 0.009952 |
| Muon | 11.652864 | 11.655129 | 0.001536 | 0.004379 |

![Per-step loss and signed difference for Qwen4 1B / FineWeb](qwen4.svg)

All dev.17 trials match B70 dev.14 on every logged loss, gradient norm and learning rate.

The older RTX timer included input wait (AdamW 11,375.25, Muon 4,451.36 tokens/s). The table above uses training time on both devices.

[Protocol and interpretation](../README.md)
