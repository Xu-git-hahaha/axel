# Recorded training runs

32-step cross-device comparisons use steps 6–32. 1,024-step sustained B70 runs use steps 6–1,024. Each link opens the step records for that configuration.

## 1,024-step sustained B70 runs

| Workload | Optimizer | Sustained rate (steps 6–1,024) | Mean step | Step 1 loss | Step 512 loss | Step 1,024 loss |
|:--|:--|--:|--:|--:|--:|--:|
| ResNet-50 / CIFAR-10 | [AdamW](resnet50/adamw/b70-1024.csv) | 26,996.55 images/s | 4.74 ms | 2.552857 | 0.913825 | 0.236331 |
| ResNet-50 / CIFAR-10 | [SGD](resnet50/sgd/b70-1024.csv) | 28,368.09 images/s | 4.51 ms | 2.552857 | 2.256922 | 2.025882 |
| Qwen4 1B / FineWeb | [AdamW](qwen4/adamw/b70-1024.csv) | 9,234.11 tokens/s | 110.89 ms | 12.528058 | 6.512765 | 6.424461 |
| Qwen4 1B / FineWeb | [Muon](qwen4/muon/b70-1024.csv) | 4,437.49 tokens/s | 230.76 ms | 12.528058 | 6.455682 | 6.363317 |

![1,024-step sustained training loss on B70](long1024.svg)

## ResNet-50 / CIFAR-10 (32-step reference window)

Throughput in images/s. The ratio divides Axel 1.2 on B70 by the RTX 4090 reference.

| Optimizer | B70 · Axel 1.2 | RTX 4090 | Ratio | Individual B70 runs |
|:--|--:|--:|--:|--:|
| [AdamW](resnet50/adamw/) | 26,932.34 | 25,948.49 | 103.79% | 26,889.01 · 26,919.23 · 26,988.99 |
| [SGD](resnet50/sgd/) | 28,308.37 | 25,898.24 | 109.31% | 28,306.11 · 28,335.43 · 28,283.63 |

| Optimizer | B70 final loss | RTX final loss | Mean absolute gap | Max absolute gap |
|:--|--:|--:|--:|--:|
| AdamW | 2.160780 | 2.244775 | 0.140493 | 0.567777 |
| SGD | 2.538061 | 2.430690 | 0.067726 | 0.219306 |

![Per-step loss and signed difference for ResNet-50 / CIFAR-10](resnet50.svg)

All repeated B70 trials and the 1,024-step trace prefix match on every logged loss, gradient norm and learning rate.

| Optimizer | B70 PyTorch XPU | B70 · Axel 1.2 |
|:--|--:|--:|
| AdamW | 20,005.25 | 26,932.34 |
| SGD | 20,767.57 | 28,308.37 |

## Qwen4 1B / FineWeb (32-step reference window)

Throughput in tokens/s. The ratio divides Axel 1.2 on B70 by the RTX 4090 reference.

| Optimizer | B70 · Axel 1.2 | RTX 4090 | Ratio | Individual B70 runs |
|:--|--:|--:|--:|--:|
| [AdamW](qwen4/adamw/) | 9,296.59 | 11,400.85 | 81.54% | 9,296.59 |
| [Muon](qwen4/muon/) | 4,472.66 | 4,458.86 | 100.31% | 4,472.66 |

| Optimizer | B70 final loss | RTX final loss | Mean absolute gap | Max absolute gap |
|:--|--:|--:|--:|--:|
| AdamW | 8.781494 | 8.782578 | 0.002966 | 0.009952 |
| Muon | 11.652864 | 11.655129 | 0.001536 | 0.004379 |

![Per-step loss and signed difference for Qwen4 1B / FineWeb](qwen4.svg)

The older RTX timer included input wait (AdamW 11,375.25, Muon 4,451.36 tokens/s). The table above uses training time on both devices.

[Protocol and interpretation](../README.md)
