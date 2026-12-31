# Recorded training runs

32-step cross-device comparisons use steps 6–32. 1,024-step sustained B70 runs use steps 6–1,024. Each link opens the step records for that configuration.

## 1,024-step sustained B70 runs

| Workload | Optimizer | Sustained rate (steps 6–1,024) | Mean step | Step 1 loss | Step 512 loss | Step 1,024 loss |
|:--|:--|--:|--:|--:|--:|--:|
| ResNet-50 / CIFAR-10 | [AdamW](resnet50/adamw/b70-1024.csv) | 26,295.32 images/s | 4.87 ms | 2.552857 | 0.913825 | 0.236331 |
| ResNet-50 / CIFAR-10 | [SGD](resnet50/sgd/b70-1024.csv) | 27,058.03 images/s | 4.73 ms | 2.552857 | 2.256922 | 2.025882 |
| Qwen4 1B / FineWeb | [AdamW](qwen4/adamw/b70-1024.csv) | 9,234.11 tokens/s | 110.89 ms | 12.528058 | 6.512765 | 6.424461 |
| Qwen4 1B / FineWeb | [Muon](qwen4/muon/b70-1024.csv) | 4,437.49 tokens/s | 230.76 ms | 12.528058 | 6.455682 | 6.363317 |

![1,024-step sustained training loss on B70](long1024.svg)

## ResNet-50 / CIFAR-10 (32-step reference window)

Throughput in images/s. The ratio divides Axel 1.1 on B70 by the RTX 4090 reference.

| Optimizer | B70 · Axel 1.1 | RTX 4090 | Ratio | Individual B70 runs |
|:--|--:|--:|--:|--:|
| [AdamW](resnet50/adamw/) | 26,232.11 | 25,948.49 | 101.09% | 26,265.20 · 26,152.49 · 26,279.00 |
| [SGD](resnet50/sgd/) | 27,422.04 | 25,898.24 | 105.88% | 27,404.28 · 27,406.36 · 27,455.54 |

| Optimizer | B70 final loss | RTX final loss | Mean absolute gap | Max absolute gap |
|:--|--:|--:|--:|--:|
| AdamW | 2.160780 | 2.244775 | 0.140493 | 0.567777 |
| SGD | 2.538061 | 2.430690 | 0.067726 | 0.219306 |

![Per-step loss and signed difference for ResNet-50 / CIFAR-10](resnet50.svg)

All repeated B70 trials and the 1,024-step trace prefix match on every logged loss, gradient norm and learning rate.

| Optimizer | B70 PyTorch XPU | B70 · Axel 1.1 |
|:--|--:|--:|
| AdamW | 20,005.25 | 26,232.11 |
| SGD | 20,767.57 | 27,422.04 |

## Qwen4 1B / FineWeb (32-step reference window)

Throughput in tokens/s. The ratio divides Axel 1.1 on B70 by the RTX 4090 reference.

| Optimizer | B70 · Axel 1.1 | RTX 4090 | Ratio | Individual B70 runs |
|:--|--:|--:|--:|--:|
| [AdamW](qwen4/adamw/) | 9,306.84 | 11,400.85 | 81.63% | 9,306.84 |
| [Muon](qwen4/muon/) | 4,523.65 | 4,458.86 | 101.45% | 4,523.65 |

| Optimizer | B70 final loss | RTX final loss | Mean absolute gap | Max absolute gap |
|:--|--:|--:|--:|--:|
| AdamW | 8.781494 | 8.782578 | 0.002966 | 0.009952 |
| Muon | 11.652864 | 11.655129 | 0.001536 | 0.004379 |

![Per-step loss and signed difference for Qwen4 1B / FineWeb](qwen4.svg)

The older RTX timer included input wait (AdamW 11,375.25, Muon 4,451.36 tokens/s). The table above uses training time on both devices.

[Protocol and interpretation](../README.md)
