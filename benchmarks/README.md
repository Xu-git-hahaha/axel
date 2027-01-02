# Training benchmarks

[Measured rates and curves](results/README.md) · [B70 runner](run_b70.py) · [Report generator](report.py) · [简体中文](../README.zh-CN.md)

The repository ships B70 training commands and numeric reference measurements. It contains no RTX training runner. All commands below run from the repository root.

## Reproduce the report without a GPU

```bash
python3 benchmarks/report.py --check
```

This reads the per-step CSVs, verifies sequential steps, finite values, the learning-rate schedules and deterministic replay across repeated B70 traces. It recomputes the tables and both SVGs and checks the committed files byte for byte. Omit `--check` to regenerate them. Python 3.10 or newer is recommended. No extra packages are needed.

## Run on B70

Build with `bash build.sh` first. The Python runner uses the standard library to launch the compiled binary and validate its output rows (`--steps 32` by default, or `--steps 1024` for the sustained runs). The CSV goes to stdout. The rate and input digest go to stderr. The runner does not manage fans, clocks or thermal protection. We used an external monitor with an 80 °C cutoff on either GPU core or memory.

### ResNet-50

Download the **CIFAR-10 binary version** from the [dataset page](https://www.cs.toronto.edu/~kriz/cifar.html). Extract the archive and point the runner at the first binary batch.

```bash
data=cifar-10-batches-bin/data_batch_1.bin
python3 benchmarks/run_b70.py resnet50 adamw "$data" > build/resnet-adamw.csv
python3 benchmarks/run_b70.py resnet50 sgd "$data" > build/resnet-sgd.csv
```

The equivalent C++ entry points are `build/resnet50 adamw "$data" 32 128` and `build/resnet50 sgd "$data" 32 128` (pass `--steps 1024` to `run_b70.py` or `1024 128` to `build/resnet50` for the 1,024-step sustained runs).

### Qwen4 1B

The optional input helper reads only the text column from the first row group of the pinned FineWeb sample-10BT shard. It tokenizes in document order without adding special tokens, appends EOS 248044 after each document and verifies the final byte stream. Use an existing token file to skip this step.

```bash
# Data preparation only
python3 -m pip install pyarrow requests tokenizers
python3 benchmarks/prepare_fineweb.py build/tokens.i32

# Training
python3 benchmarks/run_b70.py qwen4 adamw build/tokens.i32 > build/text-adamw.csv
python3 benchmarks/run_b70.py qwen4 muon build/tokens.i32 > build/text-muon.csv
```

The equivalent C++ commands are `build/pretrain adamw 32 < build/tokens.i32` and `build/pretrain muon 32 < build/tokens.i32`. The default file has 32,769 little-endian int32 IDs; pass `--steps 1024` to both `prepare_fineweb.py` and `run_b70.py` to generate and run the 1,048,577-token (`1,024`-step) sustained trace. Each training step consumes 1,024 input and target pairs and shares a boundary token with the next step.

Use [FineWeb revision 9bb295d](https://huggingface.co/datasets/HuggingFaceFW/fineweb/tree/9bb295ddab0e05d785b879661af7260fed5140fc/sample/10BT) and the [tokenizer at revision c93e56b](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat). The helper accepts `--parquet` and `--tokenizer` for local files.

## Reproduce the recorded initialization

The commands above use the C++ seed-42 initializer. Its random values differ from the CPU fixture used for the published comparisons. To compare the **logged losses**, pass a matching FP32 stream with `--initial PATH` or `--initial -`. The Axel runner accepts both without framework dependencies.

An optional [CPU-only fixture generator](https://github.com/Xu-git-hahaha/axel/releases/download/v1.2.0/reference_init.py) is a separate release asset. It creates random weights without fetching model weights or running any training. It uses NumPy and PyTorch on the CPU. For Qwen4 it also uses Transformers. The environment that generated the B70 fixtures had PyTorch 2.16.0+xpu, NumPy 2.5.5 and Transformers 5.27.1. Compare digests across software builds because random initialization can change. The language fixture materializes roughly 4 GB of parameters in host memory.

```bash
set -o pipefail
# Set INIT to the downloaded release asset.
INIT=./reference_init.py
python3 "$INIT" resnet50 | python3 benchmarks/run_b70.py resnet50 adamw \
  cifar-10-batches-bin/data_batch_1.bin --initial - > build/matched-vision.csv
python3 "$INIT" qwen4 | python3 benchmarks/run_b70.py qwen4 muon \
  build/tokens.i32 --initial - > build/matched-text.csv
```

The fixture generator hashes source tensors in parameter order before converting convolution weights from OIHW to OHWI. The B70 and RTX vision runs recorded identical initialization and input hashes. The RTX language log contains a hash for its entire 128-step target stream and no initial weight digest. For that comparison we matched the architecture, seed, dataset and tokenizer revisions and the order of examples. We cannot verify cross-device bit equality of the language initialization from that log.

| SHA-256 input | Digest |
|:--|:--|
| CIFAR-10 `data_batch_1.bin` | `cee916563c9f80d84e3cc88e17fdc0941787f1244f00a67874d45b261883ada5` |
| Vision FP32 source parameters | `f2fd11666754102edffe4752ca67d8e53e0682787d7267ed650f37e977889e3b` |
| First 4,096 normalized images in NHWC BF16, then int32 labels | `6b761a078b62f8992bff0599e211f87c0664e3720b3d3862c13e816f7c7eeb1b` |
| Language int32 token stream (32 steps) | `317ddba10a98ec0cd46bc0853a87078cbc8dec7c7b6e717e712f1c2693340293` |
| Language int32 token stream (1,024 steps) | `28b9a19fef0b020753ddb5f4524dabdba42284dbd3b027f08a62b4e4e6305d15` |
| Language FP32 source parameters on B70 host | `fa9632974f6654724560d347224cc57d326111bcb675199609c1fad192b8f3af` |

## Measurement protocol

**Timing.** Each result covers steps 6–32. Sum the examples or tokens processed in those steps and divide by their total training time. Pool all three B70 vision runs before division. Other entries have one trace each. Each trace starts at step 1. Training includes input copies, forward, backward, gradient clipping, optimizer updates and reading synchronized metrics. Data preparation, host input wait, compilation, initialization and graph capture are outside the timed region. No checkpoints are written.

**Vision.** ResNet-50 v1.5 has 23,528,522 parameters, a 7×7 stride-2 stem, max pooling, stage depths 3/4/6/3, stride on the 3×3 bottleneck convolution and ten output classes. We use the first 4,096 images in file order, batch 128, 32×32, channel normalization, no augmentation and no resizing. Convolutions use BF16. Master weights and optimizer states use FP32. Global gradient norm clipping is 1. Weight decay is 0.0005. AdamW uses learning rate 0.001, betas (0.9, 0.95) and epsilon 1e-8. SGD uses learning rate 0.01, momentum 0.9 and coupled L2 decay. Neither has learning-rate warmup.

**Language.** The [dense Qwen4 recipe](../examples/qwen4.hpp) has 20 layers and 999,663,720 parameters. It trains from random initialization with batch 1, context 1,024 and a tied embedding. The learning rate ramps to 0.0002 over ten updates. The clip threshold is 1. Master weights are FP32. Matrix momentum and AdamW matrix variances use BF16 storage. Muon updates eligible matrices and uses AdamW on the remaining parameters. The reported objective adds 0.01 times the indexer KL loss to token cross-entropy. The RTX CSV retains both components. The B70 trace records their combined value.

**Systems.** B70 used Axel 1.2.0 on Linux x86-64, GCC 13.3, Level Zero loader 1.36.0.0 and Intel GPU runtime and ocloc 26.48.41415.14. The optional B70 vision baseline used PyTorch 2.16.0+xpu with graph replay, channels-last tensors and fused optimizer updates. The RTX 4090 references used PyTorch 2.11.0+cu128 with graph replay. The RTX vision run also used channels-last tensors, cuDNN autotuning and fused optimizers. The language reference used optimized BF16 kernels.

**Reference timing.** The RTX comparison comes from earlier runs on a separate system. For language we take the first 32 rows of a 128-step trace. Its original `step_s` timer also covered waiting for the data source. We preserve it as `with_data_wait_ms` and use its narrower `train_s` timer as `train_ms` to match the B70 timer. The original rates are given in the [results](results/README.md). Changes in hardware, host overhead and libraries can all affect these comparisons. These ratios describe the measured systems and implementations.

## Interpreting the curves

Each CSV retains the step, training objective, pre-clip global gradient norm, learning rate and training time in milliseconds. All 32 steps contribute to the loss comparisons. The lower plots show the signed difference between Axel and the reference at the same step. The mean absolute gap is the mean of the 32 absolute differences. Each panel uses its own labeled scale.

- **Within B70**, repeated vision trials agree on every logged loss, norm and learning rate at recorded precision. The plotted B70 trace uses the first run after checking all repeats.
- **Across devices**, the curves do differ. BF16 implementations and reduction order can affect the trajectory. These short runs measure early training behavior. They cannot determine final accuracy, perplexity or long-run convergence.

The CSVs under [results](results/) contain only recorded numeric metrics. The input data, checkpoints and reference-device training code are excluded.
