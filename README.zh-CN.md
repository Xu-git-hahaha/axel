<p><img src="docs/axel.svg" alt="Axel" width="320" height="100"></p>

# Axel

**Axel 是面向 Intel GPU 的通用训练引擎。** 用 C++17 [定义模型和损失函数](examples/train.cpp)，选择 AdamW、SGD 或 Muon，每个批次调用一次 `Tape::step()`。Axel 通过自动微分构建反向传播计算图，把前向计算、反向传播、梯度裁剪和参数更新记录到同一份 Level Zero 命令列表中，后续批次直接重放。

Axel 1.2 支持在单张 Intel Arc Pro B70 上进行通用 BF16 训练与评估，新增静态图反向拓扑生命周期梯度显存池（支持 `Tensor::retain_grad`）、`32×32` 三态块级跳过 `FlashAttention`（覆盖稀疏/滑动窗口掩码与 `doc_ids` 多文档变长打包）、全并行 XMX `index_mask`（支持任意长度与 4K+ 上下文）、任意分辨率 `3×3` `spread3_general`/`gather3_general` 与 `> 64 MB` 流式 `im2col`、最高 32 平面硬件感知动态 Split-K，以及零 `FP32 dw_accum` 自动分块 `linear_token_loss`。我们用 ResNet-50 做图像分类，用 Qwen4 1B 做语言模型预训练：在[四组 32 步端到端对照测试](#单卡训练实测)中，Axel 吞吐量达到 RTX 4090 上 PyTorch 实测值的 81.54% 至 109.31%，并在 [1,024 步持续长测](#1024-步持续训练长测)中保持稳定吞吐与收敛。

[English](README.md) · [发布包 v1.2.0](https://github.com/Xu-git-hahaha/axel/releases/tag/v1.2.0) · [B70 测试脚本](benchmarks/run_b70.py) · [逐步数据与计算方法](benchmarks/README.md)

## 构建与运行

在 Linux x86-64 上准备 B70（设备 ID `0xe223`）、Intel GPU 驱动、Level Zero 开发头文件和加载器、支持该设备的 `ocloc`、Bash、C++17 编译器和 `ar`。构建过程使用随包提供的 nGEN 头文件，无需联网或 Python 环境。

```sh
bash build.sh
build/gram_layout
build/products
build/training
build/streams
build/sequence
build/vision
build/generality
build/infra
build/train adamw 6
build/train muon 6
```

从源码根目录运行。可通过环境变量 `CXX`、`AR` 和 `OCLOC` 指定工具。`build/gram_layout` 在 CPU 上检查对称矩阵分块的覆盖范围。其他测试使用合成数据，在 B70 上运行。构建生成 `build/libaxel.a`、`build/core.bin`、`build/vocab.bin`、`build/attention.bin`、`build/vision.bin`、`build/delta.bin` 和测试程序。

## 单卡训练实测

| 训练任务 | 优化器 | B70 · Axel 1.2 | RTX 4090 · PyTorch | B70 / 4090 |
|:--|:--|--:|--:|--:|
| ResNet-50 · CIFAR-10 | AdamW | 26,932.34 图/秒 | 25,948.49 图/秒 | **103.79%** |
| ResNet-50 · CIFAR-10 | SGD | 28,308.37 图/秒 | 25,898.24 图/秒 | **109.31%** |
| Qwen4 1B · FineWeb | AdamW | 9,296.59 tokens/s | 11,400.85 tokens/s | **81.54%** |
| Qwen4 1B · FineWeb | Muon | 4,472.66 tokens/s | 4,458.86 tokens/s | **100.31%** |

使用 BF16。每项截取前 32 步，吞吐按第 6 至 32 步的总工作量除以总训练时间计算。ResNet-50 使用原始 32×32 图像，batch 128，B70 合并三次运行。Qwen4 按 1×1024 从零训练。其余各项只有一次记录。两台机器分开测试，4090 使用此前保存的优化版记录。接近持平的差距需要更多独立测试确认。

### 1,024 步持续训练长测

| 训练任务 | 优化器 | 持续吞吐（第 6–1,024 步） | 平均单步耗时 | 第 1 步损失 | 第 512 步损失 | 第 1,024 步损失 |
|:--|:--|--:|--:|--:|--:|--:|
| ResNet-50 · CIFAR-10 | AdamW | 26,996.55 图/秒 | 4.74 ms | 2.552857 | 0.913825 | 0.236331 |
| ResNet-50 · CIFAR-10 | SGD | 28,368.09 图/秒 | 4.51 ms | 2.552857 | 2.256922 | 2.025882 |
| Qwen4 1B · FineWeb | AdamW | 9,234.11 tokens/s | 110.89 ms | 12.528058 | 6.512765 | 6.424461 |
| Qwen4 1B · FineWeb | Muon | 4,437.49 tokens/s | 230.76 ms | 12.528058 | 6.455682 | 6.363317 |

![B70 1,024 步持续训练损失曲线](benchmarks/results/long1024.svg)

下图保留每个训练步。上半部分是两张卡的训练损失，下半部分是 B70 减去 4090 的逐步差值。相同输入下，B70 多次重放记录的逐步损失、裁剪前梯度范数和学习率一致。两张卡的数值有差异，32 步也不足以判断最终精度和长期收敛。

![ResNet-50 逐步交叉熵和差值](benchmarks/results/resnet50.svg)
![Qwen4 逐步总损失和差值](benchmarks/results/qwen4.svg)

[查看统计表和逐步 CSV](benchmarks/results/README.md) · [测试方法与复现说明](benchmarks/README.md)

## ResNet-50 和 CIFAR-10

[图像训练示例](examples/resnet50.cpp) 采用 ResNet-50 v1.5。保留 7×7 步幅 2 卷积和最大池化，残差块按 3、4、6、3 排列，降采样步幅放在 3×3 卷积上。原始图像为 32×32，分类头输出 10 类。总参数量为 23,528,522。

从 [CIFAR-10 数据页](https://www.cs.toronto.edu/~kriz/cifar.html) 获取二进制版并解压。下列命令用同一份训练数据，最后两个参数依次为步数和批量大小。

```sh
build/resnet50 adamw cifar-10-batches-bin/data_batch_1.bin 32 128
build/resnet50 sgd   cifar-10-batches-bin/data_batch_1.bin 32 128
```

程序按文件顺序读取样本（超过单文件样本数时自动跨 epoch 循环），做通道标准化，不用随机增强。批量大小支持 `1..1024` 的任意整数。默认使用种子 42，卷积按 Kaiming 正态分布初始化。最后还可附加一个初值文件，按注册顺序写入小端 FP32。每个卷积块依次读取 OHWI 卷积权重、归一化缩放和平移，主分支在投影捷径之前。最后读取分类头的行主序矩阵和偏置。

两个优化器均用 BF16 卷积、FP32 主权重和优化器状态、全局梯度范数上限 1、权重衰减 0.0005。AdamW 学习率 0.001，两个动量系数为 0.9 和 0.95。SGD 学习率 0.01，动量 0.9，采用耦合 L2 正则化。两者均无预热学习率。程序记录每步的交叉熵、裁剪前梯度范数、学习率和毫秒数。默认剔除前 5 步的耗时，计时涵盖批次传输、前向、反向、参数更新和同步读取指标，排除数据准备和建图。短测用于比较训练速度，不保存检查点。

图像算子使用 `vision` 模块。将 NHWC 图像按像素展平为行，传给 `conv2d` 或 `max_pool2d`。卷积滤波器按输出通道分行。`batch_norm` 在训练时使用当前批次的统计量，传入两块独立的 FP32 设备缓冲区可更新滑动均值和方差。用 `Algorithm::SGD` 选择动量 SGD，动量系数可设为零。AdamW 可用 `Options::fp32_state` 启用全精度状态，此选项与紧凑存储互斥。

### 卷积和归一化调度

矩阵乘根据输出面积和归约长度选择 XMX 分块。小输出、长归约的转置乘积会缩小分块并协同预取输入，单个累加器仍按原顺序遍历归约维度。卷积展开和梯度回填根据通道数、步幅和空间尺寸选择向量化或标量路径。

反向传播时，调度器会把归约长度相同、输出较小且相互独立的权重梯度合并到一次 XMX 启动中。每个工作组负责一块完整输出，不拆分归约。遇到共享权重的再次累加时，调度器先完成已有贡献。小矩阵的梯度范数也能合并计算，每个分块沿用原来的归约顺序和写入位置。

这两项调度由张量形状和依赖关系决定，线性层和卷积层共用。[训练测试](tests/training.cpp) 会逐元素对比合并与独立计算的权重梯度，并检查共享参数和多步重放。

`batch_norm` 的最后一个可选参数 `BatchNormPost` 可以传入同形状的残差张量并启用 ReLU。引擎保留归一化和残差相加后的两次 BF16 舍入。归一化、残差与激活可在一个内核中输出，反向统计也可同时生成残差梯度。下例中的 `mean` 和 `variance` 是两块独立的设备缓冲区。

```cpp
auto& y = tape.batch_norm(x, gamma, beta, 1.e-5f, mean, variance, .1f, {&skip, true});
```

传入 `{nullptr, true}` 只启用 ReLU。分开调用 `batch_norm`、`add` 和 `relu` 可以保留各层中间张量。[图像算子测试](tests/vision.cpp) 比较这两种写法的输出、输入梯度和参数梯度。

## 从零预训练

[完整示例](examples/pretrain.cpp) 用同一套训练库运行 [Qwen4 文本模型](examples/qwen4.hpp)。配置为 20 层、999,663,720 个参数，批量为 1，序列长度为 1024。模型含门控分块递归、稀疏索引注意力、旋转位置编码、共享词嵌入和索引辅助损失。示例不下载权重，也不写检查点。

```sh
build/pretrain adamw 32 < tokens.i32
build/pretrain muon 32 < tokens.i32
```

输入可以是文件或管道。用对应词表在上游完成分词，将词元编号写为连续的小端有符号 32 位整数，取值范围为 0 至 248319。每步预测后一个词元，连续两步共用边界词元。运行 32 步需要 32769 个编号。程序每行依次输出步数、总损失、裁剪前梯度范数、学习率和训练耗时（毫秒）。计时包含拷入词元和同步读取指标，不包含等待上游数据。

默认初始化使用种子 42 和 C++ 标准库的随机分布。不同框架或标准库可能生成不同的初值。如需逐位核对，可将可选的第三个参数指向初始值文件或命名管道。按示例注册顺序提供小端 FP32 数组，无文件头，矩阵按行存储，共享嵌入只提供一次。核对时应使用相同的初值和词元。

## 接入训练循环

[最小训练示例](examples/train.cpp) 展示了参数注册、输入缓冲区和每步更新。自己的程序可以按以下方式链接。

```sh
g++ -std=c++17 -pthread -Iinclude examples/train.cpp build/libaxel.a -lze_loader -o build/example
```

- `Device` 持有 GPU 缓冲区和内核。先加载 `core.bin`，使用宽词表损失时还需以 `vocab` 为模块名加载 `vocab.bin`。
- `Tape` 记录二维、连续、行优先的 BF16 张量运算。参数用 FP32 主权重初始化，线性层权重按输出维度 × 输入维度存放。共享权重复用同一个张量。
- 选择 Muon 后，`Kind::Linear` 使用五轮 Newton–Schulz 更新，`Kind::Matrix` 和 FP32 向量使用 AdamW。词嵌入表应注册为 `Kind::Matrix`。
- `Options::compact` 默认关闭，预训练示例已打开。对元素数是 128 的倍数的 AdamW 矩阵，库拆分存储 FP32 主权重，按块无损编码两组 BF16 动量。完整的 512 元素块会根据两组指数的相对范围选择编码宽度。只有在整个块的舍入进位均可从低位恢复时，才省略进位位图。超出范围的块保留原始字。紧凑模式下的 `master` 为空，请用 `Parameter::read_matrix` 读取。
- 优化器将多个张量的独立更新合并提交。梯度范数仍按参数注册顺序归约。
- Muon 使用分块计算的 Gram 矩阵。满足对称分块条件时，每对互为转置的块只做一次矩阵乘。适用尺寸还可将最后一次乘法和参数更新合并。权重梯度、动量和中间矩阵均在各自的 BF16 边界完成舍入。
- Muon 会合并同形状大矩阵的计算，同时保留各自的范数归约顺序。两个方向缓冲区和两个方阵缓冲区会复用显存。每个缓冲区按需分配，合批时最多容纳 7,200 万个 BF16 元素。单个矩阵超过这一规模时单独处理。
- `normalized_gate` 将分组 RMSNorm 和门控投影连在一起。满足形状和梯度依赖条件时，反向传播会在寄存器中重新计算门控分支，省去中间梯度的写回和读取。`mlp` 根据矩阵尺寸选择是否在权重梯度的矩阵乘期间计算 SwiGLU 梯度。其他尺寸使用独立算子。
- 当 `inject` 直接接入兼容的四路分组 RMSNorm 时，库会合并计算，并保留反向传播需要的 BF16 残差。大矩阵投影可以在生成权重梯度时分块计算平方和。若同一权重也用于词嵌入，更新对应行后会重算受影响的分块。
- 先用 `mse`、`cross_entropy` 或 `token_loss` 完成记录（或启用 `Options::eval_only` / `compile_forward` 录制无梯度的纯前向评估图）。每步通过 `feed`、`Device::transfer` 更新输入和目标，再调用 `step`（`Options::grad_accum_steps > 1` 时可先多次调用 `accumulate` 再 `step`）。
- `cross_entropy` 采用 FP32 分类损失；`token_loss` 支持任意词表宽度的融合寄存器驻留路径。两者均支持以负数标签（如 `-1` 或 `-100`）跳过掩码位置的计损与梯度，并按有效词元数动态归一。
- `Options` 支持自定义 `beta1`、`beta2`、`eps`、`max_grad_norm`（`<= 0` 关闭裁剪）、`Schedule::Cosine` 余弦退火、`Tape::set_lr` 动态覆盖学习率，以及 `Tape::checkpoint` 按段激活重计算。

## 范围

包含任意尺寸 XMX 矩阵乘（含硬件感知动态 Split-K、超深 `K >= 65536` 分块归约、尾块 DPAS 与可选 `autotune`）、多 `Tape` 共享 `Optimizer`（`Tape::bind`）与 `Parameter::read_floats` / `write_floats`、N 维 `Shape`（`reshape`、1D–4D `permute`）、`O(1)` 显存 Philox `dropout`、`softmax`/`log_softmax`、轴归约 `reduce_sum`/`reduce_mean`/`reduce_max`、`clamp`/`masked_fill`/`where`、`bmm`、`LayerNorm`、`GroupNorm`、`GELU`、SwiGLU、分组与门控 RMSNorm、`concat`/`slice`、二维广播逐元素运算、`conv1d`、泛化 `conv2d`（分组、空洞、非方形核与直接 Depthwise）、`conv_transpose2d`、`upsample2d`、冻结统计量 `batch_norm`（支持 `batch = 1` 推理与冻结微调）、门控残差、共享词嵌入、分块超长序列 `linear_token_loss`（支持 `> INT32_MAX` 虚拟词表矩阵）及三类优化器。[门控残差测试](tests/streams.cpp)、[通用性测试](tests/generality.cpp) 与 [基础设施测试](tests/infra.cpp) 逐项核对前反向结果。Xe2 XMX 指令由 C++ 生成，其他设备算子采用 OpenCL C 离线编译。构建与运行均不依赖 PyTorch、Triton 或 oneDNN 运行库。

本版面向单卡图重放，多形状分桶可通过多个 `Tape` 绑定同一个 `Optimizer` 实现零权重拷贝切换。[序列测试](tests/sequence.cpp)、[通用性测试](tests/generality.cpp) 与 [基础设施测试](tests/infra.cpp) 覆盖因果卷积（含 `doc_ids` 多文档隔离）、任意组宽 `gated_rms`、分块递归 `delta_rule`（`1..128` 任意头宽与任意序列长度均通过二维因果/通道对齐自动进入 Xe2 nGEN `DeltaBlock` 快路径，传入 `doc_ids` 时进入多文档隔离内核）、动态 `pos_ids` 旋转位置编码，以及分组查询注意力（既支持任意序列长度/压缩比的 `index_mask` 稀疏掩码，也支持 128 线程 `64×32` 双步 XMX `flash_attention` 与 `doc_ids` 变长打包）。各算子按需自动加载 `build/` 下对应设备模块。

递归内核按八个相邻值通道划分工作。每个子组在寄存器中保留 FP32 状态，按原顺序执行 XMX 点积。同一组键和值的缩放结果可供多个输出行复用。反向传播保留值梯度、键梯度及状态梯度各自的舍入顺序。头数和行跨度不满足直接生成条件时，库使用离线编译的内核。

仅当掩码由当前训练图的 `index_mask` 生成时，显式掩码注意力反向才跳过确定不可见的因果区域。不要从外部改写该掩码。

数据集下载和分词由调用方负责。部分矩阵几何有校准过的分段求和顺序，不能据此推定任意形状都能与其他运行时逐位一致。`Tape`、`Graph` 与 `Optimizer` 析构时会将显存归还给 `Device` 缓存池复用，也可调用 `Device::trim_cache()` 立即释放。

## 开源许可和第三方组件

本项目原创代码采用 [MIT 许可](LICENSE)。第三方组件保留各自许可。

nGEN 的许可和版权说明随源码保存在 [LICENSE](native/deps/ngen/LICENSE) 和 [COPYRIGHT](native/deps/ngen/COPYRIGHT) 中。分块递归参考了 Flash Linear Attention 的算法，随附其 [MIT 许可](native/FLA-LICENSE)。
