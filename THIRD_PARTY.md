# Third-party notices

## nGEN

The Intel GPU code generator uses unmodified nGEN headers from the oneDNN v3.9.1 source distribution. The [upstream location and source archive digest](native/deps/NOTICE) accompany the bundled [Apache 2.0 license](native/deps/ngen/LICENSE) and [copyright notices](native/deps/ngen/COPYRIGHT) for included components.

## Flash Linear Attention

The chunked recurrence in [delta.cl](native/delta.cl) and [delta_grad.cl](native/delta_grad.cl) adapts equations from Flash Linear Attention. Its [MIT notice](native/FLA-LICENSE) credits Songlin Yang, Yu Zhang and Zhiyuan Li.

## Data and tools

The repository includes numeric logs of training runs. Download datasets, the tokenizer, the driver and the compilers separately. See the [benchmark guide](benchmarks/README.md) for the input sources and revisions.
