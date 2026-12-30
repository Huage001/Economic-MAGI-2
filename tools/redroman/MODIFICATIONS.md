# Modifications based on the MAGI model

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

This is an independent, non-commercial research modification based on the MAGI model. The source references are [SandAI-org/MAGI-2 at bb7cae9](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) and [sand-ai/MAGI-2 at 43a3c12](https://huggingface.co/sand-ai/MAGI-2/tree/43a3c128df8df62625dde2742306ce401c3cef34).

* `magi2_int4/adapter.py` and `magi2_int4/launch.py` replace the routed expert call and checkpoint loader at runtime. The original checkout remains untouched.
* `magi2_int4/quant.py`, `convert.py` and `audit.py` implement a new signed INT4 shard layout and validation. The model index now covers the unchanged dense parameters. The custom manifest describes the packed routed weights and optional input transforms.
* The Python and CUDA operators, calibration modules, CPU prefetch implementation, tests, results and documentation are project additions. Calibration imports and the PCA helper were adapted for standalone use in this package.
* In the evaluated derivative, the routed experts in layers 2–37 were modified. Their packed weights and scales changed. Twelve heads received input transforms after routing. Other transformer tensors retained their precision. No original or modified weights are supplied here.

The upstream [LICENSE](LICENSE), [NOTICE](NOTICE) and [Apache 2.0 license text](licenses/Apache-2.0.txt) are retained. Review the agreement including its commercial use, distribution and training restrictions and its Acceptable Use Policy.

## CPU conversion for Economic-MAGI-2
Based on [RedRoman/MAGI-2-INT4 at 88c2559](https://github.com/RedRoman/MAGI-2-INT4/tree/88c2559b1a4320e51fa6c5e2f0655c798dbc14ca).
The CPU conversion uses the original quantization and audit functions. An optional
parallel pass writes independent expert shards before the normal manifest pass.
The ARM CPU packer checks its results against the reference quantizer. Default
conversion is direct rank-0 quantization, with no learned calibration or rotation.
The current reference checkpoint has no input transforms. The model changes
described above the CPU conversion section refer to the upstream project.
The Ascend runtime uses W4A16 grouped matmul with FP16 activations.

## Calibrated G64 option

The optional calibrated conversion uses per-expert input maxima for both
projections and a four-start least-squares signed INT4 fit. It retains the
RedRoman packing order and stores BF16 reciprocal smoothing factors with the
weights. See [CALIBRATION.md](CALIBRATION.md) in the source tree for details.
