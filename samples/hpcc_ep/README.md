# HPCC Execution Provider Samples

Samples for the HPCC execution provider contract surface:

| File | Purpose |
|---|---|
| `../gen_test_add.py` | Generates the `test_add` verification model (manual reference model) |
| `../hpcc_contract_test.py` | Contract smoke test: provider listing, CPU vs HPCC numeric agreement, provider options, IOBinding, dynamic batch, multi-thread, stderr gate |
| `../e2e_models.py` | End-to-end runs of standard ONNX models on CPU vs HPCC EP with numeric comparison and throughput |
| `../quant_gate.py` | Quantization gating: INT8 QDQ / QLinearConv, FP16, BF16 (best-effort); INT4/FP8/FP4 gated out |
| `custom_op/` | Custom operator sample: `custom.op` domain registration via the C++ API |

## Running

All Python samples run with the environment's Python (the one where the
onnxruntime wheel is installed):

```bash
python ../gen_test_add.py            # once, creates test_add.onnx + data
python ../hpcc_contract_test.py      # contract smoke test
python ../e2e_models.py              # e2e (models from a local ONNX model directory)
python ../quant_gate.py              # quantization gating
```

Custom operator sample:

```bash
python custom_op/gen_custom_op_model.py
# The demo links libonnxruntime.so: build it first with
# -Donnxruntime_BUILD_SHARED_LIB=ON (link-only incremental rebuild;
# objects are already compiled with -fPIC).
ORT_SRC=<source root> ORT_BUILD=<build/Release> make -C custom_op
LD_LIBRARY_PATH=<build/Release>:/opt/hpcc/lib64:/opt/hpcc/lib \
  ./custom_op/custom_op_demo model_custom_addscalar.onnx
```

## Notes

- Provider name: `HPCCExecutionProvider` (Python `providers=[...]`, C++
  `SessionOptions::AppendExecutionProvider_HPCC`, C API
  `OrtSessionOptionsAppendExecutionProvider_HPCC`).
- Provider options: `device_id`, `gpu_mem_limit`, `arena_extend_strategy`,
  `do_copy_in_default_stream`, `has_user_compute_stream`/`user_compute_stream`,
  `default_memory_arena_cfg` (plus reserved contract fields; see AGENTS.md).
- Custom operator domain must be `custom.op`.
- The HPCC execution provider shares the CUDA-compatible execution provider
  implementation; graph-compilation level options are reserved (no-op) in this
  build — see AGENTS.md §7 (known limitations).