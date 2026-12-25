# QUICK_START — onnxruntime-mars

> 根目录 README「编译/验证/运行」三节只留可复制代码块；详细步骤与注意事项
> 统一在此。环境口径见 [ENV.md](ENV.md)；构建期踩坑全清单见根目录
> AGENTS.md §5（15 条，ORT 专用 nvcc shim + CUDA→hc 链接重定向为核心）。

## 1. 编译（离线真机，cu-bridge 链）

前置：CUDA 兼容层目录（`$CUDA_HOME`，含 bin/nvcc、include/、lib64/）+
ORT 专用 nvcc shim（`$ORT_SHIM/bin/nvcc`，职责见 AGENTS §4.3）+
`$ORT_SHIM/lib64/` 桩（libcudadevrt.so + CUDA→hc 链接重定向脚本）+
离线第三方（pybind11 v2.6.2 镜像、abseil-cpp 20211102.0 zip）。

```bash
source <env.sh>   # AGENTS §4.2 完整 export 块（HPCC_PATH/CUDA_HOME/
                   # CPLUS_INCLUDE_PATH 12 目录/ORT_PYBIND11_LOCAL/
                   # ORT_ABSEIL_LOCAL_ZIP/ORT_MARS_LOCAL_VERSION/CUDACXX）
python tools/ci_build/build.py --build_dir build --config Release --parallel 16 \
  --cmake_generator Ninja --use_cuda --cuda_home $CUDA_HOME --cudnn_home $CUDA_HOME \
  --skip_tests --build_wheel \
  --cmake_extra_defines CMAKE_CUDA_COMPILER=$ORT_SHIM/bin/nvcc \
    CMAKE_CUDA_ARCHITECTURES=80 CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
    CUDAToolkit_ROOT=$CUDA_HOME CUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME \
    onnxruntime_USE_MPI=OFF onnxruntime_BUILD_UNIT_TESTS=OFF \
    onnxruntime_BUILD_SHARED_LIB=OFF
# 产物：build/Release/dist/onnxruntime_gpu-1.12.0+onnxruntime1.12.0.hpcc3.10.2.6-*.whl
pip install --no-index --find-links <wheelhouse> build/Release/dist/onnxruntime_gpu-*.whl
```

C++ 消费者（custom.op 示例）：另以 `-Donnxruntime_BUILD_SHARED_LIB=ON` 配置
构建 `libonnxruntime.so`（对象文件同为 -fPIC，仅重链接，增量秒级）；示例
`samples/hpcc_ep/custom_op/Makefile` 以 `ORT_SRC/ORT_BUILD` 变量定位。

资源提示：1100+ 目标、CUDA EP 43+ .cu 为主要耗时面（htcc 单文件显著慢于
nvcc）；全量构建数小时量级，detached + 日志轮询；ninja 增量支持断点续建。

## 2. 验证（功能测试闭环）

一键 runner（GPU1 + flock + HPCC_PATH 自动 export + 报告落盘 /tmp）：

```bash
bash mars/tests/run_all.sh
```

六步：t01 env 探针 → t02 EP 契约 → t03 provider options → t04 e2e 对拍 →
t05 核心 API → t06 custom.op。退出码 0 = ALL PASS；报告含 SUMLINE 汇总。
单步直跑：`python mars/tests/t02_ep_contract.py` 等（依赖 common.py）。

既有 e2e 全尺寸模型结论（se_resnet50/vgg16/yolov5s/m/yolox_s/unet/bert，
CPU vs HPCC 对拍 + FPS）见 AGENTS §6。

## 3. 运行（使用）

```python
import onnxruntime as ort
sess = ort.InferenceSession("model.onnx",
                            providers=["HPCCExecutionProvider"],
                            provider_options=[{"device_id": 0}])
out = sess.run(None, {"input": x})
```

C/C++：`OrtSessionOptionsAppendExecutionProvider_HPCC` +
`OrtHPCCProviderOptions`（示例 `samples/hpcc_ep/custom_op/`）。
