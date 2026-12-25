// Custom operator sample for the HPCC execution provider contract surface.
//
// Demonstrates the custom operator mechanism required by the inference manual:
//   - operator domain "custom.op"
//   - C++ registration through OrtSessionOptions (OrtCustomOpDomain API)
//
// The sample operator "CustomAddScalar" computes Y = X + scalar and runs on
// the CPU execution provider (no GPU kernel is registered for it); the session
// below also shows an HPCC-EP session for a standard model.
//
// Kernel code targets the ONNX Runtime 1.12 public C API (out-parameter style).
// Build: see Makefile (links against libonnxruntime.so).

#include <onnxruntime_cxx_api.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// ---------------------------------------------------------------- kernel ---
class AddScalarKernel {
 public:
  AddScalarKernel(const OrtApi* api, float scalar) : api_(api), scalar_(scalar) {}

  void Compute(OrtKernelContext* context) {
    const OrtValue* input = nullptr;
    if (api_->KernelContext_GetInput(context, 0, &input) != nullptr || input == nullptr) {
      return;
    }

    OrtTensorTypeAndShapeInfo* input_info = nullptr;
    if (api_->GetTensorTypeAndShape(input, &input_info) != nullptr) {
      return;
    }
    size_t dim_count = 0;
    int64_t dims[8];
    if (api_->GetDimensionsCount(input_info, &dim_count) != nullptr || dim_count > 8) {
      api_->ReleaseTensorTypeAndShapeInfo(input_info);
      return;
    }
    if (api_->GetDimensions(input_info, dims, dim_count) != nullptr) {
      api_->ReleaseTensorTypeAndShapeInfo(input_info);
      return;
    }
    api_->ReleaseTensorTypeAndShapeInfo(input_info);

    OrtValue* output = nullptr;
    if (api_->KernelContext_GetOutput(context, 0, dims, dim_count, &output) != nullptr) {
      return;
    }

    float* x = nullptr;
    if (api_->GetTensorMutableData(const_cast<OrtValue*>(input), reinterpret_cast<void**>(&x)) != nullptr) {
      return;
    }
    float* y = nullptr;
    if (api_->GetTensorMutableData(output, reinterpret_cast<void**>(&y)) != nullptr) {
      return;
    }

    OrtTensorTypeAndShapeInfo* output_info = nullptr;
    if (api_->GetTensorTypeAndShape(output, &output_info) == nullptr) {
      size_t count = 0;
      if (api_->GetTensorShapeElementCount(output_info, &count) == nullptr) {
        for (size_t i = 0; i < count; ++i) {
          y[i] = x[i] + scalar_;
        }
      }
      api_->ReleaseTensorTypeAndShapeInfo(output_info);
    }
  }

 private:
  const OrtApi* api_;
  float scalar_;
};

// ------------------------------------------------------------------- op ----
struct CustomAddScalarOp {
  static void* CreateKernel(const OrtCustomOp* op, const OrtApi* api,
                            const OrtKernelInfo* info) {
    float scalar = 1.0f;
    // Attribute lookup is optional; keep the default when absent.
    if (api->KernelInfoGetAttribute_float(info, "scalar", &scalar) != nullptr) {
      scalar = 1.0f;
    }
    return new AddScalarKernel(api, scalar);
  }

  static const char* GetName(const OrtCustomOp*) { return "CustomAddScalar"; }
  static const char* GetExecutionProviderType(const OrtCustomOp*) { return nullptr; }

  static ONNXTensorElementDataType GetInputType(const OrtCustomOp*, size_t) {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  static size_t GetInputTypeCount(const OrtCustomOp*) { return 1; }
  static ONNXTensorElementDataType GetOutputType(const OrtCustomOp*, size_t) {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  static size_t GetOutputTypeCount(const OrtCustomOp*) { return 1; }

  static void KernelCompute(void* kernel, OrtKernelContext* context) {
    static_cast<AddScalarKernel*>(kernel)->Compute(context);
  }
  static void KernelDestroy(void* kernel) { delete static_cast<AddScalarKernel*>(kernel); }

  static OrtCustomOpInputOutputCharacteristic GetInputCharacteristic(const OrtCustomOp*, size_t) {
    return INPUT_OUTPUT_REQUIRED;
  }
  static OrtCustomOpInputOutputCharacteristic GetOutputCharacteristic(const OrtCustomOp*, size_t) {
    return INPUT_OUTPUT_REQUIRED;
  }
};

OrtCustomOp g_custom_add_scalar_op = {
    ORT_API_VERSION,
    CustomAddScalarOp::CreateKernel,
    CustomAddScalarOp::GetName,
    CustomAddScalarOp::GetExecutionProviderType,
    CustomAddScalarOp::GetInputType,
    CustomAddScalarOp::GetInputTypeCount,
    CustomAddScalarOp::GetOutputType,
    CustomAddScalarOp::GetOutputTypeCount,
    CustomAddScalarOp::KernelCompute,
    CustomAddScalarOp::KernelDestroy,
    CustomAddScalarOp::GetInputCharacteristic,
    CustomAddScalarOp::GetOutputCharacteristic,
};

}  // namespace

// ---------------------------------------------------------------- entry -----
// Registers the "custom.op" domain onto the given session options.
extern "C" OrtStatus* SetupCustomAddScalarDomain(OrtSessionOptions* options) {
  const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if (api == nullptr) {
    return nullptr;
  }

  OrtCustomOpDomain* domain = nullptr;
  if (auto status = api->CreateCustomOpDomain("custom.op", &domain); status != nullptr) {
    return status;
  }
  if (auto status = api->CustomOpDomain_Add(domain, &g_custom_add_scalar_op);
      status != nullptr) {
    return status;
  }
  return api->AddCustomOpDomain(options, domain);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <model.onnx> [hpcc_model.onnx]\n", argv[0]);
    return 2;
  }

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "custom_op_demo");
  Ort::SessionOptions session_options;

  // Part 1: custom operator through the "custom.op" domain (CPU kernel).
  if (auto status = SetupCustomAddScalarDomain(session_options); status != nullptr) {
    std::fprintf(stderr, "failed to register custom.op domain\n");
    return 1;
  }

  try {
    Ort::Session session(env, argv[1], session_options);
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_names = session.GetInputNameAllocated(0, allocator);
    auto output_names = session.GetOutputNameAllocated(0, allocator);

    const int64_t shape[2] = {1, 8};
    std::vector<float> input_data(8);
    for (int i = 0; i < 8; ++i) input_data[i] = static_cast<float>(i);

    std::vector<Ort::Value> input_tensors;
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault),
        input_data.data(), input_data.size(), shape, 2));

    const char* input_name_ptrs[] = {input_names.get()};
    const char* output_name_ptrs[] = {output_names.get()};
    auto output_tensors = session.Run(Ort::RunOptions{nullptr},
                                      input_name_ptrs, input_tensors.data(), 1,
                                      output_name_ptrs, 1);
    const float* out = output_tensors[0].GetTensorData<float>();
    bool ok = std::fabs(out[0] - (input_data[0] + 1.0f)) < 1e-5f &&
              std::fabs(out[7] - (input_data[7] + 1.0f)) < 1e-5f;
    std::printf("[ %s ] CustomAddScalar via custom.op domain: out[0]=%f out[7]=%f\n",
                ok ? "PASS" : "FAIL", out[0], out[7]);
    if (!ok) return 1;
  } catch (const Ort::Exception& e) {
    std::fprintf(stderr, "custom op session failed: %s\n", e.what());
    return 1;
  }

  // Part 2 (optional): standard model on the HPCC execution provider.
  if (argc >= 3) {
    try {
      Ort::SessionOptions hpcc_options;
      OrtHPCCProviderOptions hpcc_provider_options;
      // Device selection honors ORT_HPCC_DEVICE_ID (test safety: shared GPU
      // machines may reserve specific devices; default remains 0).
      const char* dev_env = std::getenv("ORT_HPCC_DEVICE_ID");
      hpcc_provider_options.device_id = dev_env ? std::atoi(dev_env) : 0;
      hpcc_options.AppendExecutionProvider_HPCC(hpcc_provider_options);
      Ort::Session session(env, argv[2], hpcc_options);
      std::printf("[ PASS ] HPCC EP session created for %s\n", argv[2]);
    } catch (const Ort::Exception& e) {
      std::fprintf(stderr, "[ FAIL ] HPCC EP session failed: %s\n", e.what());
      return 1;
    }
  }

  std::printf("CUSTOM OP DEMO: ALL PASS\n");
  return 0;
}