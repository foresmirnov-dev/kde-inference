/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "kde_inference/backend_plugin.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace KdeInference
{

namespace
{

float fp16ToFloat32(uint16_t h) noexcept
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal half-float
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

ElementType fromOrtType(ONNXTensorElementDataType t)
{
    if (t == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || t == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
        return ElementType::Int64;
    }
    if (t == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL || t == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
        return ElementType::Bool;
    }
    return ElementType::Float32;
}

class OrtSessionWrapper final : public Session
{
public:
    OrtSessionWrapper(Ort::Env &env,
                      const fs::path &modelPath,
                      const SessionOptions &options,
                      const std::vector<std::string> &availableProviders)
    {
        const auto t0 = std::chrono::steady_clock::now();

        Ort::SessionOptions so;
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        // Disable unbounded CPU memory arena growth (prevents multi-GB RSS retention in long-lived daemons).
        so.DisableCpuMemArena();
        so.SetIntraOpNumThreads(options.intraOpThreads > 0 ? options.intraOpThreads : 4);

        auto hasProvider = [&](const std::string &name) {
            return std::find(availableProviders.begin(), availableProviders.end(), name) != availableProviders.end();
        };

        m_deviceKind = DeviceKind::Cpu;
        m_providerLabel = "CPU";

        // Attach accelerated Execution Providers automatically when compiled into the distro's ORT build.
        // Note: CUDA, MIGraphX, and ROCM require their dedicated AppendExecutionProvider_* methods
        // (the generic string-keyed AppendExecutionProvider() does NOT support them).
        if (options.devicePreference != DeviceKind::Cpu) {
            if (options.devicePreference == DeviceKind::Npu && hasProvider("OpenVINOExecutionProvider")) {
                try {
                    so.AppendExecutionProvider("OpenVINO", {{"device_type", "NPU"}});
                    m_deviceKind = DeviceKind::Npu;
                    m_providerLabel = "OpenVINO-NPU";
                } catch (...) {}
            } else if (options.devicePreference == DeviceKind::Gpu || options.devicePreference == DeviceKind::Auto) {
                if (hasProvider("CUDAExecutionProvider")) {
                    try {
                        OrtCUDAProviderOptions cudaOpts{};
                        so.AppendExecutionProvider_CUDA(cudaOpts);
                        m_deviceKind = DeviceKind::Gpu;
                        m_providerLabel = "CUDA";
                    } catch (...) {}
                } else if (hasProvider("MIGraphXExecutionProvider")) {
                    try {
                        OrtMIGraphXProviderOptions migxOpts{};
                        so.AppendExecutionProvider_MIGraphX(migxOpts);
                        m_deviceKind = DeviceKind::Gpu;
                        m_providerLabel = "MIGraphX";
                    } catch (...) {}
                } else if (hasProvider("ROCMExecutionProvider")) {
                    try {
                        OrtROCMProviderOptions rocmOpts{};
                        so.AppendExecutionProvider_ROCM(rocmOpts);
                        m_deviceKind = DeviceKind::Gpu;
                        m_providerLabel = "ROCm";
                    } catch (...) {}
                } else if (hasProvider("OpenVINOExecutionProvider")) {
                    try {
                        so.AppendExecutionProvider("OpenVINO", {{"device_type", "GPU"}});
                        m_deviceKind = DeviceKind::Gpu;
                        m_providerLabel = "OpenVINO-GPU";
                    } catch (...) {}
                }
            }
        }
        if (m_deviceKind == DeviceKind::Cpu && hasProvider("XnnpackExecutionProvider")) {
            try {
                so.AppendExecutionProvider("XNNPACK", {});
                m_providerLabel = "XNNPACK";
            } catch (...) {}
        }

        try {
            m_session = std::make_unique<Ort::Session>(env, modelPath.c_str(), so);
        } catch (const std::exception &e) {
            if (m_deviceKind == DeviceKind::Cpu) {
                throw;
            }
            // Fall back cleanly to pure CPU Execution Provider if accelerated EP failed on this model.
            Ort::SessionOptions cpuOpts;
            cpuOpts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            cpuOpts.DisableCpuMemArena();
            cpuOpts.SetIntraOpNumThreads(options.intraOpThreads > 0 ? options.intraOpThreads : 4);
            m_session = std::make_unique<Ort::Session>(env, modelPath.c_str(), cpuOpts);
            m_deviceKind = DeviceKind::Cpu;
            m_providerLabel = "CPU";
        }
        m_compileSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        Ort::AllocatorWithDefaultOptions alloc;
        const std::size_t nIn = m_session->GetInputCount();
        for (std::size_t i = 0; i < nIn; ++i) {
            auto namePtr = m_session->GetInputNameAllocated(i, alloc);
            auto typeInfo = m_session->GetInputTypeInfo(i);
            auto ti = typeInfo.GetTensorTypeAndShapeInfo();
            m_inputs.push_back(TensorSpec{
                namePtr.get(),
                fromOrtType(ti.GetElementType()),
                ti.GetShape(),
            });
        }
        const std::size_t nOut = m_session->GetOutputCount();
        for (std::size_t i = 0; i < nOut; ++i) {
            auto namePtr = m_session->GetOutputNameAllocated(i, alloc);
            auto typeInfo = m_session->GetOutputTypeInfo(i);
            auto ti = typeInfo.GetTensorTypeAndShapeInfo();
            m_outputs.push_back(TensorSpec{
                namePtr.get(),
                fromOrtType(ti.GetElementType()),
                ti.GetShape(),
            });
        }
    }

    std::string backendId() const override { return "onnxruntime"; }
    DeviceKind activeDevice() const override { return m_deviceKind; }
    std::string activeDeviceLabel() const override { return "onnxruntime:" + m_providerLabel; }
    double compileSeconds() const override { return m_compileSeconds; }
    std::vector<TensorSpec> inputs() const override { return m_inputs; }
    std::vector<TensorSpec> outputs() const override { return m_outputs; }

    std::vector<NamedTensor> run(const std::vector<NamedTensor> &inputs,
                                 const std::vector<std::string> &outputNames) override
    {
        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<const char *> inNames;
        std::vector<Ort::Value> inVals;
        inNames.reserve(inputs.size());
        inVals.reserve(inputs.size());

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto &[name, tensor] = inputs[i];
            const std::size_t needBytes = tensor.elementCount() * elementByteSize(tensor.type);
            if (tensor.bytes.size() < needBytes) {
                throw std::runtime_error("Input tensor byte buffer smaller than shape requires");
            }
            const char *resolvedName = name.empty()
                ? (i < m_inputs.size() ? m_inputs[i].name.c_str() : "")
                : name.c_str();
            inNames.push_back(resolvedName);

            switch (tensor.type) {
            case ElementType::Float32:
                inVals.push_back(Ort::Value::CreateTensor<float>(
                    memInfo, const_cast<float *>(tensor.floatData()),
                    tensor.elementCount(), tensor.shape.data(), tensor.shape.size()));
                break;
            case ElementType::Int64:
                inVals.push_back(Ort::Value::CreateTensor<int64_t>(
                    memInfo, const_cast<int64_t *>(tensor.int64Data()),
                    tensor.elementCount(), tensor.shape.data(), tensor.shape.size()));
                break;
            case ElementType::Bool:
                inVals.push_back(Ort::Value::CreateTensor<bool>(
                    memInfo, reinterpret_cast<bool *>(const_cast<uint8_t *>(tensor.boolData())),
                    tensor.elementCount(), tensor.shape.data(), tensor.shape.size()));
                break;
            }
        }

        std::vector<const char *> outNames;
        if (outputNames.empty()) {
            outNames.reserve(m_outputs.size());
            for (const auto &o : m_outputs) outNames.push_back(o.name.c_str());
        } else {
            outNames.reserve(outputNames.size());
            for (const auto &n : outputNames) outNames.push_back(n.c_str());
        }

        auto outVals = m_session->Run(Ort::RunOptions{nullptr},
                                      inNames.data(), inVals.data(), inVals.size(),
                                      outNames.data(), outNames.size());

        std::vector<NamedTensor> results;
        results.reserve(outVals.size());
        for (std::size_t i = 0; i < outVals.size(); ++i) {
            results.emplace_back(outNames[i], copyFromOrt(outVals[i]));
        }
        return results;
    }

private:
    static Tensor copyFromOrt(const Ort::Value &val)
    {
        auto ti = val.GetTensorTypeAndShapeInfo();
        Tensor t;
        t.shape = ti.GetShape();
        const std::size_t n = ti.GetElementCount();
        const auto et = ti.GetElementType();

        if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            t.type = ElementType::Float32;
            if (n > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
                throw std::overflow_error("ONNX Runtime output tensor byte size overflow");
            }
            t.bytes.resize(n * sizeof(float));
            std::memcpy(t.bytes.data(), val.GetTensorData<float>(), t.bytes.size());
        } else if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            t.type = ElementType::Float32;
            if (n > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
                throw std::overflow_error("ONNX Runtime FP16 output tensor byte size overflow");
            }
            t.bytes.resize(n * sizeof(float));
            const auto *src = reinterpret_cast<const uint16_t *>(val.GetTensorRawData());
            auto *dst = t.floatData();
            for (std::size_t i = 0; i < n; ++i) dst[i] = fp16ToFloat32(src[i]);
        } else if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            t.type = ElementType::Int64;
            t.bytes.resize(n * sizeof(int64_t));
            std::memcpy(t.bytes.data(), val.GetTensorData<int64_t>(), t.bytes.size());
        } else if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
            t.type = ElementType::Bool;
            t.bytes.resize(n);
            std::memcpy(t.bytes.data(), val.GetTensorData<bool>(), n);
        } else if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
            t.type = ElementType::Int64;
            t.bytes.resize(n * sizeof(int64_t));
            const auto *src = val.GetTensorData<int32_t>();
            auto *dst = t.int64Data();
            for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<int64_t>(src[i]);
        } else if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
            t.type = ElementType::Bool;
            t.bytes.resize(n);
            std::memcpy(t.bytes.data(), val.GetTensorData<uint8_t>(), n);
        } else {
            throw std::runtime_error("Unsupported ONNX Runtime output element type: " + std::to_string(static_cast<int>(et)));
        }
        return t;
    }

    std::unique_ptr<Ort::Session> m_session;
    DeviceKind m_deviceKind = DeviceKind::Cpu;
    std::string m_providerLabel;
    double m_compileSeconds = 0.0;
    std::vector<TensorSpec> m_inputs;
    std::vector<TensorSpec> m_outputs;
};

class OrtBackendPlugin final : public BackendPlugin
{
public:
    OrtBackendPlugin()
        : m_env(ORT_LOGGING_LEVEL_WARNING, "kde-inference")
        , m_providers(Ort::GetAvailableProviders())
    {
    }

    BackendInfo info() const override
    {
        BackendInfo bi;
        bi.id = "onnxruntime";
        bi.displayName = "ONNX Runtime (Cross-Vendor CUDA/ROCm/OpenVINO/CPU)";
        bi.priority = 70;
        bi.providers = m_providers;

        auto has = [&](const std::string &p) {
            return std::find(m_providers.begin(), m_providers.end(), p) != m_providers.end();
        };
        if (has("OpenVINOExecutionProvider")) bi.devices.push_back(DeviceKind::Npu);
        if (has("CUDAExecutionProvider") || has("MIGraphXExecutionProvider") ||
            has("ROCMExecutionProvider") || has("OpenVINOExecutionProvider")) {
            bi.devices.push_back(DeviceKind::Gpu);
        }
        bi.devices.push_back(DeviceKind::Cpu);
        return bi;
    }

    bool supportsExtension(const std::string &ext) const override
    {
        return ext == ".onnx";
    }

    std::unique_ptr<Session> loadModel(const fs::path &modelPath,
                                       const SessionOptions &options) override
    {
        return std::make_unique<OrtSessionWrapper>(m_env, modelPath, options, m_providers);
    }

private:
    Ort::Env m_env;
    std::vector<std::string> m_providers;
};

} // namespace

} // namespace KdeInference

extern "C" KdeInference::BackendPlugin *kde_inference_create_backend()
{
    return new KdeInference::OrtBackendPlugin();
}

extern "C" void kde_inference_destroy_backend(KdeInference::BackendPlugin *plugin)
{
    delete plugin;
}
