/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "kde_inference/plugin_c_abi.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace
{

KdeInferStatus makeOk() noexcept
{
    KdeInferStatus st{};
    st.code = KDE_INFER_OK;
    return st;
}

KdeInferStatus makeErr(KdeInferErrorCode code, const char *msg) noexcept
{
    KdeInferStatus st{};
    st.code = code;
    if (msg) {
        std::snprintf(st.err_buf, sizeof(st.err_buf), "%s", msg);
    }
    return st;
}

KdeInferStatus makeErr(KdeInferErrorCode code, const std::string &msg) noexcept
{
    return makeErr(code, msg.c_str());
}

std::size_t cElementByteSize(KdeInferElementType t) noexcept
{
    switch (t) {
    case KDE_INFER_ELEMENT_F32: return sizeof(float);
    case KDE_INFER_ELEMENT_I64: return sizeof(int64_t);
    case KDE_INFER_ELEMENT_BOOL: return sizeof(uint8_t);
    case KDE_INFER_ELEMENT_F16: return sizeof(uint16_t);
    case KDE_INFER_ELEMENT_BF16: return sizeof(uint16_t);
    case KDE_INFER_ELEMENT_I32: return sizeof(int32_t);
    case KDE_INFER_ELEMENT_I16: return sizeof(int16_t);
    case KDE_INFER_ELEMENT_I8: return sizeof(int8_t);
    case KDE_INFER_ELEMENT_U8: return sizeof(uint8_t);
    }
    return 1;
}

bool tryFromOrtType(ONNXTensorElementDataType t, KdeInferElementType &out) noexcept
{
    switch (t) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: out = KDE_INFER_ELEMENT_F32; return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: out = KDE_INFER_ELEMENT_F16; return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: out = KDE_INFER_ELEMENT_BF16; return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: out = KDE_INFER_ELEMENT_I64; return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: out = KDE_INFER_ELEMENT_I32; return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: out = KDE_INFER_ELEMENT_I16; return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: out = KDE_INFER_ELEMENT_I8; return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: out = KDE_INFER_ELEMENT_U8; return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: out = KDE_INFER_ELEMENT_BOOL; return true;
    default: return false;
    }
}

KdeInferElementType fromOrtTypeSpec(ONNXTensorElementDataType t) noexcept
{
    KdeInferElementType mapped = KDE_INFER_ELEMENT_F32;
    if (tryFromOrtType(t, mapped)) {
        return mapped;
    }
    return KDE_INFER_ELEMENT_F32;
}

ONNXTensorElementDataType toOrtType(KdeInferElementType t)
{
    switch (t) {
    case KDE_INFER_ELEMENT_F32: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    case KDE_INFER_ELEMENT_F16: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    case KDE_INFER_ELEMENT_BF16: return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    case KDE_INFER_ELEMENT_I64: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    case KDE_INFER_ELEMENT_I32: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    case KDE_INFER_ELEMENT_I16: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
    case KDE_INFER_ELEMENT_I8: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    case KDE_INFER_ELEMENT_U8: return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    case KDE_INFER_ELEMENT_BOOL: return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    }
    throw std::invalid_argument("Unsupported input KdeInferElementType");
}

/* rank == 0 denotes a 0D scalar tensor (1 element). */
std::size_t computeElementCount(const KdeInferTensorView &v)
{
    if (v.rank > 0 && !v.shape) {
        throw std::invalid_argument("Input tensor has non-zero rank but null shape pointer");
    }
    std::size_t count = 1;
    for (std::size_t i = 0; i < v.rank; ++i) {
        if (v.shape[i] < 0) {
            throw std::invalid_argument("Negative dimension in concrete input tensor shape");
        }
        const auto du = static_cast<std::size_t>(v.shape[i]);
        if (du > 0 && count > std::numeric_limits<std::size_t>::max() / du) {
            throw std::overflow_error("Input tensor element count overflow");
        }
        count *= du;
    }
    return count;
}

bool hasProvider(const std::vector<std::string> &providers, const char *name)
{
    return std::find(providers.begin(), providers.end(), name) != providers.end();
}

bool hasWebGpuProvider(const std::vector<std::string> &providers)
{
    return hasProvider(providers, "WebGpuExecutionProvider") ||
           hasProvider(providers, "WebGPUExecutionProvider");
}

struct OwnedSpec {
    std::string name;
    KdeInferElementType type = KDE_INFER_ELEMENT_F32;
    std::vector<int64_t> shape;
};

struct OwnedOutput {
    std::string name;
    KdeInferElementType type = KDE_INFER_ELEMENT_F32;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

OwnedOutput copyFromOrt(const std::string &name, const Ort::Value &val)
{
    auto ti = val.GetTensorTypeAndShapeInfo();
    OwnedOutput out;
    out.name = name;
    out.shape = ti.GetShape();
    const std::size_t n = ti.GetElementCount();
    const auto et = ti.GetElementType();

    if (!tryFromOrtType(et, out.type)) {
        throw std::runtime_error("Unsupported ONNX Runtime output element type: " +
                                 std::to_string(static_cast<int>(et)));
    }
    const std::size_t elemSize = cElementByteSize(out.type);
    if (n > std::numeric_limits<std::size_t>::max() / elemSize) {
        throw std::overflow_error("ONNX Runtime output tensor byte size overflow");
    }
    const std::size_t byteSize = n * elemSize;
    out.bytes.resize(byteSize);
    if (byteSize > 0) {
        std::memcpy(out.bytes.data(), val.GetTensorRawData(), byteSize);
    }
    return out;
}

void freeOutputViews(KdeInferTensorView *views, std::size_t count) noexcept
{
    if (!views) return;
    for (std::size_t i = 0; i < count; ++i) {
        std::free(const_cast<char *>(views[i].name));
        std::free(const_cast<int64_t *>(views[i].shape));
        std::free(const_cast<void *>(views[i].data));
    }
    std::free(views);
}

KdeInferStatus materializeOutputs(const std::vector<OwnedOutput> &owned,
                                  KdeInferTensorView **out_outputs,
                                  std::size_t *out_count) noexcept
{
    *out_outputs = nullptr;
    *out_count = 0;
    if (owned.empty()) {
        return makeOk();
    }

    auto *views = static_cast<KdeInferTensorView *>(std::calloc(owned.size(), sizeof(KdeInferTensorView)));
    if (!views) {
        return makeErr(KDE_INFER_ERR_OUT_OF_MEMORY, "Failed to allocate output tensor views");
    }

    for (std::size_t i = 0; i < owned.size(); ++i) {
        const auto &o = owned[i];
        char *nameBuf = static_cast<char *>(std::malloc(o.name.size() + 1));
        if (!nameBuf) {
            freeOutputViews(views, owned.size());
            return makeErr(KDE_INFER_ERR_OUT_OF_MEMORY, "Failed to allocate output tensor name");
        }
        std::memcpy(nameBuf, o.name.c_str(), o.name.size() + 1);

        int64_t *shapeBuf = nullptr;
        if (!o.shape.empty()) {
            shapeBuf = static_cast<int64_t *>(std::malloc(o.shape.size() * sizeof(int64_t)));
            if (!shapeBuf) {
                std::free(nameBuf);
                freeOutputViews(views, owned.size());
                return makeErr(KDE_INFER_ERR_OUT_OF_MEMORY, "Failed to allocate output tensor shape");
            }
            std::memcpy(shapeBuf, o.shape.data(), o.shape.size() * sizeof(int64_t));
        }

        void *dataBuf = nullptr;
        if (!o.bytes.empty()) {
            dataBuf = std::malloc(o.bytes.size());
            if (!dataBuf) {
                std::free(nameBuf);
                std::free(shapeBuf);
                freeOutputViews(views, owned.size());
                return makeErr(KDE_INFER_ERR_OUT_OF_MEMORY, "Failed to allocate output tensor data");
            }
            std::memcpy(dataBuf, o.bytes.data(), o.bytes.size());
        }

        views[i].name = nameBuf;
        views[i].type = o.type;
        views[i].shape = shapeBuf;
        views[i].rank = o.shape.size();
        views[i].data = dataBuf;
        views[i].byte_size = o.bytes.size();
    }

    *out_outputs = views;
    *out_count = owned.size();
    return makeOk();
}

} // namespace

struct KdeInferBackendHandle {
    Ort::Env env;
    std::vector<std::string> providers;

    KdeInferBackendHandle()
        : env(ORT_LOGGING_LEVEL_WARNING, "kde-inference")
        , providers(Ort::GetAvailableProviders())
    {
    }
};

struct KdeInferSessionHandle {
    std::unique_ptr<Ort::Session> session;
    KdeInferDeviceKind deviceKind = KDE_INFER_DEVICE_CPU;
    std::string providerLabel;
    std::string deviceLabel;
    double compileSeconds = 0.0;
    std::vector<OwnedSpec> inputSpecsOwned;
    std::vector<OwnedSpec> outputSpecsOwned;
    std::vector<KdeInferTensorSpec> inputSpecsC;
    std::vector<KdeInferTensorSpec> outputSpecsC;

    void buildCSpecs()
    {
        inputSpecsC.clear();
        inputSpecsC.reserve(inputSpecsOwned.size());
        for (const auto &s : inputSpecsOwned) {
            inputSpecsC.push_back(KdeInferTensorSpec{
                s.name.c_str(),
                s.type,
                s.shape.empty() ? nullptr : s.shape.data(),
                s.shape.size(),
            });
        }
        outputSpecsC.clear();
        outputSpecsC.reserve(outputSpecsOwned.size());
        for (const auto &s : outputSpecsOwned) {
            outputSpecsC.push_back(KdeInferTensorSpec{
                s.name.c_str(),
                s.type,
                s.shape.empty() ? nullptr : s.shape.data(),
                s.shape.size(),
            });
        }
    }
};

namespace
{

KdeInferStatus ortCreateBackend(KdeInferBackendHandle **out_backend) noexcept
{
    if (!out_backend) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, "out_backend must not be null");
    }
    *out_backend = nullptr;
    try {
        *out_backend = new KdeInferBackendHandle();
        return makeOk();
    } catch (const std::bad_alloc &e) {
        return makeErr(KDE_INFER_ERR_OUT_OF_MEMORY, e.what());
    } catch (const std::exception &e) {
        return makeErr(KDE_INFER_ERR_RUNTIME, e.what());
    } catch (...) {
        return makeErr(KDE_INFER_ERR_INTERNAL, "Unknown C++ exception in ONNX Runtime create_backend");
    }
}

void ortDestroyBackend(KdeInferBackendHandle *backend) noexcept
{
    try {
        delete backend;
    } catch (...) {
    }
}

int ortSupportsExtension(const KdeInferBackendHandle * /*backend*/, const char *ext) noexcept
{
    if (!ext) return 0;
    return (std::strcmp(ext, ".onnx") == 0) ? 1 : 0;
}

KdeInferStatus ortListDevices(const KdeInferBackendHandle *backend,
                              KdeInferDeviceList *out_list) noexcept
{
    if (!backend || !out_list) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, "backend and out_list must not be null");
    }
    if (out_list->struct_size != 0 && out_list->struct_size < sizeof(KdeInferDeviceList)) {
        return makeErr(KDE_INFER_ERR_ABI_MISMATCH, "KdeInferDeviceList::struct_size too small");
    }
    try {
        std::memset(out_list, 0, sizeof(*out_list));
        out_list->struct_size = sizeof(KdeInferDeviceList);

        for (const auto &p : backend->providers) {
            if (out_list->provider_count < KDE_INFER_MAX_PROVIDERS) {
                std::snprintf(out_list->providers[out_list->provider_count],
                              KDE_INFER_MAX_NAME_LEN, "%s", p.c_str());
                out_list->provider_count++;
            }
        }

        auto addDev = [&](KdeInferDeviceKind dk) {
            if (out_list->device_count < KDE_INFER_MAX_DEVICES) {
                out_list->devices[out_list->device_count++] = dk;
            }
        };

        if (hasProvider(backend->providers, "OpenVINOExecutionProvider")) {
            addDev(KDE_INFER_DEVICE_NPU);
        }
        if (hasProvider(backend->providers, "CUDAExecutionProvider") ||
            hasProvider(backend->providers, "MIGraphXExecutionProvider") ||
            hasProvider(backend->providers, "ROCMExecutionProvider") ||
            hasWebGpuProvider(backend->providers) ||
            hasProvider(backend->providers, "OpenVINOExecutionProvider")) {
            addDev(KDE_INFER_DEVICE_GPU);
        }
        addDev(KDE_INFER_DEVICE_CPU);
        return makeOk();
    } catch (const std::exception &e) {
        return makeErr(KDE_INFER_ERR_RUNTIME, e.what());
    } catch (...) {
        return makeErr(KDE_INFER_ERR_INTERNAL, "Unknown C++ exception in ONNX Runtime list_devices");
    }
}

KdeInferStatus ortCreateSession(KdeInferBackendHandle *backend,
                                const char *model_path,
                                const KdeInferSessionOptions *options,
                                KdeInferSessionHandle **out_session) noexcept
{
    if (!backend || !model_path || !*model_path || !out_session) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, "backend, model_path, and out_session must be valid");
    }
    *out_session = nullptr;

    KdeInferSessionOptions eff{};
    eff.struct_size = sizeof(KdeInferSessionOptions);
    eff.device_preference = KDE_INFER_DEVICE_AUTO;
    if (options) {
        if (options->struct_size < sizeof(KdeInferSessionOptions)) {
            return makeErr(KDE_INFER_ERR_ABI_MISMATCH, "KdeInferSessionOptions::struct_size too small");
        }
        eff = *options;
    }

    try {
        const fs::path path(model_path);
        std::error_code ec;
        if (!fs::exists(path, ec) || ec) {
            return makeErr(KDE_INFER_ERR_NOT_FOUND, std::string("Model file not found: ") + model_path);
        }

        const auto t0 = std::chrono::steady_clock::now();

        Ort::SessionOptions so;
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        // Disable unbounded CPU memory arena growth (prevents multi-GB RSS retention in long-lived daemons).
        so.DisableCpuMemArena();
        so.SetIntraOpNumThreads(eff.intra_op_threads > 0 ? eff.intra_op_threads : 4);

        KdeInferDeviceKind deviceKind = KDE_INFER_DEVICE_CPU;
        std::string providerLabel = "CPU";

        // Attach accelerated Execution Providers automatically when compiled into the system ORT build.
        if (eff.device_preference != KDE_INFER_DEVICE_CPU) {
            if (eff.device_preference == KDE_INFER_DEVICE_NPU &&
                hasProvider(backend->providers, "OpenVINOExecutionProvider")) {
                try {
                    so.AppendExecutionProvider("OpenVINO", {{"device_type", "NPU"}});
                    deviceKind = KDE_INFER_DEVICE_NPU;
                    providerLabel = "OpenVINO-NPU";
                } catch (const std::exception &e) {
                    std::cerr << "[kde-inference][ort] OpenVINO-NPU EP init failed: " << e.what() << "\n";
                }
            } else if (eff.device_preference == KDE_INFER_DEVICE_GPU ||
                       eff.device_preference == KDE_INFER_DEVICE_AUTO) {
                if (deviceKind == KDE_INFER_DEVICE_CPU &&
                    hasProvider(backend->providers, "CUDAExecutionProvider")) {
                    try {
                        OrtCUDAProviderOptions cudaOpts{};
                        so.AppendExecutionProvider_CUDA(cudaOpts);
                        deviceKind = KDE_INFER_DEVICE_GPU;
                        providerLabel = "CUDA";
                    } catch (const std::exception &e) {
                        std::cerr << "[kde-inference][ort] CUDA EP init failed: " << e.what() << "\n";
                    }
                }
                if (deviceKind == KDE_INFER_DEVICE_CPU &&
                    hasProvider(backend->providers, "MIGraphXExecutionProvider")) {
                    try {
                        OrtMIGraphXProviderOptions migxOpts{};
                        so.AppendExecutionProvider_MIGraphX(migxOpts);
                        deviceKind = KDE_INFER_DEVICE_GPU;
                        providerLabel = "MIGraphX";
                    } catch (const std::exception &e) {
                        std::cerr << "[kde-inference][ort] MIGraphX EP init failed: " << e.what() << "\n";
                    }
                }
                if (deviceKind == KDE_INFER_DEVICE_CPU &&
                    hasProvider(backend->providers, "ROCMExecutionProvider")) {
                    try {
                        OrtROCMProviderOptions rocmOpts{};
                        so.AppendExecutionProvider_ROCM(rocmOpts);
                        deviceKind = KDE_INFER_DEVICE_GPU;
                        providerLabel = "ROCm";
                    } catch (const std::exception &e) {
                        std::cerr << "[kde-inference][ort] ROCm EP init failed: " << e.what() << "\n";
                    }
                }
                // Passive hook for custom ORT builds compiled with Dawn/WebGPU support.
                if (deviceKind == KDE_INFER_DEVICE_CPU && hasWebGpuProvider(backend->providers)) {
                    try {
                        so.AppendExecutionProvider("WebGPU", {});
                        deviceKind = KDE_INFER_DEVICE_GPU;
                        providerLabel = "WebGPU";
                    } catch (const std::exception &e) {
                        std::cerr << "[kde-inference][ort] WebGPU EP init failed: " << e.what() << "\n";
                    }
                }
                if (deviceKind == KDE_INFER_DEVICE_CPU &&
                    hasProvider(backend->providers, "OpenVINOExecutionProvider")) {
                    try {
                        so.AppendExecutionProvider("OpenVINO", {{"device_type", "GPU"}});
                        deviceKind = KDE_INFER_DEVICE_GPU;
                        providerLabel = "OpenVINO-GPU";
                    } catch (const std::exception &e) {
                        std::cerr << "[kde-inference][ort] OpenVINO-GPU EP init failed: " << e.what() << "\n";
                    }
                }
            }
        }

        if (deviceKind == KDE_INFER_DEVICE_CPU &&
            hasProvider(backend->providers, "XnnpackExecutionProvider")) {
            try {
                so.AppendExecutionProvider("XNNPACK", {});
                providerLabel = "XNNPACK";
            } catch (const std::exception &e) {
                std::cerr << "[kde-inference][ort] XNNPACK EP init failed: " << e.what() << "\n";
            }
        }

        std::unique_ptr<Ort::Session> ortSess;
        try {
            ortSess = std::make_unique<Ort::Session>(backend->env, path.c_str(), so);
        } catch (const std::exception &e) {
            if (deviceKind == KDE_INFER_DEVICE_CPU) {
                throw;
            }
            std::cerr << "[kde-inference][ort] Accelerated EP '" << providerLabel
                      << "' failed for " << path.filename().string()
                      << " (" << e.what() << "); falling back to CPU\n";
            Ort::SessionOptions cpuOpts;
            cpuOpts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            cpuOpts.DisableCpuMemArena();
            cpuOpts.SetIntraOpNumThreads(eff.intra_op_threads > 0 ? eff.intra_op_threads : 4);
            ortSess = std::make_unique<Ort::Session>(backend->env, path.c_str(), cpuOpts);
            deviceKind = KDE_INFER_DEVICE_CPU;
            providerLabel = "CPU";
        }

        auto *sess = new KdeInferSessionHandle();
        try {
            sess->session = std::move(ortSess);
            sess->deviceKind = deviceKind;
            sess->providerLabel = providerLabel;
            sess->deviceLabel = "onnxruntime:" + providerLabel;
            sess->compileSeconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            Ort::AllocatorWithDefaultOptions alloc;
            const std::size_t nIn = sess->session->GetInputCount();
            for (std::size_t i = 0; i < nIn; ++i) {
                auto namePtr = sess->session->GetInputNameAllocated(i, alloc);
                auto typeInfo = sess->session->GetInputTypeInfo(i);
                auto ti = typeInfo.GetTensorTypeAndShapeInfo();
                sess->inputSpecsOwned.push_back(OwnedSpec{
                    namePtr.get(),
                    fromOrtTypeSpec(ti.GetElementType()),
                    ti.GetShape(),
                });
            }
            const std::size_t nOut = sess->session->GetOutputCount();
            for (std::size_t i = 0; i < nOut; ++i) {
                auto namePtr = sess->session->GetOutputNameAllocated(i, alloc);
                auto typeInfo = sess->session->GetOutputTypeInfo(i);
                auto ti = typeInfo.GetTensorTypeAndShapeInfo();
                sess->outputSpecsOwned.push_back(OwnedSpec{
                    namePtr.get(),
                    fromOrtTypeSpec(ti.GetElementType()),
                    ti.GetShape(),
                });
            }
            sess->buildCSpecs();
        } catch (...) {
            delete sess;
            throw;
        }

        *out_session = sess;
        return makeOk();
    } catch (const std::bad_alloc &e) {
        return makeErr(KDE_INFER_ERR_OUT_OF_MEMORY, e.what());
    } catch (const std::invalid_argument &e) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, e.what());
    } catch (const std::exception &e) {
        return makeErr(KDE_INFER_ERR_RUNTIME, e.what());
    } catch (...) {
        return makeErr(KDE_INFER_ERR_INTERNAL, "Unknown C++ exception in ONNX Runtime create_session");
    }
}

void ortDestroySession(KdeInferSessionHandle *session) noexcept
{
    try {
        delete session;
    } catch (...) {
    }
}

KdeInferStatus ortGetSessionInfo(const KdeInferSessionHandle *session,
                                 KdeInferSessionInfo *out_info) noexcept
{
    if (!session || !out_info) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, "session and out_info must not be null");
    }
    if (out_info->struct_size != 0 && out_info->struct_size < sizeof(KdeInferSessionInfo)) {
        return makeErr(KDE_INFER_ERR_ABI_MISMATCH, "KdeInferSessionInfo::struct_size too small");
    }
    out_info->struct_size = sizeof(KdeInferSessionInfo);
    out_info->active_device = session->deviceKind;
    out_info->active_device_label = session->deviceLabel.c_str();
    out_info->compile_seconds = session->compileSeconds;
    out_info->inputs = session->inputSpecsC.empty() ? nullptr : session->inputSpecsC.data();
    out_info->input_count = session->inputSpecsC.size();
    out_info->outputs = session->outputSpecsC.empty() ? nullptr : session->outputSpecsC.data();
    out_info->output_count = session->outputSpecsC.size();
    return makeOk();
}

KdeInferStatus ortRunSession(KdeInferSessionHandle *session,
                             const KdeInferTensorView *inputs,
                             std::size_t input_count,
                             const char *const *output_names,
                             std::size_t output_name_count,
                             KdeInferTensorView **out_outputs,
                             std::size_t *out_output_count) noexcept
{
    if (!session || !out_outputs || !out_output_count) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, "session, out_outputs, and out_output_count must be valid");
    }
    if (input_count > 0 && !inputs) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, "inputs must not be null when input_count > 0");
    }
    if (output_name_count > 0 && !output_names) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, "output_names must not be null when output_name_count > 0");
    }
    *out_outputs = nullptr;
    *out_output_count = 0;

    try {
        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<const char *> inNames;
        std::vector<Ort::Value> inVals;
        inNames.reserve(input_count);
        inVals.reserve(input_count);

        for (std::size_t i = 0; i < input_count; ++i) {
            const auto &in = inputs[i];
            const std::size_t elemCount = computeElementCount(in);
            const std::size_t elemSize = cElementByteSize(in.type);
            if (elemCount > std::numeric_limits<std::size_t>::max() / elemSize) {
                return makeErr(KDE_INFER_ERR_INVALID_ARG, "Input tensor byte size overflow");
            }
            const std::size_t needBytes = elemCount * elemSize;
            if (in.byte_size < needBytes) {
                return makeErr(KDE_INFER_ERR_INVALID_ARG, "Input tensor byte buffer smaller than shape requires");
            }
            if (needBytes > 0 && !in.data) {
                return makeErr(KDE_INFER_ERR_INVALID_ARG, "Input tensor data pointer is null");
            }

            const char *resolvedName = (!in.name || !*in.name)
                ? (i < session->inputSpecsOwned.size() ? session->inputSpecsOwned[i].name.c_str() : "")
                : in.name;
            inNames.push_back(resolvedName);

            inVals.push_back(Ort::Value::CreateTensor(
                memInfo,
                const_cast<void *>(in.data),
                needBytes,
                in.rank > 0 ? in.shape : nullptr,
                in.rank,
                toOrtType(in.type)));
        }

        std::vector<const char *> outNames;
        if (output_name_count == 0) {
            outNames.reserve(session->outputSpecsOwned.size());
            for (const auto &o : session->outputSpecsOwned) outNames.push_back(o.name.c_str());
        } else {
            outNames.reserve(output_name_count);
            for (std::size_t i = 0; i < output_name_count; ++i) {
                if (!output_names[i] || !*output_names[i]) {
                    return makeErr(KDE_INFER_ERR_INVALID_ARG, "Output name entry must not be null or empty");
                }
                outNames.push_back(output_names[i]);
            }
        }

        auto outVals = session->session->Run(Ort::RunOptions{nullptr},
                                             inNames.data(), inVals.data(), inVals.size(),
                                             outNames.data(), outNames.size());

        std::vector<OwnedOutput> results;
        results.reserve(outVals.size());
        for (std::size_t i = 0; i < outVals.size(); ++i) {
            results.push_back(copyFromOrt(outNames[i], outVals[i]));
        }

        return materializeOutputs(results, out_outputs, out_output_count);
    } catch (const std::bad_alloc &e) {
        return makeErr(KDE_INFER_ERR_OUT_OF_MEMORY, e.what());
    } catch (const std::invalid_argument &e) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, e.what());
    } catch (const std::exception &e) {
        return makeErr(KDE_INFER_ERR_RUNTIME, e.what());
    } catch (...) {
        return makeErr(KDE_INFER_ERR_INTERNAL, "Unknown C++ exception in ONNX Runtime run_session");
    }
}

void ortFreeOutputs(KdeInferSessionHandle * /*session*/,
                    KdeInferTensorView *outputs,
                    std::size_t output_count) noexcept
{
    freeOutputViews(outputs, output_count);
}

const KdeInferencePluginVTable kOrtVTable = {
    KDE_INFERENCE_PLUGIN_ABI_VERSION,
    sizeof(KdeInferencePluginVTable),
    "onnxruntime",
    "ONNX Runtime (CUDA/ROCm/MIGraphX/XNNPACK/CPU)",
    70,
    &ortCreateBackend,
    &ortDestroyBackend,
    &ortSupportsExtension,
    &ortListDevices,
    &ortCreateSession,
    &ortDestroySession,
    &ortGetSessionInfo,
    &ortRunSession,
    &ortFreeOutputs,
};

} // namespace

extern "C" KDE_INFER_PLUGIN_EXPORT const KdeInferencePluginVTable *kde_inference_plugin_v1_entry(void)
{
    return &kOrtVTable;
}
