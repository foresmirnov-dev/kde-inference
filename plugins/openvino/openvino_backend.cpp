/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "kde_inference/plugin_c_abi.h"

#include <openvino/openvino.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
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

void ensurePrivateDir(const fs::path &dir)
{
    std::error_code ec;
    fs::create_directories(dir, ec);
    ::chmod(dir.c_str(), 0700);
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

bool tryFromOvType(const ov::element::Type &t, KdeInferElementType &out) noexcept
{
    if (t == ov::element::f32) { out = KDE_INFER_ELEMENT_F32; return true; }
    if (t == ov::element::f16) { out = KDE_INFER_ELEMENT_F16; return true; }
    if (t == ov::element::bf16) { out = KDE_INFER_ELEMENT_BF16; return true; }
    if (t == ov::element::i64) { out = KDE_INFER_ELEMENT_I64; return true; }
    if (t == ov::element::i32) { out = KDE_INFER_ELEMENT_I32; return true; }
    if (t == ov::element::i16) { out = KDE_INFER_ELEMENT_I16; return true; }
    if (t == ov::element::i8) { out = KDE_INFER_ELEMENT_I8; return true; }
    if (t == ov::element::u8) { out = KDE_INFER_ELEMENT_U8; return true; }
    if (t == ov::element::boolean) { out = KDE_INFER_ELEMENT_BOOL; return true; }
    return false;
}

KdeInferElementType fromOvTypeSpec(const ov::element::Type &t) noexcept
{
    KdeInferElementType mapped = KDE_INFER_ELEMENT_F32;
    if (tryFromOvType(t, mapped)) {
        return mapped;
    }
    return KDE_INFER_ELEMENT_F32;
}

ov::element::Type toOvType(KdeInferElementType t)
{
    switch (t) {
    case KDE_INFER_ELEMENT_F32: return ov::element::f32;
    case KDE_INFER_ELEMENT_F16: return ov::element::f16;
    case KDE_INFER_ELEMENT_BF16: return ov::element::bf16;
    case KDE_INFER_ELEMENT_I64: return ov::element::i64;
    case KDE_INFER_ELEMENT_I32: return ov::element::i32;
    case KDE_INFER_ELEMENT_I16: return ov::element::i16;
    case KDE_INFER_ELEMENT_I8: return ov::element::i8;
    case KDE_INFER_ELEMENT_U8: return ov::element::u8;
    case KDE_INFER_ELEMENT_BOOL: return ov::element::boolean;
    }
    throw std::invalid_argument("Unsupported input KdeInferElementType");
}

std::vector<int64_t> fromPartialShape(const ov::PartialShape &ps)
{
    std::vector<int64_t> out;
    if (ps.rank().is_dynamic()) return out;
    out.reserve(static_cast<std::size_t>(ps.rank().get_length()));
    for (int64_t i = 0; i < ps.rank().get_length(); ++i) {
        out.push_back(ps[i].is_static() ? ps[i].get_length() : -1);
    }
    return out;
}

ov::Shape toOvShape(const int64_t *dims, std::size_t rank)
{
    ov::Shape s;
    s.reserve(rank);
    for (std::size_t i = 0; i < rank; ++i) {
        if (dims[i] < 0) {
            throw std::invalid_argument("Negative dimension in concrete input tensor shape");
        }
        s.push_back(static_cast<std::size_t>(dims[i]));
    }
    return s;
}

/* rank == 0 denotes a 0D scalar tensor (1 element). */
std::size_t computeRequiredBytes(const KdeInferTensorView &v)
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
    const std::size_t elemSize = cElementByteSize(v.type);
    if (count > std::numeric_limits<std::size_t>::max() / elemSize) {
        throw std::overflow_error("Input tensor byte size overflow");
    }
    return count * elemSize;
}

std::vector<int64_t> fromOvShape(const ov::Shape &s)
{
    std::vector<int64_t> out;
    out.reserve(s.size());
    for (std::size_t d : s) out.push_back(static_cast<int64_t>(d));
    return out;
}

std::string safePortName(const ov::Output<const ov::Node> &port, std::size_t idx)
{
    const auto &names = port.get_names();
    if (!names.empty()) return *names.begin();
    return "tensor_" + std::to_string(idx);
}

KdeInferDeviceKind ovNameToDeviceKind(const std::string &dev) noexcept
{
    if (dev.rfind("NPU", 0) == 0) return KDE_INFER_DEVICE_NPU;
    if (dev.rfind("GPU", 0) == 0) return KDE_INFER_DEVICE_GPU;
    return KDE_INFER_DEVICE_CPU;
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

OwnedOutput copyFromOv(const std::string &name, const ov::Tensor &ovT)
{
    OwnedOutput out;
    out.name = name;
    out.shape = fromOvShape(ovT.get_shape());
    const auto et = ovT.get_element_type();
    if (!tryFromOvType(et, out.type)) {
        throw std::runtime_error("Unsupported OpenVINO output element type: " + et.get_type_name());
    }
    const std::size_t byteSize = ovT.get_byte_size();
    out.bytes.resize(byteSize);
    if (byteSize > 0) {
        std::memcpy(out.bytes.data(), ovT.data(), byteSize);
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
    ov::Core core;
    std::vector<std::string> availableDevices;
};

struct KdeInferSessionHandle {
    ov::CompiledModel compiled;
    // Thread-safe pool of InferRequests so concurrent run_session() calls scale without serializing.
    std::mutex poolMtx;
    std::vector<ov::InferRequest> requestPool;

    std::string deviceName;
    std::string deviceLabel;
    KdeInferDeviceKind deviceKind = KDE_INFER_DEVICE_CPU;
    double compileSeconds = 0.0;
    std::vector<OwnedSpec> inputSpecsOwned;
    std::vector<OwnedSpec> outputSpecsOwned;
    std::vector<KdeInferTensorSpec> inputSpecsC;
    std::vector<KdeInferTensorSpec> outputSpecsC;

    ov::InferRequest acquireRequest()
    {
        {
            std::lock_guard<std::mutex> lock(poolMtx);
            if (!requestPool.empty()) {
                ov::InferRequest req = std::move(requestPool.back());
                requestPool.pop_back();
                return req;
            }
        }
        return compiled.create_infer_request();
    }

    void releaseRequest(ov::InferRequest &&req) noexcept
    {
        try {
            std::lock_guard<std::mutex> lock(poolMtx);
            requestPool.push_back(std::move(req));
        } catch (...) {
        }
    }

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

struct RequestLease {
    KdeInferSessionHandle *session;
    ov::InferRequest req;

    explicit RequestLease(KdeInferSessionHandle *s)
        : session(s)
        , req(s->acquireRequest())
    {
    }
    ~RequestLease()
    {
        if (session) {
            session->releaseRequest(std::move(req));
        }
    }
    RequestLease(const RequestLease &) = delete;
    RequestLease &operator=(const RequestLease &) = delete;
};

KdeInferStatus ovCreateBackend(KdeInferBackendHandle **out_backend) noexcept
{
    if (!out_backend) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, "out_backend must not be null");
    }
    *out_backend = nullptr;
    try {
        auto *b = new KdeInferBackendHandle();
        b->availableDevices = b->core.get_available_devices();
        *out_backend = b;
        return makeOk();
    } catch (const std::bad_alloc &e) {
        return makeErr(KDE_INFER_ERR_OUT_OF_MEMORY, e.what());
    } catch (const std::exception &e) {
        return makeErr(KDE_INFER_ERR_RUNTIME, e.what());
    } catch (...) {
        return makeErr(KDE_INFER_ERR_INTERNAL, "Unknown C++ exception in OpenVINO create_backend");
    }
}

void ovDestroyBackend(KdeInferBackendHandle *backend) noexcept
{
    try {
        delete backend;
    } catch (...) {
    }
}

int ovSupportsExtension(const KdeInferBackendHandle * /*backend*/, const char *ext) noexcept
{
    if (!ext) return 0;
    return (std::strcmp(ext, ".onnx") == 0 || std::strcmp(ext, ".xml") == 0) ? 1 : 0;
}

KdeInferStatus ovListDevices(const KdeInferBackendHandle *backend,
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

        for (const auto &d : backend->availableDevices) {
            if (out_list->provider_count < KDE_INFER_MAX_PROVIDERS) {
                std::snprintf(out_list->providers[out_list->provider_count],
                              KDE_INFER_MAX_NAME_LEN, "%s", d.c_str());
                out_list->provider_count++;
            }
            const KdeInferDeviceKind dk = ovNameToDeviceKind(d);
            bool seen = false;
            for (uint32_t i = 0; i < out_list->device_count; ++i) {
                if (out_list->devices[i] == dk) {
                    seen = true;
                    break;
                }
            }
            if (!seen && out_list->device_count < KDE_INFER_MAX_DEVICES) {
                out_list->devices[out_list->device_count++] = dk;
            }
        }
        return makeOk();
    } catch (const std::exception &e) {
        return makeErr(KDE_INFER_ERR_RUNTIME, e.what());
    } catch (...) {
        return makeErr(KDE_INFER_ERR_INTERNAL, "Unknown C++ exception in OpenVINO list_devices");
    }
}

KdeInferStatus ovCreateSession(KdeInferBackendHandle *backend,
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
        auto hasDev = [&](const std::string &name) {
            return std::find(backend->availableDevices.begin(),
                             backend->availableDevices.end(), name) != backend->availableDevices.end();
        };

        std::vector<std::string> candidates;
        switch (eff.device_preference) {
        case KDE_INFER_DEVICE_NPU:
            if (hasDev("NPU")) candidates = {"NPU", "CPU"};
            else candidates = {"CPU"};
            break;
        case KDE_INFER_DEVICE_GPU:
            if (hasDev("GPU")) candidates = {"GPU", "CPU"};
            else candidates = {"CPU"};
            break;
        case KDE_INFER_DEVICE_CPU:
            candidates = {"CPU"};
            break;
        case KDE_INFER_DEVICE_AUTO:
        default:
            if (hasDev("NPU")) candidates.push_back("NPU");
            if (hasDev("GPU")) candidates.push_back("GPU");
            candidates.push_back("CPU");
            break;
        }

        auto model = backend->core.read_model(path.string());
        if (eff.static_shapes && eff.static_shape_count > 0) {
            std::map<ov::Output<ov::Node>, ov::PartialShape> reshapeMap;
            const auto &modelInputs = model->inputs();
            for (std::size_t sIdx = 0; sIdx < eff.static_shape_count; ++sIdx) {
                const auto &ss = eff.static_shapes[sIdx];
                if (ss.rank > 0 && !ss.dims) {
                    return makeErr(KDE_INFER_ERR_INVALID_ARG, "Static shape has non-zero rank with null dims");
                }
                ov::PartialShape ps;
                for (std::size_t d = 0; d < ss.rank; ++d) {
                    ps.push_back(ss.dims[d] >= 0 ? ov::Dimension(ss.dims[d]) : ov::Dimension::dynamic());
                }
                const std::string name = ss.input_name ? std::string(ss.input_name) : std::string();
                if (name.empty() && modelInputs.size() == 1) {
                    reshapeMap[modelInputs[0]] = ps;
                } else {
                    for (const auto &inp : modelInputs) {
                        if (inp.get_names().count(name) > 0 || inp.get_any_name() == name) {
                            reshapeMap[inp] = ps;
                            break;
                        }
                    }
                }
            }
            if (!reshapeMap.empty()) {
                model->reshape(reshapeMap);
            }
        }

        // Intel NPU compiler aborts with LLVM ERROR if given dynamic input shapes.
        bool hasDynamicInputs = false;
        for (const auto &inp : model->inputs()) {
            if (inp.get_partial_shape().is_dynamic()) {
                hasDynamicInputs = true;
                break;
            }
        }

        const bool preferFloat32 = (eff.flags & KDE_INFER_SESSION_FLAG_PREFER_FLOAT32) != 0u;
        const fs::path cacheDir = (eff.cache_dir && *eff.cache_dir) ? fs::path(eff.cache_dir) : fs::path();

        std::string lastErr;
        for (const auto &dev : candidates) {
            if (dev == "NPU" && hasDynamicInputs) {
                lastErr = "NPU requires static input shapes (pass static_shapes)";
                continue;
            }
            try {
                ov::AnyMap props;
                if (!cacheDir.empty()) {
                    const fs::path devCache = cacheDir / "openvino" / dev;
                    ensurePrivateDir(devCache);
                    props[ov::cache_dir.name()] = devCache.string();
                }
                if (dev == "CPU" && eff.intra_op_threads > 0) {
                    props[ov::inference_num_threads.name()] = eff.intra_op_threads;
                }
                if (dev == "GPU" && preferFloat32) {
                    props[ov::hint::inference_precision.name()] = ov::element::f32;
                }

                auto *sess = new KdeInferSessionHandle();
                try {
                    sess->compiled = backend->core.compile_model(model, dev, props);
                    // Pre-warm one InferRequest in the pool; additional requests are created on demand under concurrency.
                    sess->requestPool.push_back(sess->compiled.create_infer_request());
                    sess->deviceName = dev;
                    sess->deviceLabel = "openvino:" + dev;
                    sess->deviceKind = ovNameToDeviceKind(dev);
                    sess->compileSeconds =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

                    const auto &inPorts = sess->compiled.inputs();
                    for (std::size_t i = 0; i < inPorts.size(); ++i) {
                        sess->inputSpecsOwned.push_back(OwnedSpec{
                            safePortName(inPorts[i], i),
                            fromOvTypeSpec(inPorts[i].get_element_type()),
                            fromPartialShape(inPorts[i].get_partial_shape()),
                        });
                    }
                    const auto &outPorts = sess->compiled.outputs();
                    for (std::size_t i = 0; i < outPorts.size(); ++i) {
                        sess->outputSpecsOwned.push_back(OwnedSpec{
                            safePortName(outPorts[i], i),
                            fromOvTypeSpec(outPorts[i].get_element_type()),
                            fromPartialShape(outPorts[i].get_partial_shape()),
                        });
                    }
                    sess->buildCSpecs();
                } catch (...) {
                    delete sess;
                    throw;
                }

                *out_session = sess;
                return makeOk();
            } catch (const std::exception &e) {
                lastErr = e.what();
            }
        }
        return makeErr(KDE_INFER_ERR_RUNTIME, "OpenVINO compile failed: " + lastErr);
    } catch (const std::bad_alloc &e) {
        return makeErr(KDE_INFER_ERR_OUT_OF_MEMORY, e.what());
    } catch (const std::invalid_argument &e) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, e.what());
    } catch (const std::exception &e) {
        return makeErr(KDE_INFER_ERR_RUNTIME, e.what());
    } catch (...) {
        return makeErr(KDE_INFER_ERR_INTERNAL, "Unknown C++ exception in OpenVINO create_session");
    }
}

void ovDestroySession(KdeInferSessionHandle *session) noexcept
{
    try {
        delete session;
    } catch (...) {
    }
}

KdeInferStatus ovGetSessionInfo(const KdeInferSessionHandle *session,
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

KdeInferStatus ovRunSession(KdeInferSessionHandle *session,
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
        RequestLease lease(session);
        for (std::size_t i = 0; i < input_count; ++i) {
            const auto &in = inputs[i];
            const std::size_t needBytes = computeRequiredBytes(in);
            if (in.byte_size < needBytes) {
                return makeErr(KDE_INFER_ERR_INVALID_ARG, "Input tensor byte buffer smaller than shape requires");
            }
            if (needBytes > 0 && !in.data) {
                return makeErr(KDE_INFER_ERR_INVALID_ARG, "Input tensor data pointer is null");
            }
            ov::Tensor ovIn(toOvType(in.type), toOvShape(in.shape, in.rank), const_cast<void *>(in.data));
            if (!in.name || !*in.name) {
                lease.req.set_input_tensor(i, ovIn);
            } else {
                lease.req.set_tensor(in.name, ovIn);
            }
        }

        lease.req.infer();

        std::vector<OwnedOutput> results;
        if (output_name_count == 0) {
            results.reserve(session->outputSpecsOwned.size());
            for (std::size_t i = 0; i < session->outputSpecsOwned.size(); ++i) {
                ov::Tensor ovOut = lease.req.get_output_tensor(i);
                results.push_back(copyFromOv(session->outputSpecsOwned[i].name, ovOut));
            }
        } else {
            results.reserve(output_name_count);
            for (std::size_t i = 0; i < output_name_count; ++i) {
                if (!output_names[i] || !*output_names[i]) {
                    return makeErr(KDE_INFER_ERR_INVALID_ARG, "Output name entry must not be null or empty");
                }
                ov::Tensor ovOut = lease.req.get_tensor(output_names[i]);
                results.push_back(copyFromOv(output_names[i], ovOut));
            }
        }

        return materializeOutputs(results, out_outputs, out_output_count);
    } catch (const std::bad_alloc &e) {
        return makeErr(KDE_INFER_ERR_OUT_OF_MEMORY, e.what());
    } catch (const std::invalid_argument &e) {
        return makeErr(KDE_INFER_ERR_INVALID_ARG, e.what());
    } catch (const std::exception &e) {
        return makeErr(KDE_INFER_ERR_RUNTIME, e.what());
    } catch (...) {
        return makeErr(KDE_INFER_ERR_INTERNAL, "Unknown C++ exception in OpenVINO run_session");
    }
}

void ovFreeOutputs(KdeInferSessionHandle * /*session*/,
                   KdeInferTensorView *outputs,
                   std::size_t output_count) noexcept
{
    freeOutputViews(outputs, output_count);
}

const KdeInferencePluginVTable kOpenVinoVTable = {
    KDE_INFERENCE_PLUGIN_ABI_VERSION,
    sizeof(KdeInferencePluginVTable),
    "openvino",
    "OpenVINO Runtime (Intel NPU/GPU + CPU)",
    80,
    &ovCreateBackend,
    &ovDestroyBackend,
    &ovSupportsExtension,
    &ovListDevices,
    &ovCreateSession,
    &ovDestroySession,
    &ovGetSessionInfo,
    &ovRunSession,
    &ovFreeOutputs,
};

} // namespace

extern "C" KDE_INFER_PLUGIN_EXPORT const KdeInferencePluginVTable *kde_inference_plugin_v1_entry(void)
{
    return &kOpenVinoVTable;
}
