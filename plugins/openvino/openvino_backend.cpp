/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "kde_inference/backend_plugin.h"

#include <openvino/openvino.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>

namespace fs = std::filesystem;

namespace KdeInference
{

namespace
{

void ensurePrivateDir(const fs::path &dir)
{
    std::error_code ec;
    fs::create_directories(dir, ec);
    ::chmod(dir.c_str(), 0700);
}

ElementType fromOvType(const ov::element::Type &t)
{
    if (t == ov::element::i64 || t == ov::element::i32) return ElementType::Int64;
    if (t == ov::element::boolean || t == ov::element::u8) return ElementType::Bool;
    return ElementType::Float32;
}

ov::element::Type toOvType(ElementType t)
{
    switch (t) {
    case ElementType::Float32: return ov::element::f32;
    case ElementType::Int64: return ov::element::i64;
    case ElementType::Bool: return ov::element::boolean;
    }
    return ov::element::f32;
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

ov::Shape toOvShape(const std::vector<int64_t> &dims)
{
    ov::Shape s;
    s.reserve(dims.size());
    for (int64_t d : dims) {
        if (d < 0) throw std::runtime_error("Negative dimension in concrete Tensor shape");
        s.push_back(static_cast<std::size_t>(d));
    }
    return s;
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

DeviceKind ovNameToDeviceKind(const std::string &dev)
{
    if (dev.rfind("NPU", 0) == 0) return DeviceKind::Npu;
    if (dev.rfind("GPU", 0) == 0) return DeviceKind::Gpu;
    return DeviceKind::Cpu;
}

class OpenVinoSession final : public Session
{
public:
    OpenVinoSession(ov::Core &core,
                    const fs::path &modelPath,
                    const SessionOptions &options,
                    const std::vector<std::string> &availableDevices)
    {
        const auto t0 = std::chrono::steady_clock::now();

        auto hasDev = [&](const std::string &name) {
            return std::find(availableDevices.begin(), availableDevices.end(), name) != availableDevices.end();
        };

        std::vector<std::string> candidates;
        switch (options.devicePreference) {
        case DeviceKind::Npu:
            if (hasDev("NPU")) candidates = {"NPU", "CPU"};
            else candidates = {"CPU"};
            break;
        case DeviceKind::Gpu:
            if (hasDev("GPU")) candidates = {"GPU", "CPU"};
            else candidates = {"CPU"};
            break;
        case DeviceKind::Cpu:
            candidates = {"CPU"};
            break;
        case DeviceKind::Auto:
            if (hasDev("NPU")) candidates.push_back("NPU");
            if (hasDev("GPU")) candidates.push_back("GPU");
            candidates.push_back("CPU");
            break;
        }

        auto model = core.read_model(modelPath.string());
        if (!options.staticInputShapes.empty()) {
            std::map<ov::Output<ov::Node>, ov::PartialShape> reshapeMap;
            const auto &modelInputs = model->inputs();
            for (const auto &[name, dims] : options.staticInputShapes) {
                ov::PartialShape ps;
                for (int64_t d : dims) ps.push_back(d >= 0 ? ov::Dimension(d) : ov::Dimension::dynamic());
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

        // Intel NPU compiler aborts the process with LLVM ERROR if given dynamic input shapes.
        // Guard against dynamic inputs before calling compile_model("NPU") so fallback to GPU/CPU is safe.
        bool hasDynamicInputs = false;
        for (const auto &inp : model->inputs()) {
            if (inp.get_partial_shape().is_dynamic()) {
                hasDynamicInputs = true;
                break;
            }
        }

        std::string lastErr;
        for (const auto &dev : candidates) {
            if (dev == "NPU" && hasDynamicInputs) {
                lastErr = "NPU requires static input shapes (pass SessionOptions::staticInputShapes)";
                continue;
            }
            try {
                ov::AnyMap props;
                if (!options.cacheDir.empty()) {
                    const fs::path devCache = options.cacheDir / "openvino" / dev;
                    ensurePrivateDir(devCache);
                    props[ov::cache_dir.name()] = devCache.string();
                }
                if (dev == "CPU" && options.intraOpThreads > 0) {
                    props[ov::inference_num_threads.name()] = options.intraOpThreads;
                }
                if (dev == "GPU" && options.preferFloat32) {
                    props[ov::hint::inference_precision.name()] = ov::element::f32;
                }
                m_compiled = core.compile_model(model, dev, props);
                m_req = m_compiled.create_infer_request();
                m_deviceName = dev;
                m_deviceKind = ovNameToDeviceKind(dev);
                m_compileSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

                const auto &inPorts = m_compiled.inputs();
                for (std::size_t i = 0; i < inPorts.size(); ++i) {
                    m_inputs.push_back(TensorSpec{
                        safePortName(inPorts[i], i),
                        fromOvType(inPorts[i].get_element_type()),
                        fromPartialShape(inPorts[i].get_partial_shape()),
                    });
                }
                const auto &outPorts = m_compiled.outputs();
                for (std::size_t i = 0; i < outPorts.size(); ++i) {
                    m_outputs.push_back(TensorSpec{
                        safePortName(outPorts[i], i),
                        fromOvType(outPorts[i].get_element_type()),
                        fromPartialShape(outPorts[i].get_partial_shape()),
                    });
                }
                return;
            } catch (const std::exception &e) {
                lastErr = e.what();
            }
        }
        throw std::runtime_error("OpenVINO compile failed: " + lastErr);
    }

    std::string backendId() const override { return "openvino"; }
    DeviceKind activeDevice() const override { return m_deviceKind; }
    std::string activeDeviceLabel() const override { return "openvino:" + m_deviceName; }
    double compileSeconds() const override { return m_compileSeconds; }
    std::vector<TensorSpec> inputs() const override { return m_inputs; }
    std::vector<TensorSpec> outputs() const override { return m_outputs; }

    std::vector<NamedTensor> run(const std::vector<NamedTensor> &inputs,
                                 const std::vector<std::string> &outputNames) override
    {
        std::lock_guard<std::mutex> lock(m_runMtx);
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto &[name, tensor] = inputs[i];
            const std::size_t needBytes = tensor.elementCount() * elementByteSize(tensor.type);
            if (tensor.bytes.size() < needBytes) {
                throw std::runtime_error("Input tensor byte buffer smaller than shape requires");
            }
            ov::Tensor ovIn(toOvType(tensor.type), toOvShape(tensor.shape),
                            const_cast<uint8_t *>(tensor.bytes.data()));
            if (name.empty()) {
                m_req.set_input_tensor(i, ovIn);
            } else {
                m_req.set_tensor(name, ovIn);
            }
        }

        m_req.infer();

        std::vector<NamedTensor> results;
        if (outputNames.empty()) {
            results.reserve(m_outputs.size());
            for (std::size_t i = 0; i < m_outputs.size(); ++i) {
                ov::Tensor ovOut = m_req.get_output_tensor(i);
                results.emplace_back(m_outputs[i].name, copyFromOv(ovOut));
            }
        } else {
            results.reserve(outputNames.size());
            for (const auto &outName : outputNames) {
                ov::Tensor ovOut = m_req.get_tensor(outName);
                results.emplace_back(outName, copyFromOv(ovOut));
            }
        }
        return results;
    }

private:
    static Tensor copyFromOv(const ov::Tensor &ovT)
    {
        Tensor t;
        t.shape = fromOvShape(ovT.get_shape());
        const auto et = ovT.get_element_type();
        if (et == ov::element::f32) {
            t.type = ElementType::Float32;
            t.bytes.resize(ovT.get_byte_size());
            std::memcpy(t.bytes.data(), ovT.data(), ovT.get_byte_size());
        } else if (et == ov::element::i64) {
            t.type = ElementType::Int64;
            t.bytes.resize(ovT.get_byte_size());
            std::memcpy(t.bytes.data(), ovT.data(), ovT.get_byte_size());
        } else if (et == ov::element::boolean || et == ov::element::u8) {
            t.type = ElementType::Bool;
            t.bytes.resize(ovT.get_byte_size());
            std::memcpy(t.bytes.data(), ovT.data(), ovT.get_byte_size());
        } else if (et == ov::element::f16) {
            t.type = ElementType::Float32;
            const std::size_t n = ovT.get_size();
            t.bytes.resize(n * sizeof(float));
            const auto *src = ovT.data<const ov::float16>();
            auto *dst = t.floatData();
            for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(src[i]);
        } else if (et == ov::element::i32) {
            t.type = ElementType::Int64;
            const std::size_t n = ovT.get_size();
            t.bytes.resize(n * sizeof(int64_t));
            const auto *src = ovT.data<const int32_t>();
            auto *dst = t.int64Data();
            for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<int64_t>(src[i]);
        } else {
            throw std::runtime_error("Unsupported OpenVINO output element type: " + et.get_type_name());
        }
        return t;
    }

    std::mutex m_runMtx;
    ov::CompiledModel m_compiled;
    ov::InferRequest m_req;
    std::string m_deviceName;
    DeviceKind m_deviceKind = DeviceKind::Cpu;
    double m_compileSeconds = 0.0;
    std::vector<TensorSpec> m_inputs;
    std::vector<TensorSpec> m_outputs;
};

class OpenVinoBackendPlugin final : public BackendPlugin
{
public:
    OpenVinoBackendPlugin()
    {
        m_availableDevices = m_core.get_available_devices();
    }

    BackendInfo info() const override
    {
        BackendInfo bi;
        bi.id = "openvino";
        bi.displayName = "OpenVINO Runtime (Intel NPU/GPU + CPU)";
        bi.priority = 80;
        for (const auto &d : m_availableDevices) {
            bi.providers.push_back(d);
            const DeviceKind dk = ovNameToDeviceKind(d);
            if (std::find(bi.devices.begin(), bi.devices.end(), dk) == bi.devices.end()) {
                bi.devices.push_back(dk);
            }
        }
        return bi;
    }

    bool supportsExtension(const std::string &ext) const override
    {
        return ext == ".onnx" || ext == ".xml";
    }

    std::unique_ptr<Session> loadModel(const fs::path &modelPath,
                                       const SessionOptions &options) override
    {
        return std::make_unique<OpenVinoSession>(m_core, modelPath, options, m_availableDevices);
    }

private:
    ov::Core m_core;
    std::vector<std::string> m_availableDevices;
};

} // namespace

} // namespace KdeInference

extern "C" KdeInference::BackendPlugin *kde_inference_create_backend()
{
    return new KdeInference::OpenVinoBackendPlugin();
}

extern "C" void kde_inference_destroy_backend(KdeInference::BackendPlugin *plugin)
{
    delete plugin;
}
