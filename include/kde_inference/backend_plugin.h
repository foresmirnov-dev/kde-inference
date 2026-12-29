/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include "types.h"

#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace KdeInference
{

constexpr int kBackendAbiVersion = 1;

using NamedTensor = std::pair<std::string, Tensor>;

/// Vendor-neutral compiled model session.
class Session
{
public:
    virtual ~Session() = default;

    virtual std::string backendId() const = 0;
    virtual DeviceKind activeDevice() const = 0;
    virtual std::string activeDeviceLabel() const = 0;
    virtual double compileSeconds() const = 0;

    virtual std::vector<TensorSpec> inputs() const = 0;
    virtual std::vector<TensorSpec> outputs() const = 0;

    /// Run synchronous inference. When input names are empty, binds positionally.
    /// When outputNames is empty, returns all model outputs in model order.
    virtual std::vector<NamedTensor> run(const std::vector<NamedTensor> &inputs,
                                         const std::vector<std::string> &outputNames = {}) = 0;

    /// Convenience single-input / single-output call.
    Tensor runSingle(const Tensor &input)
    {
        auto outs = run({{"", input}}, {});
        if (outs.empty()) {
            throw std::runtime_error("Model produced zero outputs");
        }
        return std::move(outs[0].second);
    }
};

/// Abstract plugin interface implemented by libkde_inference_openvino.so, libkde_inference_ort.so, etc.
class BackendPlugin
{
public:
    virtual ~BackendPlugin() = default;

    virtual int abiVersion() const { return kBackendAbiVersion; }
    virtual BackendInfo info() const = 0;
    virtual bool supportsExtension(const std::string &ext) const = 0;
    virtual std::unique_ptr<Session> loadModel(const std::filesystem::path &modelPath,
                                               const SessionOptions &options) = 0;
};

using CreateBackendFn = BackendPlugin *(*)();
using DestroyBackendFn = void (*)(BackendPlugin *);

} // namespace KdeInference
