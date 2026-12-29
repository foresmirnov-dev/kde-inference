/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "kde_inference/engine.h"

#include <QCoreApplication>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace KdeInference;

namespace
{

void printUsage()
{
    std::cout
        << "kde-inferctl — Cross-vendor KDE AI inference diagnostics & benchmark\n\n"
        << "Usage:\n"
        << "  kde-inferctl backends\n"
        << "  kde-inferctl bench <model.onnx|model_id> [--backend auto|openvino|onnxruntime] [--device auto|npu|gpu|cpu] [--runs 20]\n"
        << "  kde-inferctl matrix <model.onnx|model_id> [--runs 15]\n";
}

Tensor makeZeroInputForSpec(const TensorSpec &spec)
{
    std::vector<int64_t> shape = spec.shape;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0) {
            // Reasonable spatial default for dynamic 4D NCHW image models.
            shape[i] = (shape.size() == 4 && i >= 2) ? 320 : 1;
        }
    }
    switch (spec.type) {
    case ElementType::Float32: return Tensor::makeFloat32(shape, 0.0f);
    case ElementType::Int64: return Tensor::makeInt64(shape, 0);
    case ElementType::Int32: return Tensor::makeInt32(shape, 0);
    case ElementType::UInt8: return Tensor::makeUInt8(shape, 0);
    case ElementType::Bool: return Tensor::makeBool(shape, 1);
    case ElementType::Float16:
    case ElementType::BFloat16:
    case ElementType::Int16:
    case ElementType::Int8: {
        Tensor t;
        t.type = spec.type;
        t.shape = std::move(shape);
        t.bytes.assign(t.elementCount() * elementByteSize(spec.type), 0);
        return t;
    }
    }
    return Tensor::makeFloat32(shape, 0.0f);
}

void runBenchOne(const std::filesystem::path &modelPath,
                 const std::string &backend,
                 DeviceKind device,
                 int runs)
{
    SessionOptions opts;
    opts.backendPreference = backend;
    opts.devicePreference = device;

    AcceleratorLease lease;
    if (device == DeviceKind::Npu || device == DeviceKind::Auto) {
        lease.acquire(QStringLiteral("kde-inferctl"), QStringLiteral("interactive"), 256);
    }

    auto sess = Engine::loadModel(modelPath, opts);
    if (sess->activeDevice() == DeviceKind::Cpu) lease.release();

    std::vector<NamedTensor> inputs;
    for (const auto &spec : sess->inputs()) {
        inputs.emplace_back(spec.name, makeZeroInputForSpec(spec));
    }

    // Warmup
    auto out = sess->run(inputs);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < runs; ++i) {
        out = sess->run(inputs);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / runs;
    lease.release();

    std::cout << std::left << std::setw(26) << sess->activeDeviceLabel()
              << " | compile=" << std::fixed << std::setprecision(2) << std::setw(6) << sess->compileSeconds() << "s"
              << " | infer=" << std::setprecision(2) << std::setw(7) << ms << " ms"
              << " (" << std::setprecision(1) << (1000.0 / ms) << " inf/s)"
              << " | outputs=" << out.size() << "\n";
}

std::filesystem::path resolveArgModel(const std::string &arg)
{
    std::error_code ec;
    if (std::filesystem::exists(arg, ec) && !ec) {
        return arg;
    }
    return Engine::resolveModel(arg);
}

} // namespace

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    if (argc < 2) {
        printUsage();
        return 1;
    }
    const std::string cmd = argv[1];
    try {
        if (cmd == "backends") {
            const auto backends = Engine::listBackends();
            if (backends.empty()) {
                std::cout << "No kde-inference backend plugins installed.\n";
                return 1;
            }
            for (const auto &b : backends) {
                std::cout << "- " << b.id << " (priority=" << b.priority << "): " << b.displayName << "\n"
                          << "    devices: ";
                for (std::size_t i = 0; i < b.devices.size(); ++i) {
                    if (i > 0) std::cout << ", ";
                    std::cout << deviceKindName(b.devices[i]);
                }
                std::cout << "\n    providers: ";
                for (std::size_t i = 0; i < b.providers.size(); ++i) {
                    if (i > 0) std::cout << ", ";
                    std::cout << b.providers[i];
                }
                std::cout << "\n";
            }
            return 0;
        }

        if ((cmd == "bench" || cmd == "matrix") && argc >= 3) {
            const std::filesystem::path modelPath = resolveArgModel(argv[2]);
            std::string backend = "auto";
            DeviceKind dev = DeviceKind::Auto;
            int runs = (cmd == "matrix") ? 15 : 20;
            for (int i = 3; i < argc; ++i) {
                const std::string a = argv[i];
                if (a == "--backend" && i + 1 < argc) backend = argv[++i];
                else if (a == "--device" && i + 1 < argc) dev = parseDeviceKind(argv[++i]);
                else if (a == "--runs" && i + 1 < argc) runs = std::max(1, std::stoi(argv[++i]));
            }

            if (cmd == "bench") {
                runBenchOne(modelPath, backend, dev, runs);
                return 0;
            }

            std::cout << "=== Cross-vendor matrix: " << modelPath.filename().string() << " (" << runs << " runs) ===\n";
            std::vector<std::pair<std::string, DeviceKind>> configs = {
                {"openvino", DeviceKind::Npu},
                {"openvino", DeviceKind::Gpu},
                {"openvino", DeviceKind::Cpu},
            };
            const auto allBackends = Engine::listBackends();
            for (const auto &b : allBackends) {
                if (b.id == "onnxruntime") {
                    for (DeviceKind dk : b.devices) {
                        if (dk == DeviceKind::Gpu) {
                            configs.emplace_back("onnxruntime", DeviceKind::Gpu);
                            break;
                        }
                    }
                }
            }
            configs.emplace_back("onnxruntime", DeviceKind::Cpu);
            for (const auto &[b, d] : configs) {
                try {
                    runBenchOne(modelPath, b, d, runs);
                } catch (const std::exception &e) {
                    std::cout << std::left << std::setw(26) << (b + ":" + deviceKindName(d))
                              << " | skipped (" << e.what() << ")\n";
                }
            }
            return 0;
        }

        printUsage();
        return 1;
    } catch (const std::exception &e) {
        std::cerr << "[kde-inferctl] Error: " << e.what() << "\n";
        return 1;
    }
}
