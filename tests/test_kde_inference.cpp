/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "kde_inference/engine.h"

#include <QTemporaryDir>
#include <QTest>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <future>
#include <vector>

using namespace KdeInference;

class TestKdeInference : public QObject
{
    Q_OBJECT

private Q_SLOTS:
    void testDiscoversPlugins()
    {
        const auto backends = Engine::listBackends();
        if (backends.empty()) {
            QSKIP("No backend plugins built (neither OpenVINO nor ONNX Runtime found at configure time)");
        }
        for (const auto &b : backends) {
            QVERIFY(!b.id.empty());
            QVERIFY(!b.devices.empty());
        }
    }

    void testTensorHelpersScalarsAndOverflow()
    {
        auto f = Tensor::makeFloat32({1, 3, 4}, 2.5f);
        QCOMPARE(f.elementCount(), static_cast<std::size_t>(12));
        QCOMPARE(f.floatData()[5], 2.5f);

        auto i64 = Tensor::makeInt64({2, 3}, 42);
        QCOMPARE(i64.elementCount(), static_cast<std::size_t>(6));
        QCOMPARE(i64.int64Data()[3], static_cast<int64_t>(42));

        auto i32 = Tensor::makeInt32({4}, -7);
        QCOMPARE(i32.elementCount(), static_cast<std::size_t>(4));
        QCOMPARE(i32.int32Data()[2], -7);

        auto u8 = Tensor::makeUInt8({2, 2}, 255);
        QCOMPARE(u8.elementCount(), static_cast<std::size_t>(4));
        QCOMPARE(u8.uint8Data()[1], static_cast<uint8_t>(255));

        auto b = Tensor::makeBool({1, 4}, 1);
        QCOMPARE(b.boolData()[2], static_cast<uint8_t>(1));

        // 0D scalar tensors (rank == 0 -> 1 element, e.g. Silero VAD / LLM scalars)
        auto scalarF32 = Tensor::makeFloat32({}, 3.25f);
        QVERIFY(scalarF32.shape.empty());
        QCOMPARE(scalarF32.elementCount(), static_cast<std::size_t>(1));
        QCOMPARE(scalarF32.bytes.size(), sizeof(float));
        QCOMPARE(scalarF32.floatData()[0], 3.25f);

        auto scalarI64 = Tensor::makeInt64({}, 16000);
        QVERIFY(scalarI64.shape.empty());
        QCOMPARE(scalarI64.elementCount(), static_cast<std::size_t>(1));
        QCOMPARE(scalarI64.bytes.size(), sizeof(int64_t));
        QCOMPARE(scalarI64.int64Data()[0], static_cast<int64_t>(16000));

        QCOMPARE(elementByteSize(ElementType::Float16), static_cast<std::size_t>(2));
        QCOMPARE(elementByteSize(ElementType::BFloat16), static_cast<std::size_t>(2));
        QCOMPARE(elementByteSize(ElementType::Int32), static_cast<std::size_t>(4));
        QCOMPARE(elementByteSize(ElementType::Int16), static_cast<std::size_t>(2));
        QCOMPARE(elementByteSize(ElementType::Int8), static_cast<std::size_t>(1));
        QCOMPARE(elementByteSize(ElementType::UInt8), static_cast<std::size_t>(1));

        Tensor huge;
        huge.shape = {1LL << 32, 1LL << 33};
        bool threw = false;
        try {
            (void)huge.elementCount();
        } catch (const std::overflow_error &) {
            threw = true;
        }
        QVERIFY(threw);
    }

    void testConfigKdeLocalAiRcAndEnvPrecedence()
    {
        const auto model = Engine::resolveModel("face-yunet", "vision/face_detection_yunet_2023mar.onnx");
        if (model.empty()) {
            QSKIP("Shared YuNet model not present in ~/.local/share/ai-models/");
        }

        QTemporaryDir tmpCfg;
        QVERIFY(tmpCfg.isValid());
        const std::string rcFile = (tmpCfg.path() + QStringLiteral("/kde-local-airc")).toStdString();
        const std::string confFile = (tmpCfg.path() + QStringLiteral("/kde-local-ai.conf")).toStdString();

        auto saveEnv = [](const char *k) -> std::pair<bool, std::string> {
            const char *v = std::getenv(k);
            return {v != nullptr, v ? std::string(v) : std::string()};
        };
        const auto oldXdg = saveEnv("XDG_CONFIG_HOME");
        const auto oldDev = saveEnv("KDE_INFERENCE_DEVICE");
        const auto oldBack = saveEnv("KDE_INFERENCE_BACKEND");

        auto restoreEnv = [&]() {
            auto put = [](const char *k, const std::pair<bool, std::string> &v) {
                if (v.first) ::setenv(k, v.second.c_str(), 1);
                else ::unsetenv(k);
            };
            put("XDG_CONFIG_HOME", oldXdg);
            put("KDE_INFERENCE_DEVICE", oldDev);
            put("KDE_INFERENCE_BACKEND", oldBack);
        };

        try {
            ::setenv("XDG_CONFIG_HOME", tmpCfg.path().toUtf8().constData(), 1);
            ::unsetenv("KDE_INFERENCE_DEVICE");
            ::unsetenv("KDE_INFERENCE_BACKEND");

            // 1. Fallback ~/.config/kde-local-ai.conf when kde-local-airc is absent
            {
                std::ofstream out(confFile);
                out << "[Inference]\nPreferredDevice=cpu\n";
            }
            SessionOptions autoOpts;
            autoOpts.devicePreference = DeviceKind::Auto;
            auto sessConf = Engine::loadModel(model, autoOpts);
            QCOMPARE(sessConf->activeDevice(), DeviceKind::Cpu);

            // 2. Primary KConfig ~/.config/kde-local-airc overrides kde-local-ai.conf
            {
                std::ofstream out(rcFile);
                out << "[Inference]\nPreferredDevice=cpu\nPreferredBackend=onnxruntime\n";
            }
            const auto backends = Engine::listBackends();
            const bool hasOrt = std::any_of(backends.begin(), backends.end(),
                                            [](const BackendInfo &b) { return b.id == "onnxruntime"; });
            if (hasOrt) {
                auto sessRc = Engine::loadModel(model, autoOpts);
                QCOMPARE(sessRc->backendId(), std::string("onnxruntime"));
                QCOMPARE(sessRc->activeDevice(), DeviceKind::Cpu);
            }

            // 3. Explicit KDE_INFERENCE_DEVICE overrides config file
            bool hasGpu = false;
            for (const auto &b : backends) {
                if (std::find(b.devices.begin(), b.devices.end(), DeviceKind::Gpu) != b.devices.end()) {
                    hasGpu = true;
                }
            }
            if (hasGpu) {
                ::setenv("KDE_INFERENCE_DEVICE", "gpu", 1);
                ::setenv("KDE_INFERENCE_BACKEND", "auto", 1);
                auto sessEnv = Engine::loadModel(model, autoOpts);
                QCOMPARE(sessEnv->activeDevice(), DeviceKind::Gpu);
            }
        } catch (...) {
            restoreEnv();
            throw;
        }
        restoreEnv();
    }

    void testConcurrentOpenVinoInferRequestPool()
    {
        const auto backends = Engine::listBackends();
        const bool hasOv = std::any_of(backends.begin(), backends.end(),
                                       [](const BackendInfo &b) { return b.id == "openvino"; });
        if (!hasOv) {
            QSKIP("OpenVINO plugin not available");
        }
        const auto model = Engine::resolveModel("face-yunet", "vision/face_detection_yunet_2023mar.onnx");
        if (model.empty()) {
            QSKIP("Shared YuNet model not present in ~/.local/share/ai-models/");
        }

        SessionOptions opts;
        opts.backendPreference = "openvino";
        opts.devicePreference = DeviceKind::Cpu;
        auto sess = Engine::loadModel(model, opts);

        auto input = Tensor::makeFloat32({1, 3, 640, 640}, 128.0f);
        auto refOut = sess->run({{"", input}}, {"cls_8"});
        QCOMPARE(refOut.size(), static_cast<std::size_t>(1));

        // Run 3 parallel workers against the same Session simultaneously to exercise InferRequest pool.
        std::vector<std::future<double>> futs;
        for (int w = 0; w < 3; ++w) {
            futs.push_back(std::async(std::launch::async, [&]() {
                auto out = sess->run({{"", input}}, {"cls_8"});
                double maxDiff = 0.0;
                const float *a = out[0].second.floatData();
                const float *b = refOut[0].second.floatData();
                for (std::size_t k = 0; k < refOut[0].second.elementCount(); ++k) {
                    maxDiff = std::max(maxDiff, static_cast<double>(std::abs(a[k] - b[k])));
                }
                return maxDiff;
            }));
        }
        for (auto &f : futs) {
            QVERIFY(f.get() < 1e-6);
        }
    }

    void testCrossBackendParityOnSharedYuNet()
    {
        const auto backends = Engine::listBackends();
        auto hasId = [&](const std::string &id) {
            return std::any_of(backends.begin(), backends.end(), [&](const BackendInfo &b) { return b.id == id; });
        };
        if (!hasId("openvino") || !hasId("onnxruntime")) {
            QSKIP("Both openvino and onnxruntime plugins are required for cross-backend parity test");
        }
        const auto model = Engine::resolveModel("face-yunet", "vision/face_detection_yunet_2023mar.onnx");
        if (model.empty()) {
            QSKIP("Shared YuNet model not present in ~/.local/share/ai-models/");
        }

        auto input = Tensor::makeFloat32({1, 3, 640, 640}, 128.0f);

        SessionOptions ortOpts;
        ortOpts.backendPreference = "onnxruntime";
        ortOpts.devicePreference = DeviceKind::Cpu;
        auto ortSess = Engine::loadModel(model, ortOpts);
        QCOMPARE(ortSess->backendId(), std::string("onnxruntime"));
        auto ortOut = ortSess->run({{"", input}}, {"cls_8"});
        QCOMPARE(ortOut.size(), static_cast<std::size_t>(1));

        const auto ovIt = std::find_if(backends.begin(), backends.end(),
                                       [](const BackendInfo &b) { return b.id == "openvino"; });
        QVERIFY(ovIt != backends.end());

        for (DeviceKind dev : {DeviceKind::Cpu, DeviceKind::Gpu, DeviceKind::Npu}) {
            if (std::find(ovIt->devices.begin(), ovIt->devices.end(), dev) == ovIt->devices.end()) {
                continue;
            }
            SessionOptions ovOpts;
            ovOpts.backendPreference = "openvino";
            ovOpts.devicePreference = dev;
            if (dev == DeviceKind::Gpu) {
                ovOpts.preferFloat32 = true;
            }
            auto ovSess = Engine::loadModel(model, ovOpts);
            QCOMPARE(ovSess->backendId(), std::string("openvino"));

            auto ovOut = ovSess->run({{"", input}}, {"cls_8"});
            QCOMPARE(ovOut.size(), static_cast<std::size_t>(1));
            QCOMPARE(ovOut[0].second.elementCount(), ortOut[0].second.elementCount());

            double maxDiff = 0.0;
            const float *a = ovOut[0].second.floatData();
            const float *b = ortOut[0].second.floatData();
            for (std::size_t k = 0; k < ovOut[0].second.elementCount(); ++k) {
                maxDiff = std::max(maxDiff, static_cast<double>(std::abs(a[k] - b[k])));
            }
            // FP32 devices (CPU, GPU+preferFloat32) must match within < 1e-3;
            // Intel NPU executes natively in FP16 (~1e-3..2e-3 rounding), allow < 5e-3.
            const double limit = (dev == DeviceKind::Npu) ? 5e-3 : 1e-3;
            qInfo("Parity %s vs %s: maxDiff=%.6g (limit=%.1e)",
                  ovSess->activeDeviceLabel().c_str(),
                  ortSess->activeDeviceLabel().c_str(),
                  maxDiff, limit);
            QVERIFY2(maxDiff < limit,
                     qPrintable(QStringLiteral("%1 vs %2 maxDiff=%3 (limit=%4)")
                                    .arg(QString::fromStdString(ovSess->activeDeviceLabel()),
                                         QString::fromStdString(ortSess->activeDeviceLabel()))
                                    .arg(maxDiff)
                                    .arg(limit)));
        }
    }
};

QTEST_MAIN(TestKdeInference)
#include "test_kde_inference.moc"
