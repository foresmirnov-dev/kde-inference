/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "kde_inference/engine.h"

#include <QTest>
#include <algorithm>
#include <cmath>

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

    void testTensorHelpersAndOverflow()
    {
        auto f = Tensor::makeFloat32({1, 3, 4}, 2.5f);
        QCOMPARE(f.elementCount(), static_cast<std::size_t>(12));
        QCOMPARE(f.floatData()[5], 2.5f);

        auto i = Tensor::makeInt64({2, 3}, 42);
        QCOMPARE(i.elementCount(), static_cast<std::size_t>(6));
        QCOMPARE(i.int64Data()[3], static_cast<int64_t>(42));

        auto b = Tensor::makeBool({1, 4}, 1);
        QCOMPARE(b.boolData()[2], static_cast<uint8_t>(1));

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

        SessionOptions ovOpts;
        ovOpts.backendPreference = "openvino";
        ovOpts.devicePreference = DeviceKind::Cpu;
        auto ovSess = Engine::loadModel(model, ovOpts);

        SessionOptions ortOpts;
        ortOpts.backendPreference = "onnxruntime";
        ortOpts.devicePreference = DeviceKind::Cpu;
        auto ortSess = Engine::loadModel(model, ortOpts);

        QCOMPARE(ovSess->backendId(), std::string("openvino"));
        QCOMPARE(ortSess->backendId(), std::string("onnxruntime"));

        auto input = Tensor::makeFloat32({1, 3, 640, 640}, 128.0f);
        auto ovOut = ovSess->run({{"", input}}, {"cls_8"});
        auto ortOut = ortSess->run({{"", input}}, {"cls_8"});

        QCOMPARE(ovOut.size(), static_cast<std::size_t>(1));
        QCOMPARE(ortOut.size(), static_cast<std::size_t>(1));
        QCOMPARE(ovOut[0].second.elementCount(), ortOut[0].second.elementCount());

        // Verify numerical parity between OpenVINO and ONNX Runtime on the exact same ONNX file!
        double maxDiff = 0.0;
        const float *a = ovOut[0].second.floatData();
        const float *b = ortOut[0].second.floatData();
        for (std::size_t k = 0; k < ovOut[0].second.elementCount(); ++k) {
            maxDiff = std::max(maxDiff, static_cast<double>(std::abs(a[k] - b[k])));
        }
        QVERIFY2(maxDiff < 1e-3, qPrintable(QStringLiteral("maxDiff=%1").arg(maxDiff)));
    }
};

QTEST_MAIN(TestKdeInference)
#include "test_kde_inference.moc"
