/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include <kde_inference/engine.h>

#include <iostream>

int main()
{
    const auto backends = KdeInference::Engine::listBackends();
    std::cout << "Discovered " << backends.size() << " inference backend plugin(s):\n";
    for (const auto &b : backends) {
        std::cout << "  - " << b.id << " (" << b.displayName << "):";
        for (const auto &prov : b.providers) {
            std::cout << ' ' << prov;
        }
        std::cout << '\n';
    }

    const auto modelPath = KdeInference::Engine::resolveModel("face-yunet", "vision/face_detection_yunet_2023mar.onnx");
    if (!std::filesystem::exists(modelPath)) {
        std::cout << "Install a model into " << KdeInference::Engine::sharedModelsRoot() << " to run inference.\n";
        return 0;
    }

    KdeInference::SessionOptions opts;
    opts.backendPreference = "auto";
    opts.devicePreference = KdeInference::DeviceKind::Auto;
    opts.cacheDir = KdeInference::Engine::defaultCacheDir();

    auto session = KdeInference::Engine::loadModel(modelPath, opts);
    std::cout << "Loaded " << modelPath.filename() << " on " << session->activeDeviceLabel() << '\n';

    auto input = KdeInference::Tensor::makeFloat32({1, 3, 640, 640}, 0.0f);
    auto outputs = session->run({{"", input}});
    std::cout << "Inference succeeded with " << outputs.size() << " output tensor(s).\n";
    return 0;
}
