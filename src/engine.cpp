/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "kde_inference/engine.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

namespace fs = std::filesystem;

namespace KdeInference
{

namespace
{

struct LoadedPlugin {
    void *dlHandle = nullptr;
    BackendPlugin *instance = nullptr;
    DestroyBackendFn destroyFn = nullptr;
    BackendInfo cachedInfo;
};

std::string toLower(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string envOr(const char *key, const std::string &fallback)
{
    if (const char *v = std::getenv(key); v && *v) {
        return std::string(v);
    }
    return fallback;
}

std::vector<fs::path> pluginSearchDirs()
{
    std::vector<fs::path> dirs;
    if (const char *envDir = std::getenv("KDE_INFERENCE_PLUGIN_DIR"); envDir && *envDir) {
        dirs.emplace_back(envDir);
    }
    // Never fall back to world-writable /tmp for dlopen() plugin discovery when HOME is unset.
    if (const char *homeEnv = std::getenv("HOME"); homeEnv && *homeEnv) {
        const fs::path home(homeEnv);
        dirs.push_back(home / ".local" / "lib" / "kde-inference" / "plugins");
        dirs.push_back(home / ".local" / "lib64" / "kde-inference" / "plugins");
    }
#ifdef KDE_INFERENCE_INSTALL_PLUGIN_DIR
    dirs.emplace_back(KDE_INFERENCE_INSTALL_PLUGIN_DIR);
#endif
    dirs.emplace_back("/usr/local/lib/kde-inference/plugins");
    dirs.emplace_back("/usr/lib/kde-inference/plugins");
    dirs.emplace_back("/usr/lib64/kde-inference/plugins");
    return dirs;
}

std::vector<std::shared_ptr<LoadedPlugin>> &pluginRegistry()
{
    static std::mutex mtx;
    static bool initialized = false;
    // Intentionally immortal registry: avoids static destruction order inversion with dlopen'd
    // OpenVINO/ONNX Runtime internal thread pools at process exit.
    static auto *plugins = new std::vector<std::shared_ptr<LoadedPlugin>>();

    std::lock_guard<std::mutex> lock(mtx);
    if (initialized) {
        return *plugins;
    }
    initialized = true;

    std::unordered_set<std::string> seenIds;
    std::unordered_set<std::string> seenDirs;

    for (const auto &dir : pluginSearchDirs()) {
        std::error_code ec;
        if (!fs::exists(dir, ec) || ec || !fs::is_directory(dir, ec) || ec) continue;
        const std::string canonDir = fs::weakly_canonical(dir, ec).string();
        if (!seenDirs.insert(canonDir).second) continue;

        for (const auto &ent : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (!ent.is_regular_file(ec) || ec) continue;
            const fs::path p = ent.path();
            if (p.extension() != ".so") continue;

            void *handle = ::dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (!handle) {
                std::cerr << "[kde-inference] Skipping plugin " << p.filename().string()
                          << ": " << (::dlerror() ? ::dlerror() : "dlopen failed") << "\n";
                continue;
            }
            auto createFn = reinterpret_cast<CreateBackendFn>(::dlsym(handle, "kde_inference_create_backend"));
            auto destroyFn = reinterpret_cast<DestroyBackendFn>(::dlsym(handle, "kde_inference_destroy_backend"));
            if (!createFn || !destroyFn) {
                ::dlclose(handle);
                continue;
            }
            BackendPlugin *inst = createFn();
            if (!inst || inst->abiVersion() != kBackendAbiVersion) {
                if (inst) destroyFn(inst);
                ::dlclose(handle);
                continue;
            }
            BackendInfo info = inst->info();
            if (!seenIds.insert(info.id).second) {
                destroyFn(inst);
                ::dlclose(handle);
                continue;
            }
            auto lp = std::make_shared<LoadedPlugin>();
            lp->dlHandle = handle;
            lp->instance = inst;
            lp->destroyFn = destroyFn;
            lp->cachedInfo = std::move(info);
            plugins->push_back(std::move(lp));
        }
    }

    std::sort(plugins->begin(), plugins->end(), [](const auto &a, const auto &b) {
        return a->cachedInfo.priority > b->cachedInfo.priority;
    });
    return *plugins;
}

bool hasDevice(const BackendInfo &info, DeviceKind dev)
{
    if (dev == DeviceKind::Auto) return !info.devices.empty();
    return std::find(info.devices.begin(), info.devices.end(), dev) != info.devices.end();
}

} // namespace

fs::path Engine::sharedModelsRoot()
{
    const std::string xdg = envOr("XDG_DATA_HOME", "");
    if (!xdg.empty()) return fs::path(xdg) / "ai-models";
    if (const char *homeEnv = std::getenv("HOME"); homeEnv && *homeEnv) {
        return fs::path(homeEnv) / ".local" / "share" / "ai-models";
    }
    return fs::path("/usr/share/ai-models");
}

fs::path Engine::defaultCacheDir()
{
    const std::string xdg = envOr("XDG_CACHE_HOME", "");
    if (!xdg.empty()) return fs::path(xdg) / "kde-inference";
    if (const char *homeEnv = std::getenv("HOME"); homeEnv && *homeEnv) {
        return fs::path(homeEnv) / ".cache" / "kde-inference";
    }
    return {};
}

std::vector<BackendInfo> Engine::listBackends()
{
    std::vector<BackendInfo> out;
    for (const auto &p : pluginRegistry()) {
        out.push_back(p->cachedInfo);
    }
    return out;
}

std::unique_ptr<Session> Engine::loadModel(const fs::path &modelPath, const SessionOptions &options)
{
    std::error_code ec;
    if (modelPath.empty() || !fs::exists(modelPath, ec) || ec) {
        throw std::runtime_error("Model file not found: " + modelPath.string());
    }

    const std::string ext = toLower(modelPath.extension().string());
    const std::string wantedBackend = toLower(options.backendPreference);
    SessionOptions eff = options;
    if (eff.cacheDir.empty()) {
        eff.cacheDir = defaultCacheDir();
    }

    const auto &plugins = pluginRegistry();
    if (plugins.empty()) {
        throw std::runtime_error("No kde-inference backend plugins found (install openvino or onnxruntime plugin)");
    }

    // Build ordered candidate list:
    // - explicit backend if requested,
    // - otherwise prefer backends that actually expose the requested device (NPU/GPU) before CPU-only backends.
    std::vector<std::shared_ptr<LoadedPlugin>> candidates;
    for (const auto &p : plugins) {
        if (!p->instance->supportsExtension(ext)) continue;
        if (!wantedBackend.empty() && wantedBackend != "auto") {
            if (toLower(p->cachedInfo.id) == wantedBackend) {
                candidates.push_back(p);
            }
        } else {
            candidates.push_back(p);
        }
    }

    if (candidates.empty()) {
        throw std::runtime_error("No kde-inference backend matches backend='" + options.backendPreference +
                                 "' and extension='" + ext + "'");
    }

    if (wantedBackend.empty() || wantedBackend == "auto") {
        std::stable_sort(candidates.begin(), candidates.end(), [&](const auto &a, const auto &b) {
            const bool aHasReq = hasDevice(a->cachedInfo, eff.devicePreference);
            const bool bHasReq = hasDevice(b->cachedInfo, eff.devicePreference);
            if (aHasReq != bHasReq) return aHasReq;
            const bool aHasAccel = hasDevice(a->cachedInfo, DeviceKind::Npu) || hasDevice(a->cachedInfo, DeviceKind::Gpu);
            const bool bHasAccel = hasDevice(b->cachedInfo, DeviceKind::Npu) || hasDevice(b->cachedInfo, DeviceKind::Gpu);
            if (eff.devicePreference == DeviceKind::Auto && aHasAccel != bHasAccel) {
                return aHasAccel;
            }
            return a->cachedInfo.priority > b->cachedInfo.priority;
        });
    }

    std::string lastErr;
    for (const auto &p : candidates) {
        try {
            return p->instance->loadModel(modelPath, eff);
        } catch (const std::exception &e) {
            lastErr = p->cachedInfo.id + ": " + e.what();
            std::cerr << "[kde-inference] Backend " << p->cachedInfo.id
                      << " failed for " << modelPath.filename().string()
                      << " (" << e.what() << "), trying next backend...\n";
        }
    }
    throw std::runtime_error("All kde-inference backends failed: " + lastErr);
}

} // namespace KdeInference
