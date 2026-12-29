/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "kde_inference/engine.h"
#include "kde_inference/plugin_c_abi.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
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
    const KdeInferencePluginVTable *vtable = nullptr;
    KdeInferBackendHandle *backend = nullptr;
    BackendInfo cachedInfo;

    ~LoadedPlugin()
    {
        if (backend && vtable && vtable->destroy_backend) {
            vtable->destroy_backend(backend);
            backend = nullptr;
        }
        if (dlHandle) {
            ::dlclose(dlHandle);
            dlHandle = nullptr;
        }
    }
};

std::string toLower(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string trim(std::string s)
{
    auto isSpace = [](unsigned char c) { return std::isspace(c) != 0; };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), [&](unsigned char c) { return !isSpace(c); }));
    s.erase(std::find_if(s.rbegin(), s.rend(), [&](unsigned char c) { return !isSpace(c); }).base(), s.end());
    return s;
}

std::string envOr(const char *key, const std::string &fallback)
{
    if (const char *v = std::getenv(key); v && *v) {
        return std::string(v);
    }
    return fallback;
}

DeviceKind fromCDeviceKind(KdeInferDeviceKind d) noexcept
{
    switch (d) {
    case KDE_INFER_DEVICE_AUTO: return DeviceKind::Auto;
    case KDE_INFER_DEVICE_NPU: return DeviceKind::Npu;
    case KDE_INFER_DEVICE_GPU: return DeviceKind::Gpu;
    case KDE_INFER_DEVICE_CPU: return DeviceKind::Cpu;
    }
    return DeviceKind::Cpu;
}

KdeInferDeviceKind toCDeviceKind(DeviceKind d) noexcept
{
    switch (d) {
    case DeviceKind::Auto: return KDE_INFER_DEVICE_AUTO;
    case DeviceKind::Npu: return KDE_INFER_DEVICE_NPU;
    case DeviceKind::Gpu: return KDE_INFER_DEVICE_GPU;
    case DeviceKind::Cpu: return KDE_INFER_DEVICE_CPU;
    }
    return KDE_INFER_DEVICE_AUTO;
}

ElementType fromCElementType(KdeInferElementType t) noexcept
{
    switch (t) {
    case KDE_INFER_ELEMENT_F32: return ElementType::Float32;
    case KDE_INFER_ELEMENT_F16: return ElementType::Float16;
    case KDE_INFER_ELEMENT_BF16: return ElementType::BFloat16;
    case KDE_INFER_ELEMENT_I64: return ElementType::Int64;
    case KDE_INFER_ELEMENT_I32: return ElementType::Int32;
    case KDE_INFER_ELEMENT_I16: return ElementType::Int16;
    case KDE_INFER_ELEMENT_I8: return ElementType::Int8;
    case KDE_INFER_ELEMENT_U8: return ElementType::UInt8;
    case KDE_INFER_ELEMENT_BOOL: return ElementType::Bool;
    }
    return ElementType::Float32;
}

KdeInferElementType toCElementType(ElementType t) noexcept
{
    switch (t) {
    case ElementType::Float32: return KDE_INFER_ELEMENT_F32;
    case ElementType::Float16: return KDE_INFER_ELEMENT_F16;
    case ElementType::BFloat16: return KDE_INFER_ELEMENT_BF16;
    case ElementType::Int64: return KDE_INFER_ELEMENT_I64;
    case ElementType::Int32: return KDE_INFER_ELEMENT_I32;
    case ElementType::Int16: return KDE_INFER_ELEMENT_I16;
    case ElementType::Int8: return KDE_INFER_ELEMENT_I8;
    case ElementType::UInt8: return KDE_INFER_ELEMENT_U8;
    case ElementType::Bool: return KDE_INFER_ELEMENT_BOOL;
    }
    return KDE_INFER_ELEMENT_F32;
}

struct LocalAiPreferences {
    DeviceKind preferredDevice = DeviceKind::Auto;
    std::string preferredBackend = "auto";
};

fs::path resolveConfigDir()
{
    const std::string xdgCfg = envOr("XDG_CONFIG_HOME", "");
    if (!xdgCfg.empty()) {
        return fs::path(xdgCfg);
    }
    if (const char *homeEnv = std::getenv("HOME"); homeEnv && *homeEnv) {
        return fs::path(homeEnv) / ".config";
    }
    return {};
}

LocalAiPreferences readLocalAiConfig()
{
    LocalAiPreferences prefs;
    const fs::path cfgDir = resolveConfigDir();
    if (cfgDir.empty()) {
        return prefs;
    }

    // Primary KConfig file (~/.config/kde-local-airc) with fallback to ~/.config/kde-local-ai.conf.
    std::error_code ec;
    fs::path cfgPath = cfgDir / "kde-local-airc";
    if (!fs::exists(cfgPath, ec) || ec) {
        ec.clear();
        cfgPath = cfgDir / "kde-local-ai.conf";
        if (!fs::exists(cfgPath, ec) || ec) {
            return prefs;
        }
    }

    std::ifstream in(cfgPath);
    if (!in.is_open()) {
        return prefs;
    }

    bool inInferenceSection = false;
    std::string line;
    while (std::getline(in, line)) {
        const std::string trimmed = trim(line);
        if (trimmed.empty() || trimmed[0] == '#' || trimmed[0] == ';') {
            continue;
        }
        if (trimmed.front() == '[' && trimmed.back() == ']') {
            const std::string section = trim(trimmed.substr(1, trimmed.size() - 2));
            inInferenceSection = (section == "Inference");
            continue;
        }
        if (!inInferenceSection) {
            continue;
        }
        const auto eq = trimmed.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string key = trim(trimmed.substr(0, eq));
        std::string val = trim(trimmed.substr(eq + 1));
        if (val.size() >= 2 &&
            ((val.front() == '"' && val.back() == '"') ||
             (val.front() == '\'' && val.back() == '\''))) {
            val = trim(val.substr(1, val.size() - 2));
        }
        if (key == "PreferredDevice") {
            prefs.preferredDevice = parseDeviceKind(toLower(val));
        } else if (key == "PreferredBackend") {
            const std::string low = toLower(val);
            if (!low.empty()) {
                prefs.preferredBackend = low;
            }
        }
    }
    return prefs;
}

DeviceKind resolveEffectiveDevice(DeviceKind requested, const LocalAiPreferences &cfg)
{
    if (requested != DeviceKind::Auto) {
        return requested;
    }
    if (const char *envDev = std::getenv("KDE_INFERENCE_DEVICE"); envDev && *envDev) {
        return parseDeviceKind(toLower(trim(envDev)));
    }
    return cfg.preferredDevice;
}

std::string resolveEffectiveBackend(const std::string &requested, const LocalAiPreferences &cfg)
{
    const std::string low = toLower(trim(requested));
    if (!low.empty() && low != "auto") {
        return low;
    }
    if (const char *envBackend = std::getenv("KDE_INFERENCE_BACKEND"); envBackend && *envBackend) {
        const std::string envLow = toLower(trim(envBackend));
        if (!envLow.empty()) {
            return envLow;
        }
    }
    return cfg.preferredBackend;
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

bool validateVTable(const KdeInferencePluginVTable *vt, const std::string &filename)
{
    if (!vt) {
        std::cerr << "[kde-inference] Rejecting plugin " << filename
                  << ": " << KDE_INFERENCE_PLUGIN_ENTRY_SYMBOL << "() returned null vtable\n";
        return false;
    }
    if (vt->abi_version != KDE_INFERENCE_PLUGIN_ABI_VERSION) {
        std::cerr << "[kde-inference] Rejecting incompatible plugin " << filename
                  << ": abi_version=" << vt->abi_version
                  << " (expected " << KDE_INFERENCE_PLUGIN_ABI_VERSION << ")\n";
        return false;
    }
    if (vt->struct_size < sizeof(KdeInferencePluginVTable)) {
        std::cerr << "[kde-inference] Rejecting incompatible plugin " << filename
                  << ": struct_size=" << vt->struct_size
                  << " (expected >= " << sizeof(KdeInferencePluginVTable) << ")\n";
        return false;
    }
    if (!vt->backend_id || !*vt->backend_id || !vt->display_name ||
        !vt->create_backend || !vt->destroy_backend || !vt->supports_extension ||
        !vt->list_devices || !vt->create_session || !vt->destroy_session ||
        !vt->get_session_info || !vt->run_session || !vt->free_outputs) {
        std::cerr << "[kde-inference] Rejecting malformed plugin " << filename
                  << ": incomplete KdeInferencePluginVTable (missing required callback)\n";
        return false;
    }
    return true;
}

std::vector<std::shared_ptr<LoadedPlugin>> &pluginRegistry()
{
    static std::mutex mtx;
    static bool initialized = false;
    // Registry holds shared_ptr<LoadedPlugin>; each CAbiSession also retains a shared_ptr<LoadedPlugin>
    // so plugin code/handles are guaranteed to outlive every active Session regardless of teardown order.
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
                const char *err = ::dlerror();
                std::cerr << "[kde-inference] Skipping plugin " << p.filename().string()
                          << ": " << (err ? err : "dlopen failed") << "\n";
                continue;
            }
            auto entryFn = reinterpret_cast<KdeInferencePluginEntryFn>(
                ::dlsym(handle, KDE_INFERENCE_PLUGIN_ENTRY_SYMBOL));
            if (!entryFn) {
                std::cerr << "[kde-inference] Skipping plugin " << p.filename().string()
                          << ": missing symbol '" << KDE_INFERENCE_PLUGIN_ENTRY_SYMBOL << "'\n";
                ::dlclose(handle);
                continue;
            }
            const KdeInferencePluginVTable *vt = entryFn();
            if (!validateVTable(vt, p.filename().string())) {
                ::dlclose(handle);
                continue;
            }
            if (seenIds.count(vt->backend_id) > 0) {
                ::dlclose(handle);
                continue;
            }

            KdeInferBackendHandle *backend = nullptr;
            KdeInferStatus st = vt->create_backend(&backend);
            if (st.code != KDE_INFER_OK || !backend) {
                std::cerr << "[kde-inference] Failed to initialize plugin " << vt->backend_id
                          << " (" << p.filename().string() << "): "
                          << (st.err_buf[0] ? st.err_buf : "create_backend failed") << "\n";
                ::dlclose(handle);
                continue;
            }

            KdeInferDeviceList devList{};
            devList.struct_size = sizeof(devList);
            st = vt->list_devices(backend, &devList);
            if (st.code != KDE_INFER_OK) {
                std::cerr << "[kde-inference] Failed to query devices for plugin " << vt->backend_id
                          << ": " << (st.err_buf[0] ? st.err_buf : "list_devices failed") << "\n";
                vt->destroy_backend(backend);
                ::dlclose(handle);
                continue;
            }

            BackendInfo info;
            info.id = vt->backend_id;
            info.displayName = vt->display_name;
            info.priority = vt->priority;
            const uint32_t devCount = std::min<uint32_t>(devList.device_count, KDE_INFER_MAX_DEVICES);
            for (uint32_t i = 0; i < devCount; ++i) {
                info.devices.push_back(fromCDeviceKind(devList.devices[i]));
            }
            const uint32_t provCount = std::min<uint32_t>(devList.provider_count, KDE_INFER_MAX_PROVIDERS);
            for (uint32_t i = 0; i < provCount; ++i) {
                devList.providers[i][KDE_INFER_MAX_NAME_LEN - 1] = '\0';
                info.providers.emplace_back(devList.providers[i]);
            }

            seenIds.insert(info.id);
            auto lp = std::make_shared<LoadedPlugin>();
            lp->dlHandle = handle;
            lp->vtable = vt;
            lp->backend = backend;
            lp->cachedInfo = std::move(info);
            plugins->push_back(std::move(lp));
        }
    }

    std::sort(plugins->begin(), plugins->end(), [](const auto &a, const auto &b) {
        return a->cachedInfo.priority > b->cachedInfo.priority;
    });
    return *plugins;
}

class CAbiSession final : public Session
{
public:
    CAbiSession(std::shared_ptr<LoadedPlugin> plugin, KdeInferSessionHandle *handle)
        : m_plugin(std::move(plugin))
        , m_handle(handle)
    {
        KdeInferSessionInfo info{};
        info.struct_size = sizeof(info);
        const KdeInferStatus st = m_plugin->vtable->get_session_info(m_handle, &info);
        if (st.code != KDE_INFER_OK) {
            m_plugin->vtable->destroy_session(m_handle);
            m_handle = nullptr;
            throw std::runtime_error(st.err_buf[0] ? st.err_buf : "get_session_info failed");
        }
        m_activeDevice = fromCDeviceKind(info.active_device);
        m_activeDeviceLabel = info.active_device_label ? info.active_device_label : m_plugin->cachedInfo.id;
        m_compileSeconds = info.compile_seconds;

        m_inputs.reserve(info.input_count);
        for (std::size_t i = 0; i < info.input_count; ++i) {
            const auto &s = info.inputs[i];
            TensorSpec ts;
            ts.name = s.name ? s.name : "";
            ts.type = fromCElementType(s.type);
            if (s.shape && s.rank > 0) {
                ts.shape.assign(s.shape, s.shape + s.rank);
            }
            m_inputs.push_back(std::move(ts));
        }

        m_outputs.reserve(info.output_count);
        for (std::size_t i = 0; i < info.output_count; ++i) {
            const auto &s = info.outputs[i];
            TensorSpec ts;
            ts.name = s.name ? s.name : "";
            ts.type = fromCElementType(s.type);
            if (s.shape && s.rank > 0) {
                ts.shape.assign(s.shape, s.shape + s.rank);
            }
            m_outputs.push_back(std::move(ts));
        }
    }

    ~CAbiSession() override
    {
        if (m_handle && m_plugin && m_plugin->vtable && m_plugin->vtable->destroy_session) {
            m_plugin->vtable->destroy_session(m_handle);
            m_handle = nullptr;
        }
    }

    std::string backendId() const override { return m_plugin->cachedInfo.id; }
    DeviceKind activeDevice() const override { return m_activeDevice; }
    std::string activeDeviceLabel() const override { return m_activeDeviceLabel; }
    double compileSeconds() const override { return m_compileSeconds; }
    std::vector<TensorSpec> inputs() const override { return m_inputs; }
    std::vector<TensorSpec> outputs() const override { return m_outputs; }

    std::vector<NamedTensor> run(const std::vector<NamedTensor> &inputs,
                                 const std::vector<std::string> &outputNames) override
    {
        std::vector<KdeInferTensorView> cInputs;
        cInputs.reserve(inputs.size());
        for (const auto &[name, tensor] : inputs) {
            KdeInferTensorView v{};
            v.name = name.empty() ? nullptr : name.c_str();
            v.type = toCElementType(tensor.type);
            v.shape = tensor.shape.empty() ? nullptr : tensor.shape.data();
            v.rank = tensor.shape.size();
            v.data = tensor.bytes.empty() ? nullptr : tensor.bytes.data();
            v.byte_size = tensor.bytes.size();
            cInputs.push_back(v);
        }

        std::vector<const char *> cOutNames;
        cOutNames.reserve(outputNames.size());
        for (const auto &n : outputNames) {
            cOutNames.push_back(n.c_str());
        }

        KdeInferTensorView *rawOutputs = nullptr;
        std::size_t rawCount = 0;
        const KdeInferStatus st = m_plugin->vtable->run_session(
            m_handle,
            cInputs.empty() ? nullptr : cInputs.data(),
            cInputs.size(),
            cOutNames.empty() ? nullptr : cOutNames.data(),
            cOutNames.size(),
            &rawOutputs,
            &rawCount);

        // Always release outputs through the plugin's free_outputs() callback (never host free()).
        struct OutputGuard {
            const KdeInferencePluginVTable *vt;
            KdeInferSessionHandle *sess;
            KdeInferTensorView *outs;
            std::size_t cnt;
            ~OutputGuard()
            {
                if (outs && vt && vt->free_outputs) {
                    vt->free_outputs(sess, outs, cnt);
                }
            }
        } guard{m_plugin->vtable, m_handle, rawOutputs, rawCount};

        if (st.code != KDE_INFER_OK) {
            throw std::runtime_error(st.err_buf[0] ? st.err_buf : "Plugin run_session failed");
        }

        std::vector<NamedTensor> results;
        results.reserve(rawCount);
        for (std::size_t i = 0; i < rawCount; ++i) {
            const auto &rv = rawOutputs[i];
            Tensor t;
            t.type = fromCElementType(rv.type);
            if (rv.shape && rv.rank > 0) {
                t.shape.assign(rv.shape, rv.shape + rv.rank);
            }
            if (rv.data && rv.byte_size > 0) {
                t.bytes.resize(rv.byte_size);
                std::memcpy(t.bytes.data(), rv.data, rv.byte_size);
            }
            results.emplace_back(rv.name ? rv.name : "", std::move(t));
        }
        return results;
    }

private:
    std::shared_ptr<LoadedPlugin> m_plugin;
    KdeInferSessionHandle *m_handle = nullptr;
    DeviceKind m_activeDevice = DeviceKind::Cpu;
    std::string m_activeDeviceLabel;
    double m_compileSeconds = 0.0;
    std::vector<TensorSpec> m_inputs;
    std::vector<TensorSpec> m_outputs;
};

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
    const LocalAiPreferences cfg = readLocalAiConfig();
    const std::string wantedBackend = resolveEffectiveBackend(options.backendPreference, cfg);
    SessionOptions eff = options;
    eff.backendPreference = wantedBackend;
    eff.devicePreference = resolveEffectiveDevice(options.devicePreference, cfg);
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
        if (!p->vtable->supports_extension(p->backend, ext.c_str())) continue;
        if (!wantedBackend.empty() && wantedBackend != "auto") {
            if (toLower(p->cachedInfo.id) == wantedBackend) {
                candidates.push_back(p);
            }
        } else {
            candidates.push_back(p);
        }
    }

    if (candidates.empty()) {
        throw std::runtime_error("No kde-inference backend matches backend='" + wantedBackend +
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

    const std::string modelPathStr = modelPath.string();
    const std::string cacheDirStr = eff.cacheDir.string();
    std::vector<KdeInferStaticShape> cShapes;
    cShapes.reserve(eff.staticInputShapes.size());
    for (const auto &[name, dims] : eff.staticInputShapes) {
        cShapes.push_back(KdeInferStaticShape{
            name.empty() ? nullptr : name.c_str(),
            dims.empty() ? nullptr : dims.data(),
            dims.size(),
        });
    }

    KdeInferSessionOptions cOpts{};
    cOpts.struct_size = sizeof(cOpts);
    cOpts.device_preference = toCDeviceKind(eff.devicePreference);
    cOpts.cache_dir = cacheDirStr.empty() ? nullptr : cacheDirStr.c_str();
    cOpts.static_shapes = cShapes.empty() ? nullptr : cShapes.data();
    cOpts.static_shape_count = cShapes.size();
    cOpts.intra_op_threads = eff.intraOpThreads;
    cOpts.flags = eff.preferFloat32 ? KDE_INFER_SESSION_FLAG_PREFER_FLOAT32 : KDE_INFER_SESSION_FLAG_NONE;

    std::string lastErr;
    for (const auto &p : candidates) {
        KdeInferSessionHandle *sessHandle = nullptr;
        const KdeInferStatus st = p->vtable->create_session(p->backend, modelPathStr.c_str(), &cOpts, &sessHandle);
        if (st.code == KDE_INFER_OK && sessHandle) {
            try {
                return std::make_unique<CAbiSession>(p, sessHandle);
            } catch (const std::exception &e) {
                lastErr = p->cachedInfo.id + ": " + e.what();
                std::cerr << "[kde-inference] Backend " << p->cachedInfo.id
                          << " session init failed for " << modelPath.filename().string()
                          << " (" << e.what() << "), trying next backend...\n";
            }
        } else {
            const std::string errText = st.err_buf[0] ? st.err_buf : "create_session failed";
            lastErr = p->cachedInfo.id + ": " + errText;
            std::cerr << "[kde-inference] Backend " << p->cachedInfo.id
                      << " failed for " << modelPath.filename().string()
                      << " (" << errText << "), trying next backend...\n";
        }
    }
    throw std::runtime_error("All kde-inference backends failed: " + lastErr);
}

} // namespace KdeInference
