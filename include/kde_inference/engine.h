/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include "backend_plugin.h"

#include <QObject>
#include <QString>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace KdeInference
{

/// Main vendor-neutral entry point for KDE applications.
class Engine
{
public:
    /// Discover all installed backend plugins (.so) and their live hardware capabilities.
    static std::vector<BackendInfo> listBackends();

    /// Load a standard .onnx (or backend-supported) model with automatic cross-vendor selection
    /// and graceful fallback to CPU.
    static std::unique_ptr<Session> loadModel(const std::filesystem::path &modelPath,
                                              const SessionOptions &options = {});

    /// Resolve a hardware-agnostic model path from the shared XDG catalog (~/.local/share/ai-models/)
    /// via D-Bus broker when available, with safe local XDG fallback.
    static std::filesystem::path resolveModel(const std::string &modelId,
                                              const std::string &fallbackRelPath = {});

    static std::filesystem::path sharedModelsRoot();
    static std::filesystem::path defaultCacheDir();
};

/// Optional RAII priority lease against the local accelerator broker (org.local.NpuBroker1).
/// Safe no-op when no broker daemon is running.
class AcceleratorLease : public QObject
{
    Q_OBJECT
public:
    explicit AcceleratorLease(QObject *parent = nullptr);
    ~AcceleratorLease() override;

    bool acquire(const QString &client, const QString &priority, quint32 estMemMb);
    void heartbeat();
    void release();

private Q_SLOTS:
    void onLeaseGranted(qulonglong leaseId);

private:
    qulonglong m_leaseId = 0;
    bool m_connected = false;
    std::atomic<bool> m_granted{false};
};

} // namespace KdeInference
