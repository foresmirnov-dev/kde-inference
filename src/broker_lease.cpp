/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "kde_inference/engine.h"

#include <QCoreApplication>
#include <QDBusConnection>
#include <QDBusConnectionInterface>
#include <QDBusMessage>
#include <QDBusReply>
#include <QElapsedTimer>
#include <QThread>

#include <iostream>
#include <unistd.h>

namespace fs = std::filesystem;

namespace KdeInference
{

namespace
{
const QString kService = QStringLiteral("org.local.NpuBroker1");
const QString kPath = QStringLiteral("/org/local/NpuBroker1");

bool safeExists(const fs::path &p)
{
    std::error_code ec;
    return !p.empty() && fs::exists(p, ec) && !ec;
}
} // namespace

fs::path Engine::resolveModel(const std::string &modelId, const std::string &fallbackRelPath)
{
    auto bus = QDBusConnection::sessionBus();
    if (bus.isConnected() && bus.interface() && bus.interface()->isServiceRegistered(kService)) {
        QDBusMessage msg = QDBusMessage::createMethodCall(kService, kPath, kService, QStringLiteral("ResolveModel"));
        msg << QString::fromStdString(modelId);
        QDBusMessage reply = bus.call(msg, QDBus::Block, 1000);
        if (reply.type() == QDBusMessage::ReplyMessage && reply.arguments().size() >= 4 &&
            reply.arguments().at(3).toBool()) {
            const fs::path resolved(reply.arguments().at(0).toString().toStdString());
            if (safeExists(resolved)) {
                return resolved;
            }
        }
    }

    if (!fallbackRelPath.empty()) {
        for (const fs::path &cand : {
                 sharedModelsRoot() / fallbackRelPath,
                 fs::path("/usr/local/share/ai-models") / fallbackRelPath,
                 fs::path("/usr/share/ai-models") / fallbackRelPath,
             }) {
            if (safeExists(cand)) {
                return cand;
            }
        }
    }
    return {};
}

AcceleratorLease::AcceleratorLease(QObject *parent) : QObject(parent) {}
AcceleratorLease::~AcceleratorLease() { release(); }

bool AcceleratorLease::acquire(const QString &client, const QString &priority, quint32 estMemMb)
{
    if (m_leaseId != 0) {
        release();
    }
    auto bus = QDBusConnection::sessionBus();
    // Safe no-op when no optional NPU broker daemon is running on the system:
    // allow callers (e.g. kfilemetadata-ai-ocr) to run inference directly instead of failing.
    if (!bus.isConnected() || !bus.interface() || !bus.interface()->isServiceRegistered(kService)) {
        m_granted.store(true, std::memory_order_release);
        return true;
    }

    if (!m_connected) {
        bus.connect(kService, kPath, kService, QStringLiteral("LeaseGranted"), this,
                    SLOT(onLeaseGranted(qulonglong)));
        m_connected = true;
    }

    QDBusMessage msg = QDBusMessage::createMethodCall(kService, kPath, kService, QStringLiteral("AcquireLease"));
    msg << client << priority << estMemMb << static_cast<quint32>(::getpid()) << static_cast<quint32>(120000);
    QDBusMessage reply = bus.call(msg, QDBus::Block, 1500);
    if (reply.type() != QDBusMessage::ReplyMessage || reply.arguments().size() < 2) {
        release();
        return false;
    }

    m_leaseId = reply.arguments().at(0).toULongLong();
    const QString status = reply.arguments().at(1).toString();
    if (m_leaseId == 0) {
        release();
        return false;
    }
    m_granted.store(status == QLatin1String("granted"), std::memory_order_release);

    if (!m_granted.load(std::memory_order_acquire)) {
        QElapsedTimer hbTimer;
        QElapsedTimer waitTimer;
        hbTimer.start();
        waitTimer.start();
        while (!m_granted.load(std::memory_order_acquire)) {
            if (waitTimer.elapsed() >= 60000) {
                release();
                return false;
            }
            QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents, 50);
            QThread::msleep(20);
            if (hbTimer.elapsed() >= 4000) {
                hbTimer.restart();
                QDBusMessage hb = QDBusMessage::createMethodCall(kService, kPath, kService, QStringLiteral("Heartbeat"));
                hb << m_leaseId;
                QDBusReply<bool> r = bus.call(hb, QDBus::Block, 1000);
                if (!r.isValid() || !r.value()) {
                    m_leaseId = 0;
                    release();
                    return false;
                }
            }
        }
    }
    return true;
}

void AcceleratorLease::heartbeat()
{
    if (m_leaseId == 0) return;
    auto bus = QDBusConnection::sessionBus();
    if (!bus.isConnected()) return;
    QDBusMessage hb = QDBusMessage::createMethodCall(kService, kPath, kService, QStringLiteral("Heartbeat"));
    hb << m_leaseId;
    bus.call(hb, QDBus::NoBlock);
}

void AcceleratorLease::release()
{
    auto bus = QDBusConnection::sessionBus();
    if (m_leaseId != 0) {
        QDBusMessage rel = QDBusMessage::createMethodCall(kService, kPath, kService, QStringLiteral("ReleaseLease"));
        rel << m_leaseId;
        bus.call(rel, QDBus::Block, 400);
        m_leaseId = 0;
    }
    if (m_connected) {
        bus.disconnect(kService, kPath, kService, QStringLiteral("LeaseGranted"), this,
                       SLOT(onLeaseGranted(qulonglong)));
        m_connected = false;
    }
    m_granted.store(false, std::memory_order_release);
}

void AcceleratorLease::onLeaseGranted(qulonglong leaseId)
{
    if (leaseId == m_leaseId) {
        m_granted.store(true, std::memory_order_release);
    }
}

} // namespace KdeInference
