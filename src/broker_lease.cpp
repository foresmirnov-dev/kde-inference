/*
    SPDX-FileCopyrightText: 2026 kde-inference contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "kde_inference/engine.h"

#include <QDBusConnection>
#include <QDBusConnectionInterface>
#include <QDBusMessage>
#include <QDBusReply>
#include <QEventLoop>
#include <QThread>
#include <QTimer>

#include <atomic>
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

/**
 * Isolated worker QObject living on a private QThread with its own QDBusConnection.
 * Waits for org.local.NpuBroker1.LeaseGranted without ever calling
 * QCoreApplication::processEvents() on the caller's (potentially GUI) thread.
 */
class LeaseWaiter : public QObject
{
    Q_OBJECT
public:
    LeaseWaiter(qulonglong leaseId, QString connName, QEventLoop *loop)
        : m_leaseId(leaseId)
        , m_connName(std::move(connName))
        , m_loop(loop)
    {
    }

    bool granted() const { return m_granted; }

public Q_SLOTS:
    void onLeaseGranted(qulonglong leaseId)
    {
        if (leaseId == m_leaseId) {
            m_granted = true;
            if (m_loop) {
                m_loop->quit();
            }
        }
    }

    void sendHeartbeat()
    {
        auto bus = QDBusConnection(m_connName);
        if (!bus.isConnected()) {
            if (m_loop) m_loop->quit();
            return;
        }
        QDBusMessage hb = QDBusMessage::createMethodCall(kService, kPath, kService, QStringLiteral("Heartbeat"));
        hb << m_leaseId;
        QDBusReply<bool> r = bus.call(hb, QDBus::Block, 1000);
        if (!r.isValid() || !r.value()) {
            m_alive = false;
            if (m_loop) m_loop->quit();
        }
    }

    bool isAlive() const { return m_alive; }

private:
    qulonglong m_leaseId = 0;
    QString m_connName;
    QEventLoop *m_loop = nullptr;
    bool m_granted = false;
    bool m_alive = true;
};

class LeaseWaitThread : public QThread
{
public:
    explicit LeaseWaitThread(qulonglong leaseId)
        : m_leaseId(leaseId)
    {
    }

    bool wasGranted() const { return m_granted.load(std::memory_order_acquire); }
    bool leaseLost() const { return m_leaseLost.load(std::memory_order_acquire); }

protected:
    void run() override
    {
        static std::atomic<quint64> s_seq{0};
        const QString connName = QStringLiteral("kde-inference-lease-%1-%2")
                                     .arg(::getpid())
                                     .arg(s_seq.fetch_add(1, std::memory_order_relaxed));

        QDBusConnection bus = QDBusConnection::connectToBus(QDBusConnection::SessionBus, connName);
        if (!bus.isConnected()) {
            QDBusConnection::disconnectFromBus(connName);
            return;
        }

        QEventLoop localLoop;
        LeaseWaiter waiter(m_leaseId, connName, &localLoop);
        bus.connect(kService, kPath, kService, QStringLiteral("LeaseGranted"),
                    &waiter, SLOT(onLeaseGranted(qulonglong)));

        QTimer hbTimer;
        hbTimer.setInterval(4000);
        QObject::connect(&hbTimer, &QTimer::timeout, &waiter, &LeaseWaiter::sendHeartbeat);
        hbTimer.start();

        QTimer timeoutTimer;
        timeoutTimer.setSingleShot(true);
        timeoutTimer.setInterval(60000);
        QObject::connect(&timeoutTimer, &QTimer::timeout, &localLoop, &QEventLoop::quit);
        timeoutTimer.start();

        localLoop.exec();

        hbTimer.stop();
        timeoutTimer.stop();
        bus.disconnect(kService, kPath, kService, QStringLiteral("LeaseGranted"),
                       &waiter, SLOT(onLeaseGranted(qulonglong)));
        QDBusConnection::disconnectFromBus(connName);

        m_granted.store(waiter.granted(), std::memory_order_release);
        m_leaseLost.store(!waiter.isAlive(), std::memory_order_release);
    }

private:
    qulonglong m_leaseId = 0;
    std::atomic<bool> m_granted{false};
    std::atomic<bool> m_leaseLost{false};
};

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
        // Wait on an isolated private D-Bus thread instead of pumping the caller's Qt event loop.
        LeaseWaitThread waitThread(m_leaseId);
        waitThread.start();
        waitThread.wait();
        if (waitThread.leaseLost()) {
            m_leaseId = 0;
            release();
            return false;
        }
        if (!waitThread.wasGranted()) {
            release();
            return false;
        }
        m_granted.store(true, std::memory_order_release);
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

#include "broker_lease.moc"
