#include <QApplication>
#include <QMainWindow>
#include <QTimer>
#include <memory>

#include "multi_channel_panel.h"
#include "state_store.h"
#include "worker.h"

int main(int argc, char** argv) {
    QApplication app(argc, argv);

    const int num_channels = 128;
    auto state = std::make_shared<app::StateStore>(num_channels);
    app::Worker worker(state, num_channels);

    QMainWindow win;
    win.setWindowTitle(QStringLiteral("Intan 1024 通道实时 Spike 分选监控系统 (C++/Qt)"));
    auto* panel = new app::MultiChannelPanel(state, &win);
    win.setCentralWidget(panel);
    win.resize(1400, 900);
    win.show();

    worker.start();
    win.setWindowTitle(QStringLiteral("Intan 实时 Spike 分选 (C++/Qt) — ")
                       + QString::fromStdString(worker.status()));

    QTimer timer;
    QObject::connect(&timer, &QTimer::timeout, panel, &app::MultiChannelPanel::refresh);
    timer.start(200);

    int ret = app.exec();
    worker.stop();
    return ret;
}
