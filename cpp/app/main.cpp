#include <QApplication>
#include <QMainWindow>
#include <QTabWidget>
#include <QTimer>
#include <memory>

#include "multi_channel_panel.h"
#include "single_channel_panel.h"
#include "state_store.h"
#include "worker.h"

int main(int argc, char** argv) {
    QApplication app(argc, argv);

    const int num_channels = 128;
    auto state = std::make_shared<app::StateStore>(num_channels);
    app::Worker worker(state, num_channels);

    QMainWindow win;
    win.setWindowTitle(QStringLiteral("Intan 1024 通道实时 Spike 分选监控系统 (C++/Qt)"));

    auto* tabs = new QTabWidget(&win);
    auto* multi = new app::MultiChannelPanel(state, tabs);
    auto* single = new app::SingleChannelPanel(state, tabs);
    tabs->addTab(multi, QStringLiteral("多通道视图"));
    tabs->addTab(single, QStringLiteral("单通道视图"));
    win.setCentralWidget(tabs);
    win.resize(1400, 900);
    win.show();

    worker.start();
    win.setWindowTitle(QStringLiteral("Intan 实时 Spike 分选 (C++/Qt) — ")
                       + QString::fromStdString(worker.status()));

    QTimer timer;
    QObject::connect(&timer, &QTimer::timeout, [&]() {
        multi->refresh();
        single->refresh();
    });
    timer.start(200);

    int ret = app.exec();
    worker.stop();
    return ret;
}
