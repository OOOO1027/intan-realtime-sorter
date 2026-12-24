#include <QApplication>
#include <QTimer>
#include <QString>
#include <cstring>

#include "main_window.h"

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    app::MainWindow win;
    win.show();

    QString shot_path;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--shot") == 0 && i + 1 < argc) shot_path = argv[i + 1];
    if (!shot_path.isEmpty()) {
        QTimer::singleShot(3500, [&]() {
            win.grab().save(shot_path);
            app.quit();
        });
    }
    return app.exec();
}
