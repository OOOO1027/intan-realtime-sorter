#include <QApplication>
#include <QTimer>
#include <QString>
#include <cstring>
#include <cstdio>

#include "main_window.h"

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    app::MainWindow win;
    win.show();

    QString shot_path;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--shot") == 0 && i + 1 < argc) shot_path = argv[i + 1];
    if (!shot_path.isEmpty()) {
        QTimer::singleShot(4000, &app, [&]() {
            QPixmap pm = win.grab();
            bool ok = pm.save(shot_path);
            std::fprintf(stderr, "[shot] null=%d saved=%d path=%s\n", pm.isNull(), ok,
                         shot_path.toUtf8().constData());
            app.quit();
        });
    }
    return app.exec();
}
