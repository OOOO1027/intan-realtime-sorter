#include <QApplication>
#include <QLabel>
#include <QMainWindow>
#include <QVBoxLayout>
#include <QWidget>

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    QMainWindow win;
    win.setWindowTitle(QStringLiteral("Intan 实时 Spike 分选 (C++/Qt)"));
    auto* central = new QWidget(&win);
    auto* layout = new QVBoxLayout(central);
    auto* label = new QLabel(QStringLiteral("C++/Qt 骨架已运行 — 分选核心与视图待接入"), central);
    label->setAlignment(Qt::AlignCenter);
    layout->addWidget(label);
    win.setCentralWidget(central);
    win.resize(1200, 800);
    win.show();
    return app.exec();
}
