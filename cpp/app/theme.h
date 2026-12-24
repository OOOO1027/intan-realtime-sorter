// Qt 主题（对应 Python theme.py）：浅色窗口 + 黑底绘图 + unit 调色板。
#ifndef APP_THEME_H
#define APP_THEME_H

#include <QColor>
#include <QString>

namespace app::theme {

inline const QString BG_DARK = "#F0F0F0";
inline const QString BG_PLOT = "#000000";
inline const QString BORDER_COLOR = "#C8C8C8";
inline const QString PLOT_FG = "#D0D0D0";
inline const QString PLOT_MUTED = "#9A9A9A";
inline const QString PLOT_BORDER = "#8A8A8A";
inline const QString TEXT_PRIMARY = "#000000";
inline const QString TEXT_MUTED = "#555555";
inline const QString ACCENT_PRIMARY = "#0067C0";
inline const QString ACCENT_DANGER = "#C42B1C";

inline QColor unit_color(int uid) {
    static const char* palette[] = {
        "#787878",  // 0 灰
        "#E8B000", "#E53935", "#00ACC1", "#43A047",
        "#EC407A", "#FB8C00", "#9C27B0", "#26A69A",
    };
    if (uid < 0) uid = 0;
    return QColor(QString(palette[uid % 9]));
}

inline QString light_stylesheet() {
    return QStringLiteral(R"(
QMainWindow, QDialog, QWidget {
    background-color: #F0F0F0;
    color: #000000;
    font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
    font-size: 12px;
}
QFrame#ControlBar, QFrame#PanelCard {
    background-color: #E3E3E3;
    border: 1px solid #C8C8C8;
    border-radius: 6px;
}
QTabWidget::pane {
    border: 1px solid #C8C8C8;
    border-radius: 6px;
    background-color: #E3E3E3;
}
QTabWidget#RightTabs::pane {
    border: 1px solid #C8C8C8;
    border-radius: 6px;
    background-color: #000000;
}
QTabBar::tab {
    background-color: #E9E9E9;
    color: #333333;
    border: 1px solid #C8C8C8;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    padding: 5px 14px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #E3E3E3;
    color: #000000;
    border-color: #0067C0;
    font-weight: 600;
}
QLabel { background: transparent; color: #000000; }
QLabel#MutedLabel { color: #555555; }
QCheckBox { background-color: #E3E3E3; color: #000000; }
QPushButton {
    background-color: #F5F5F5;
    color: #000000;
    border: 1px solid #ADADAD;
    border-radius: 4px;
    padding: 4px 10px;
    min-height: 22px;
}
QPushButton:hover { border-color: #0078D7; background-color: #E5F1FB; }
QPushButton:pressed { background-color: #CCE8FF; }
QPushButton:disabled { color: #888888; background-color: #F0F0F0; border-color: #DDDDDD; }
QPushButton#PrimaryButton { background-color: #F5F5F5; border-color: #0078D7; font-weight: 600; }
QPushButton#PrimaryButton:hover { background-color: #CCE8FF; }
QPushButton#CalibrateButton { background-color: #F5F5F5; border-color: #B35A00; font-weight: 600; }
QPushButton#CalibrateButton:hover { background-color: #FFE8A3; }
QLineEdit, QDoubleSpinBox, QSpinBox {
    background-color: #F5F5F5;
    color: #000000;
    border: 1px solid #ADADAD;
    border-radius: 4px;
    padding: 3px 8px;
    min-height: 22px;
}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus { border-color: #0078D7; }
QComboBox {
    background-color: #F5F5F5;
    color: #000000;
    border: 1px solid #ADADAD;
    border-radius: 4px;
    padding: 3px 8px;
    min-height: 22px;
}
QComboBox:focus { border-color: #0078D7; }
QComboBox QAbstractItemView {
    background-color: #F5F5F5;
    color: #000000;
    selection-background-color: #CCE8FF;
    selection-color: #000000;
    border: 1px solid #C8C8C8;
}
QScrollArea { border: none; background-color: #F0F0F0; }
QScrollBar:vertical { background: #F0F0F0; width: 11px; margin: 2px 1px; border: none; }
QScrollBar::handle:vertical { background: #C6C6C6; min-height: 32px; border-radius: 5px; margin: 2px; }
QScrollBar::handle:vertical:hover { background: #A0A0A0; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; background: transparent; border: none; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollBar:horizontal { background: #F0F0F0; height: 11px; margin: 1px 2px; border: none; }
QScrollBar::handle:horizontal { background: #C6C6C6; min-width: 32px; border-radius: 5px; margin: 2px; }
QScrollBar::handle:horizontal:hover { background: #A0A0A0; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; background: transparent; border: none; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }
QStatusBar { background-color: #F0F0F0; color: #000000; border-top: 1px solid #C8C8C8; }
QStatusBar QLabel { padding: 0 8px; }
QSplitter::handle { background-color: #C8C8C8; }
QToolTip { color: #000000; background-color: #F5F5F5; border: 1px solid #ADADAD; padding: 3px 5px; }
)");
}

}  // namespace app::theme

#endif  // APP_THEME_H
