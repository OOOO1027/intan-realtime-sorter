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
    return QStringLiteral(
        "QMainWindow, QWidget { background-color: #F0F0F0; color: #000000; }"
        "QLabel { background: transparent; color: #000000; }"
        "QComboBox, QSpinBox, QDoubleSpinBox { background: #F5F5F5; border: 1px solid #C8C8C8;"
        "  border-radius: 3px; padding: 2px 4px; color: #000000; }"
        "QPushButton { background: #EBEBEB; border: 1px solid #C8C8C8; border-radius: 3px;"
        "  padding: 4px 10px; color: #000000; }"
        "QPushButton:hover { border-color: #0067C0; }"
        "QPushButton#PrimaryButton { background: #0067C0; color: #FFFFFF; border: none; }"
        "QTabWidget::pane { border: 1px solid #C8C8C8; }"
        "QTabBar::tab { background: #E3E3E3; padding: 6px 14px; border: 1px solid #C8C8C8; }"
        "QTabBar::tab:selected { background: #F0F0F0; border-bottom: 2px solid #0067C0; }"
        "QStatusBar { background: #E3E3E3; color: #555555; }"
        "QCheckBox { color: #000000; }"
    );
}

}  // namespace app::theme

#endif  // APP_THEME_H
