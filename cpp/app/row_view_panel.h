// Qt 逐通道视图：左侧通道热图（按活动度上色）+ 右侧逐通道 spike 行。
#ifndef APP_ROW_VIEW_PANEL_H
#define APP_ROW_VIEW_PANEL_H

#include <QWidget>
#include <memory>
#include <vector>

#include "state_store.h"

class QLabel;
class QScrollArea;
class QLineEdit;
class QPushButton;

namespace app {

class HeatmapWidget : public QWidget {
    Q_OBJECT
public:
    explicit HeatmapWidget(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh();
protected:
    void paintEvent(QPaintEvent* event) override;
private:
    std::shared_ptr<StateStore> state_;
    std::vector<int> counts_;
};

class ChannelRows : public QWidget {
    Q_OBJECT
public:
    explicit ChannelRows(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh();
    void set_channels(std::vector<int> chans) { chans_ = std::move(chans); update(); }
protected:
    void paintEvent(QPaintEvent* event) override;
private:
    std::shared_ptr<StateStore> state_;
    std::vector<int> chans_;
};

class RowViewPanel : public QWidget {
    Q_OBJECT
public:
    explicit RowViewPanel(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh();
private slots:
    void on_search(const QString& text);
    void on_top_n();
    void on_reset();
private:
    void apply_filter();
    std::shared_ptr<StateStore> state_;
    HeatmapWidget* heatmap_;
    ChannelRows* rows_;
    QLineEdit* search_;
    QString search_text_;
    bool top_n_ = false;
};

}  // namespace app

#endif  // APP_ROW_VIEW_PANEL_H
