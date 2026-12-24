// Qt 逐通道视图（对应 Python HeatmapOverviewPanel + ChannelSpikePanel）：
// 左侧通道活动热图（自适应网格/发放率上色/通道号+单元徽章/点击选通道）+ 筛选工具栏；
// 右侧每通道一行（叠加波形 | PCA 特征散点 | 各 unit 波形小窗）。
#ifndef APP_ROW_VIEW_PANEL_H
#define APP_ROW_VIEW_PANEL_H

#include <QWidget>
#include <memory>
#include <vector>

#include "state_store.h"

class QLabel;
class QLineEdit;
class QPushButton;
class QScrollArea;

namespace app {

class HeatmapCanvas : public QWidget {
    Q_OBJECT
public:
    explicit HeatmapCanvas(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh();
signals:
    void channelClicked(int ch);
protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
private:
    int channel_at(const QPoint& pos) const;
    std::shared_ptr<StateStore> state_;
    std::vector<float> rates_;
    std::vector<int> units_;
    int cols_ = 8, rows_ = 4;
};

class ChannelRows : public QWidget {
    Q_OBJECT
public:
    explicit ChannelRows(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh();
    void set_channels(std::vector<int> chans);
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
signals:
    void channelSelected(int ch);
private slots:
    void on_search();
    void on_top16();
    void on_top32();
    void on_sorted_only();
    void on_reset();
private:
    void apply_filter();
    std::shared_ptr<StateStore> state_;
    HeatmapCanvas* heatmap_;
    ChannelRows* rows_;
    QLabel* title_;
    QLabel* summary_;
    QLabel* hint_;
    QLineEdit* search_;
    QString search_text_;
    int top_n_ = 0;
    bool sorted_only_ = false;
};

}  // namespace app

#endif  // APP_ROW_VIEW_PANEL_H