// Qt 逐通道视图（对应 Python HeatmapOverviewPanel + ChannelSpikePanel）：
// 左侧通道活动热图（自适应网格/发放率上色/通道号+单元徽章/点击选通道）+ 筛选工具栏；
// 右侧每通道一行（叠加波形 | PCA 特征散点 | 各 unit 波形小窗）。
#ifndef APP_ROW_VIEW_PANEL_H
#define APP_ROW_VIEW_PANEL_H

#include <QWidget>
#include <QElapsedTimer>
#include <map>
#include <memory>
#include <set>
#include <vector>

#include "state_store.h"

class QLabel;
class QLineEdit;
class QPushButton;
class QScrollArea;
class QComboBox;
class QHBoxLayout;
class QVBoxLayout;

namespace app {

class HeatmapCanvas : public QWidget {
    Q_OBJECT
public:
    explicit HeatmapCanvas(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh();
    void set_active(const std::vector<int>& chans);
signals:
    void channelClicked(int ch, bool shift);
protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
private:
    int channel_at(const QPoint& pos) const;
    std::shared_ptr<StateStore> state_;
    std::vector<float> rates_;
    std::vector<int> units_;
    std::set<int> active_;
    int cols_ = 8, rows_ = 4;
};

// 行内叠加波形（绘制控件）
class RowOverlay : public QWidget {
    Q_OBJECT
public:
    explicit RowOverlay(QWidget* parent = nullptr);
    void set_data(std::vector<std::shared_ptr<const SpikeRecord>> waves, float threshold);
protected:
    void paintEvent(QPaintEvent* event) override;
private:
    std::vector<std::shared_ptr<const SpikeRecord>> waves_;
    float threshold_ = -50.0f;
};

// 行内特征散点（绘制控件）
class RowFeature : public QWidget {
    Q_OBJECT
public:
    explicit RowFeature(QWidget* parent = nullptr);
    void set_data(std::vector<std::shared_ptr<const SpikeRecord>> waves);
protected:
    void paintEvent(QPaintEvent* event) override;
private:
    std::vector<std::shared_ptr<const SpikeRecord>> waves_;
};

// 单个 unit 小窗（绘制控件）
class RowUnitPane : public QWidget {
    Q_OBJECT
public:
    explicit RowUnitPane(QWidget* parent = nullptr);
    void set_data(int uid, int64_t count, std::vector<std::shared_ptr<const SpikeRecord>> waves,
                  float threshold);
protected:
    void paintEvent(QPaintEvent* event) override;
private:
    int uid_ = 0;
    int64_t count_ = 0;
    std::vector<std::shared_ptr<const SpikeRecord>> waves_;
    float threshold_ = -50.0f;
};

// 一行通道：头 + 叠加 | 特征 | unit 横向滚动区
class ChannelRow : public QWidget {
    Q_OBJECT
public:
    explicit ChannelRow(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh(int ch, float threshold);
private:
    std::shared_ptr<StateStore> state_;
    QLabel* header_;
    RowOverlay* overlay_;
    RowFeature* feature_;
    QScrollArea* unit_scroll_;
    QWidget* unit_container_;
    QHBoxLayout* unit_layout_;
    std::map<int, RowUnitPane*> panes_;
};

class ChannelRows : public QWidget {
    Q_OBJECT
public:
    explicit ChannelRows(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh();
    void set_channels(std::vector<int> chans);
    void set_default_count(int n) { default_count_ = n; }
    void set_threshold(float t) { threshold_ = t; }
private:
    void rebuild();
    std::shared_ptr<StateStore> state_;
    QVBoxLayout* layout_;
    std::vector<ChannelRow*> rows_;
    std::vector<int> chans_;
    int default_count_ = 32;
    float threshold_ = -50.0f;
};

class RowViewPanel : public QWidget {
    Q_OBJECT
public:
    explicit RowViewPanel(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh();
    void set_threshold(float t) { rows_->set_threshold(t); }
private slots:
    void on_top16();
    void on_top32();
    void on_sorted_only();
    void on_reset();
    void on_grid_changed(int index);
    void on_heatmap_clicked(int ch, bool shift);
private:
    void apply_filter();
    std::shared_ptr<StateStore> state_;
    HeatmapCanvas* heatmap_;
    ChannelRows* rows_;
    QLabel* title_;
    QLabel* summary_;
    QLabel* hint_;
    QComboBox* grid_combo_;
    int top_n_ = 0;
    int grid_size_ = 32;
    QElapsedTimer refresh_timer_;
    bool sorted_only_ = false;
    bool click_select_ = false;
    std::vector<int> clicked_channels_;
    std::vector<int> shown_;
};

}  // namespace app

#endif  // APP_ROW_VIEW_PANEL_H
