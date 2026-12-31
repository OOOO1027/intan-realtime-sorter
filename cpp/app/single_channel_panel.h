// Qt 单通道视图（对应 Python TDTSnapsWorkbench）：左统计 + 连续波形条 +
// 叠加波形/特征散点并排 + 底部 unit 行（横向滚动）。
#ifndef APP_SINGLE_CHANNEL_PANEL_H
#define APP_SINGLE_CHANNEL_PANEL_H

#include <QWidget>
#include <QPixmap>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "state_store.h"

class QComboBox;
class QLabel;
class QScrollArea;
class QHBoxLayout;
class QFrame;

namespace app {

class TracePlot : public QWidget {
    Q_OBJECT
public:
    explicit TracePlot(QWidget* parent = nullptr);
    void set_trace(std::vector<float> trace, float threshold);
protected:
    void paintEvent(QPaintEvent* event) override;
private:
    std::vector<float> trace_;
    float threshold_ = -50.0f;
};

class OverlayPlot : public QWidget {
    Q_OBJECT
public:
    explicit OverlayPlot(QWidget* parent = nullptr);
    void set_waves(std::vector<std::shared_ptr<const SpikeRecord>> waves);
    void set_threshold(float t) { threshold_ = t; }
protected:
    void paintEvent(QPaintEvent* event) override;
private:
    std::vector<std::shared_ptr<const SpikeRecord>> waves_;
    float threshold_ = -50.0f;
};

class FeaturePlot : public QWidget {
    Q_OBJECT
public:
    explicit FeaturePlot(QWidget* parent = nullptr);
    void set_waves(std::vector<std::shared_ptr<const SpikeRecord>> waves);
protected:
    void paintEvent(QPaintEvent* event) override;
private:
    std::vector<std::shared_ptr<const SpikeRecord>> waves_;
};

class SingleChannelPanel : public QWidget {
    Q_OBJECT
public:
    explicit SingleChannelPanel(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh();
    void set_threshold(float uv) { threshold_ = uv; }
    void set_channel(int ch);

private slots:
    void on_channel_changed(int index);

private:
    void rebuild_unit_row();
    void update_unit_box(int uid, const std::vector<std::shared_ptr<const SpikeRecord>>& ws,
                         int64_t count, int64_t total);

    struct UnitBox { QFrame* box; QLabel* wave; QLabel* stats; };
    std::shared_ptr<StateStore> state_;
    QComboBox* channel_combo_;
    QLabel* abnormal_label_;
    TracePlot* trace_;
    OverlayPlot* overlay_;
    FeaturePlot* feature_;
    QWidget* unit_container_;
    QHBoxLayout* unit_layout_;
    std::map<std::string, QLabel*> stat_values_;
    std::map<int, UnitBox> unit_boxes_;
    int channel_ = 0;
    float threshold_ = -50.0f;
};

}  // namespace app

#endif  // APP_SINGLE_CHANNEL_PANEL_H
