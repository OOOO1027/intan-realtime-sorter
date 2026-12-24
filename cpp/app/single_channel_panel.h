// Qt 单通道视图：通道选择 + 叠加波形图（按 unit 上色）+ 单元统计。
#ifndef APP_SINGLE_CHANNEL_PANEL_H
#define APP_SINGLE_CHANNEL_PANEL_H

#include <QWidget>
#include <memory>
#include <vector>

#include "state_store.h"

class QComboBox;
class QLabel;

namespace app {

class OverlayPlot : public QWidget {
    Q_OBJECT
public:
    explicit OverlayPlot(QWidget* parent = nullptr);
    void set_waves(std::vector<LabeledWave> waves);
protected:
    void paintEvent(QPaintEvent* event) override;
private:
    std::vector<LabeledWave> waves_;
};

class SingleChannelPanel : public QWidget {
    Q_OBJECT
public:
    explicit SingleChannelPanel(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh();

private slots:
    void on_channel_changed(int index);

private:
    std::shared_ptr<StateStore> state_;
    QComboBox* channel_combo_;
    QLabel* stats_label_;
    OverlayPlot* plot_;
    int channel_ = 0;
};

}  // namespace app

#endif  // APP_SINGLE_CHANNEL_PANEL_H
