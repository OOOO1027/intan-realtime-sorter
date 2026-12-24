#include "single_channel_panel.h"

#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QVBoxLayout>
#include <algorithm>
#include <cmath>
#include <map>

namespace app {

namespace {
QColor unit_color(int uid) {
    static const QColor palette[] = {
        QColor(120, 120, 120), QColor(255, 180, 0), QColor(0, 200, 220),
        QColor(230, 70, 70), QColor(120, 220, 90), QColor(180, 120, 255),
        QColor(255, 120, 180), QColor(160, 200, 255),
    };
    if (uid < 0) uid = 0;
    return palette[uid % 8];
}
}  // namespace

OverlayPlot::OverlayPlot(QWidget* parent) : QWidget(parent) {
    setMinimumSize(400, 300);
}

void OverlayPlot::set_waves(std::vector<LabeledWave> waves) {
    waves_ = std::move(waves);
    update();
}

void OverlayPlot::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(0, 0, 0));
    const int left = 50, right = width() - 15, top = 15, bottom = height() - 30;
    p.setPen(QColor(80, 80, 80));
    p.drawRect(left, top, right - left, bottom - top);
    p.setPen(QColor(160, 160, 160));
    p.setFont(QFont("Microsoft YaHei", 9));
    if (waves_.empty()) {
        p.drawText(rect(), Qt::AlignCenter, QStringLiteral("该通道暂无分选波形"));
        return;
    }
    float scale = 1.0f;
    for (const auto& w : waves_)
        for (float v : w.waveform) scale = std::max(scale, std::fabs(v));
    const float mid = (top + bottom) / 2.0f;
    const float amp = (bottom - top) / 2.0f - 4;
    int W = static_cast<int>(waves_.front().waveform.size());
    // 波形叠加（按 unit 上色）
    for (const auto& w : waves_) {
        QColor c = unit_color(w.unit_id);
        c.setAlpha(150);
        p.setPen(c);
        int n = static_cast<int>(w.waveform.size());
        for (int i = 1; i < n; ++i) {
            float x0 = left + (right - left) * (i - 1) / float(W - 1);
            float x1 = left + (right - left) * i / float(W - 1);
            float y0 = mid - amp * (w.waveform[i - 1] / scale);
            float y1 = mid - amp * (w.waveform[i] / scale);
            p.drawLine(QPointF(x0, y0), QPointF(x1, y1));
        }
    }
    // 坐标标注
    p.setPen(QColor(160, 160, 160));
    p.drawText(left, height() - 8, QStringLiteral("0 ms"));
    p.drawText(right - 40, height() - 8, QStringLiteral("2 ms"));
    p.drawText(5, top + 10, QString("+%1 µV").arg(scale, 0, 'f', 0));
    p.drawText(5, bottom, QString("-%1 µV").arg(scale, 0, 'f', 0));
}

SingleChannelPanel::SingleChannelPanel(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(8, 8, 8, 8);
    root->setSpacing(6);

    auto* top = new QHBoxLayout();
    auto* ch_label = new QLabel(QStringLiteral("通道:"), this);
    ch_label->setStyleSheet("color:#ddd;");
    channel_combo_ = new QComboBox(this);
    for (int i = 0; i < state_->num_channels(); ++i)
        channel_combo_->addItem(QString("Ch-%1").arg(i, 3, 10, QChar('0')));
    stats_label_ = new QLabel(this);
    stats_label_->setStyleSheet("color:#999; font-size:12px;");
    top->addWidget(ch_label);
    top->addWidget(channel_combo_);
    top->addSpacing(20);
    top->addWidget(stats_label_);
    top->addStretch(1);
    root->addLayout(top);

    plot_ = new OverlayPlot(this);
    root->addWidget(plot_, 1);

    connect(channel_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &SingleChannelPanel::on_channel_changed);
}

void SingleChannelPanel::on_channel_changed(int index) {
    channel_ = index;
    refresh();
}

void SingleChannelPanel::refresh() {
    // 通道数可能因 RHX 变化，同步 combo。
    if (channel_combo_->count() != state_->num_channels()) {
        channel_combo_->blockSignals(true);
        channel_combo_->clear();
        for (int i = 0; i < state_->num_channels(); ++i)
            channel_combo_->addItem(QString("Ch-%1").arg(i, 3, 10, QChar('0')));
        channel_combo_->blockSignals(false);
    }
    auto waves = state_->channel_waveforms(channel_, 60);
    plot_->set_waves(waves);
    std::map<int, int> unit_count;
    for (const auto& w : waves) unit_count[w.unit_id]++;
    int units = 0;
    for (const auto& kv : unit_count) if (kv.first > 0) units++;
    stats_label_->setText(QStringLiteral("近期波形 %1 条 · 已分选单元 %2 · 总 spike %3")
                              .arg(waves.size()).arg(units).arg(state_->total_spikes()));
}

}  // namespace app
