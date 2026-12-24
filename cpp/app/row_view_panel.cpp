#include "row_view_panel.h"
#include "theme.h"

#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QScrollArea>
#include <QSplitter>
#include <QVBoxLayout>
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace app {

HeatmapWidget::HeatmapWidget(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {
    setMinimumWidth(200);
    setMaximumWidth(320);
}

void HeatmapWidget::refresh() {
    int n = state_->num_channels();
    counts_.assign(n, 0);
    for (int ch = 0; ch < n; ++ch)
        counts_[ch] = static_cast<int>(state_->channel_waveforms(ch, 60).size());
    update();
}

void HeatmapWidget::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(theme::BG_PLOT));
    p.setPen(QColor(theme::PLOT_MUTED));
    p.setFont(QFont("Microsoft YaHei", 10));
    p.drawText(8, 18, QStringLiteral("通道活动热图"));
    int n = static_cast<int>(counts_.size());
    if (n == 0) return;
    const int cols = 8;
    const int top = 28, margin = 6;
    float cw = (width() - 2.0f * margin - (cols - 1) * 2) / cols;
    float chh = cw;
    int maxc = *std::max_element(counts_.begin(), counts_.end());
    maxc = std::max(1, maxc);
    for (int i = 0; i < n; ++i) {
        int r = i / cols, c = i % cols;
        float x = margin + c * (cw + 2);
        float y = top + r * (chh + 2);
        if (y + chh > height()) break;
        float t = counts_[i] / float(maxc);
        QColor col(static_cast<int>(30 + 200 * t), static_cast<int>(60 * (1 - t)),
                   static_cast<int>(200 * (1 - t)));
        p.fillRect(QRectF(x, y, cw, chh), col);
    }
}

ChannelRows::ChannelRows(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {}

void ChannelRows::refresh() { update(); }

void ChannelRows::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(theme::BG_PLOT));
    int n = std::min(16, state_->num_channels());
    const int row_h = 46;
    const int label_w = 60;
    p.setFont(QFont("Microsoft YaHei", 8));
    for (int ch = 0; ch < n; ++ch) {
        int y = ch * row_h;
        if (y + row_h > height()) break;
        p.setPen(QColor(theme::PLOT_MUTED));
        p.drawText(4, y + row_h / 2 + 4, QString("Ch-%1").arg(ch, 3, 10, QChar('0')));
        p.setPen(QColor(40, 40, 40));
        p.drawLine(label_w, y + row_h - 1, width(), y + row_h - 1);
        auto waves = state_->channel_waveforms(ch, 20);
        float scale = 1.0f;
        for (const auto& w : waves)
            for (float v : w.waveform) scale = std::max(scale, std::fabs(v));
        float mid = y + row_h / 2.0f;
        float amp = row_h / 2.0f - 3;
        for (const auto& w : waves) {
            QColor c = theme::unit_color(w.unit_id);
            c.setAlpha(150);
            p.setPen(c);
            int W = static_cast<int>(w.waveform.size());
            for (int i = 1; i < W; ++i) {
                float x0 = label_w + (width() - label_w - 4) * (i - 1) / float(W - 1);
                float x1 = label_w + (width() - label_w - 4) * i / float(W - 1);
                p.drawLine(QPointF(x0, mid - amp * w.waveform[i - 1] / scale),
                           QPointF(x1, mid - amp * w.waveform[i] / scale));
            }
        }
    }
}

RowViewPanel::RowViewPanel(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    auto* splitter = new QSplitter(Qt::Horizontal, this);
    heatmap_ = new HeatmapWidget(state_, splitter);
    auto* scroll = new QScrollArea(splitter);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    rows_ = new ChannelRows(state_, scroll);
    rows_->setMinimumHeight(740);
    scroll->setWidget(rows_);
    splitter->addWidget(heatmap_);
    splitter->addWidget(scroll);
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 4);
    splitter->setSizes({200, 920});
    root->addWidget(splitter, 1);
}

void RowViewPanel::refresh() {
    heatmap_->refresh();
    rows_->refresh();
}

}  // namespace app
