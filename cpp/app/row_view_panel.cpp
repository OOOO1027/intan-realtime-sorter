#include "row_view_panel.h"
#include "theme.h"

#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPainter>
#include <QPushButton>
#include <QScrollArea>
#include <QSplitter>
#include <QVBoxLayout>
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace app {

namespace {
QColor heat_color(float t) {
    // 原版电生理热图色带：白 -> 浅黄 -> 橙 -> 红 -> 深红。
    static const float stops[][4] = {
        {0.00f, 255, 255, 255}, {0.20f, 255, 247, 204}, {0.45f, 254, 217, 118},
        {0.70f, 253, 141, 60}, {0.88f, 227, 26, 28}, {1.00f, 153, 0, 13},
    };
    t = std::max(0.0f, std::min(1.0f, t));
    int i = 0;
    while (i < 5 && t > stops[i + 1][0]) ++i;
    float span = stops[i + 1][0] - stops[i][0];
    float f = span > 0 ? (t - stops[i][0]) / span : 0.0f;
    auto lerp = [&](int c) { return static_cast<int>(stops[i][c] + f * (stops[i + 1][c] - stops[i][c])); };
    return QColor(lerp(1), lerp(2), lerp(3));
}
}  // namespace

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
        p.fillRect(QRectF(x, y, cw, chh), heat_color(t));
    }
}

ChannelRows::ChannelRows(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {}

void ChannelRows::refresh() { update(); }

void ChannelRows::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(theme::BG_PLOT));
    std::vector<int> list = chans_;
    if (list.empty()) {
        int n = std::min(16, state_->num_channels());
        for (int i = 0; i < n; ++i) list.push_back(i);
    }
    const int row_h = 46;
    const int label_w = 60;
    p.setFont(QFont("Microsoft YaHei", 8));
    for (size_t idx = 0; idx < list.size(); ++idx) {
        int ch = list[idx];
        int y = static_cast<int>(idx) * row_h;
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

    // 左侧：工具栏 + 热图
    auto* left = new QWidget(splitter);
    auto* ll = new QVBoxLayout(left);
    ll->setContentsMargins(4, 4, 4, 4); ll->setSpacing(4);
    search_ = new QLineEdit(left);
    search_->setPlaceholderText(QStringLiteral("搜索通道 (如 A-005 / 5)"));
    connect(search_, &QLineEdit::textChanged, this, &RowViewPanel::on_search);
    ll->addWidget(search_);
    auto* btn_row = new QHBoxLayout();
    auto* top_btn = new QPushButton(QStringLiteral("Top 16 活跃"), left);
    auto* reset_btn = new QPushButton(QStringLiteral("全部"), left);
    connect(top_btn, &QPushButton::clicked, this, &RowViewPanel::on_top_n);
    connect(reset_btn, &QPushButton::clicked, this, &RowViewPanel::on_reset);
    btn_row->addWidget(top_btn); btn_row->addWidget(reset_btn);
    ll->addLayout(btn_row);
    heatmap_ = new HeatmapWidget(state_, left);
    ll->addWidget(heatmap_, 1);

    auto* scroll = new QScrollArea(splitter);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    rows_ = new ChannelRows(state_, scroll);
    rows_->setMinimumHeight(740);
    scroll->setWidget(rows_);
    splitter->addWidget(left);
    splitter->addWidget(scroll);
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 4);
    splitter->setSizes({220, 900});
    root->addWidget(splitter, 1);
}

void RowViewPanel::on_search(const QString& text) { search_text_ = text.trimmed(); top_n_ = false; apply_filter(); }
void RowViewPanel::on_top_n() { top_n_ = true; search_text_.clear(); search_->clear(); apply_filter(); }
void RowViewPanel::on_reset() { top_n_ = false; search_text_.clear(); search_->clear(); apply_filter(); }

void RowViewPanel::apply_filter() {
    int n = state_->num_channels();
    std::vector<int> chans;
    if (top_n_) {
        std::vector<std::pair<int, int>> act;
        for (int ch = 0; ch < n; ++ch)
            act.emplace_back(static_cast<int>(state_->channel_waveforms(ch, 60).size()), ch);
        std::sort(act.begin(), act.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < std::min(16, static_cast<int>(act.size())); ++i) chans.push_back(act[i].second);
        std::sort(chans.begin(), chans.end());
    } else if (!search_text_.isEmpty()) {
        bool ok = false;
        int num = search_text_.toInt(&ok);
        for (int ch = 0; ch < n; ++ch) {
            QString name = QString("Ch-%1").arg(ch, 3, 10, QChar('0'));
            if (name.contains(search_text_, Qt::CaseInsensitive) || (ok && ch == num))
                chans.push_back(ch);
        }
    }
    rows_->set_channels(chans);
}

void RowViewPanel::refresh() {
    heatmap_->refresh();
    rows_->refresh();
}

}  // namespace app
