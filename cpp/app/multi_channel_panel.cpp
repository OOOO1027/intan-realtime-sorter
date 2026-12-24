#include "multi_channel_panel.h"

#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QPushButton>
#include <QVBoxLayout>
#include <algorithm>
#include <cmath>

namespace app {

namespace {
constexpr int kCols = 8;
constexpr int kRows = 8;
constexpr int kGap = 3;
constexpr int kMargin = 3;
constexpr int kTileW = 220;
constexpr int kTileH = 150;

QColor unit_color(int uid) {
    static const QColor palette[] = {
        QColor(120, 120, 120),  // 0 灰
        QColor(255, 180, 0),    // 1 橙黄
        QColor(0, 200, 220),    // 2 青
        QColor(230, 70, 70),    // 3 红
        QColor(120, 220, 90),   // 4 绿
        QColor(180, 120, 255),  // 5 紫
        QColor(255, 120, 180),  // 6 粉
        QColor(160, 200, 255),  // 7 蓝
    };
    if (uid < 0) uid = 0;
    return palette[uid % 8];
}

QImage render_tile(int channel, const std::vector<LabeledWave>& waves) {
    QImage img(kTileW, kTileH, QImage::Format_RGB32);
    img.fill(QColor(0, 0, 0));
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing, false);
    // 通道号
    p.setPen(QColor(180, 180, 180));
    p.setFont(QFont("Microsoft YaHei", 8));
    p.drawText(4, 12, QString("Ch-%1").arg(channel, 3, 10, QChar('0')));
    if (waves.empty()) { p.end(); return img; }
    // 幅值归一化
    float scale = 1.0f;
    for (const auto& w : waves)
        for (float v : w.waveform) scale = std::max(scale, std::fabs(v));
    const int top = 18, bottom = kTileH - 6;
    const float mid = (top + bottom) / 2.0f;
    const float amp = (bottom - top) / 2.0f;
    int W = static_cast<int>(waves.front().waveform.size());
    for (const auto& w : waves) {
        QColor c = unit_color(w.unit_id);
        c.setAlpha(160);
        p.setPen(c);
        int n = static_cast<int>(w.waveform.size());
        for (int i = 1; i < n; ++i) {
            float x0 = 4.0f + (kTileW - 8) * (i - 1) / float(W - 1);
            float x1 = 4.0f + (kTileW - 8) * i / float(W - 1);
            float y0 = mid - amp * (w.waveform[i - 1] / scale);
            float y1 = mid - amp * (w.waveform[i] / scale);
            p.drawLine(QPointF(x0, y0), QPointF(x1, y1));
        }
    }
    p.end();
    return img;
}
}  // namespace

ChannelGrid::ChannelGrid(QWidget* parent) : QWidget(parent) {
    setMinimumSize(400, 300);
}

void ChannelGrid::set_tiles(std::vector<QPixmap> tiles) {
    tiles_ = std::move(tiles);
    update();
}

void ChannelGrid::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(0, 0, 0));
    if (tiles_.empty()) {
        p.setPen(QColor(150, 150, 150));
        p.drawText(rect(), Qt::AlignCenter, QStringLiteral("暂无波形"));
        return;
    }
    const float tw = (width() - 2.0f * kMargin - (kCols - 1) * kGap) / kCols;
    const float th = (height() - 2.0f * kMargin - (kRows - 1) * kGap) / kRows;
    for (int i = 0; i < static_cast<int>(tiles_.size()); ++i) {
        int row = i / kCols, col = i % kCols;
        float left = kMargin + col * (tw + kGap);
        float top = kMargin + row * (th + kGap);
        p.drawPixmap(QRectF(left, top, tw, th), tiles_[i],
                     QRectF(0, 0, tiles_[i].width(), tiles_[i].height()));
    }
}

MultiChannelPanel::MultiChannelPanel(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(4);
    grid_ = new ChannelGrid(this);
    root->addWidget(grid_, 1);

    auto* bar = new QHBoxLayout();
    bar->setSpacing(8);
    page_label_ = new QLabel(this);
    page_label_->setStyleSheet("color:#999; font-size:12px;");
    prev_btn_ = new QPushButton(QStringLiteral("◀ 上一页"), this);
    next_btn_ = new QPushButton(QStringLiteral("下一页 ▶"), this);
    for (auto* b : {prev_btn_, next_btn_})
        b->setStyleSheet("color:#ddd; background:#1e1e1e; border:1px solid #444;"
                         " border-radius:3px; padding:3px 10px; font-size:12px;");
    connect(prev_btn_, &QPushButton::clicked, this, &MultiChannelPanel::prev_page);
    connect(next_btn_, &QPushButton::clicked, this, &MultiChannelPanel::next_page);
    bar->addStretch(1);
    bar->addWidget(page_label_);
    bar->addWidget(prev_btn_);
    bar->addWidget(next_btn_);
    root->addLayout(bar);
}

int MultiChannelPanel::total_pages() const {
    return std::max(1, (state_->num_channels() + kPageSize - 1) / kPageSize);
}

void MultiChannelPanel::prev_page() {
    if (page_ > 0) { page_--; render_page(); }
}

void MultiChannelPanel::next_page() {
    if (page_ < total_pages() - 1) { page_++; render_page(); }
}

void MultiChannelPanel::refresh() { render_page(); }

void MultiChannelPanel::render_page() {
    const int pages = total_pages();
    page_ = std::max(0, std::min(page_, pages - 1));
    const int start = page_ * kPageSize;
    const int total = state_->num_channels();
    const int end = std::min(start + kPageSize, total);
    std::vector<QPixmap> tiles;
    for (int ch = start; ch < end; ++ch) {
        auto waves = state_->channel_waveforms(ch, 30);
        tiles.push_back(QPixmap::fromImage(render_tile(ch, waves)));
    }
    grid_->set_tiles(std::move(tiles));
    page_label_->setText(QStringLiteral("第 %1 / %2 页 · 通道 %3-%4")
                             .arg(page_ + 1).arg(pages).arg(start).arg(std::max(start, end - 1)));
    prev_btn_->setEnabled(page_ > 0);
    next_btn_->setEnabled(page_ < pages - 1);
}

}  // namespace app
