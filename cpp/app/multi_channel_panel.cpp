#include "multi_channel_panel.h"
#include "theme.h"

#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QPolygonF>
#include <QPushButton>
#include <QSplitter>
#include <QVBoxLayout>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>

namespace app {

namespace {
constexpr int kCols = 8;
constexpr int kRows = 8;
constexpr int kGap = 0;
constexpr int kMargin = 3;
constexpr int kTileW = 160;
constexpr int kTileH = 110;

QImage render_tile(int channel, const std::vector<std::shared_ptr<const SpikeRecord>>& waves,
                   bool enabled, bool abnormal) {
    QImage img(kTileW, kTileH, QImage::Format_RGB32);
    img.fill(QColor("#0E0E0E"));  // 原版 tile 底色
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing, false);
    if (!enabled) {  // RHX 禁用的通道：暗底 + 灰斜杠，不画波形
        img.fill(QColor("#1A1A1A"));
        p.setPen(QPen(QColor("#5A5A5A"), 1.5));
        p.drawLine(QPointF(4, 4), QPointF(kTileW - 4, kTileH - 4));
        p.end();
        return img;
    }
    if (abnormal) {  // 异常通道：暗底 + 红斜杠，不画波形
        img.fill(QColor("#1A1A1A"));
        p.setPen(QPen(QColor("#E03131"), 1.5));
        p.drawLine(QPointF(4, 4), QPointF(kTileW - 4, kTileH - 4));
        p.end();
        return img;
    }
    if (waves.empty()) { p.end(); return img; }
    float scale = 1.0f;
    for (const auto& w : waves)
        for (float v : w->waveform) scale = std::max(scale, std::fabs(v));
    // 原版几何：usable_w=W-8, usable_h=H-21, center_y=17+usable_h/2, half_h=usable_h*0.43
    const float usable_w = kTileW - 8.0f, usable_h = kTileH - 21.0f;
    const float center_y = 17.0f + usable_h * 0.5f, half_h = usable_h * 0.43f;
    int W = static_cast<int>(waves.front()->waveform.size());
    auto draw_wave = [&](const SpikeRecord& w) {
        int n = static_cast<int>(w.waveform.size());
        QPolygonF poly;
        poly.reserve(n);
        for (int i = 0; i < n; ++i)
            poly << QPointF(4.0f + usable_w * i / float(W - 1),
                            center_y - (w.waveform[i] / scale) * half_h);
        p.drawPolyline(poly);
    };
    // 灰色底层：全部 spike
    p.setPen(QPen(QColor(210, 214, 220, 90), 1.0));
    for (const auto& w : waves) draw_wave(*w);
    // 彩色聚类层：unit>0 叠上面
    for (const auto& w : waves) {
        if (w->unit_id <= 0) continue;
        QColor c = theme::unit_color(w->unit_id); c.setAlpha(200);
        p.setPen(QPen(c, 1.0));
        draw_wave(*w);
    }
    p.end();
    return img;
}
}  // namespace

ChannelGrid::ChannelGrid(QWidget* parent) : QWidget(parent) {
    setMinimumSize(400, 300);
}

void ChannelGrid::set_tiles(std::vector<QPixmap> tiles, std::vector<int> channels) {
    tiles_ = std::move(tiles);
    channels_ = std::move(channels);
    update();
}

void ChannelGrid::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(theme::BG_PLOT));
    if (tiles_.empty()) {
        p.setPen(QColor(theme::PLOT_MUTED));
        p.drawText(rect(), Qt::AlignCenter, QStringLiteral("暂无波形"));
        return;
    }
    const float tw = (width() - 2.0f * kMargin - (kCols - 1) * kGap) / kCols;
    const float th = (height() - 2.0f * kMargin - (kRows - 1) * kGap) / kRows;
    QFont label_font("Microsoft YaHei");
    label_font.setPixelSize(12);
    label_font.setBold(true);
    for (int i = 0; i < static_cast<int>(tiles_.size()); ++i) {
        int row = i / kCols, col = i % kCols;
        float left = kMargin + col * (tw + kGap);
        float top = kMargin + row * (th + kGap);
        p.drawPixmap(QRectF(left, top, tw, th), tiles_[i],
                     QRectF(0, 0, tiles_[i].width(), tiles_[i].height()));
        p.setPen(QColor("#4C4C4C"));
        p.setBrush(Qt::NoBrush);
        p.drawRect(QRectF(left, top, tw, th));
        if (i < static_cast<int>(channels_.size())) {
            p.setFont(label_font);
            p.setPen(QColor(theme::PLOT_FG));
            p.drawText(QRectF(left + 5, top + 1, tw - 10, 15), Qt::AlignLeft | Qt::AlignVCenter,
                       QString::number(channels_[i]));
        }
    }
}

MultiChannelPanel::MultiChannelPanel(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {
    setStyleSheet(QString(
        "QWidget { background-color: %1; color: %2; }"
        "QLabel { background: transparent; color: %2; }"
        "QToolTip { color: #000000; background-color: #F5F5F5; border: 1px solid #ADADAD; padding: 3px 5px; }")
        .arg(theme::BG_PLOT, theme::PLOT_FG));
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(0);

    auto* splitter = new QSplitter(Qt::Horizontal, this);

    // 左侧：全通道统计
    auto* stats_panel = new QWidget(splitter);
    stats_panel->setMinimumWidth(200);
    stats_panel->setMaximumWidth(320);
    stats_panel->setStyleSheet(QString("background-color:%1;").arg(theme::BG_PLOT));
    auto* stats_layout = new QVBoxLayout(stats_panel);
    stats_layout->setContentsMargins(10, 10, 10, 10);
    stats_layout->setSpacing(2);
    auto* title = new QLabel(QStringLiteral("全通道统计"), stats_panel);
    title->setStyleSheet(QString("color:%1; font-size:15px; font-weight:600;").arg(theme::PLOT_MUTED));
    stats_layout->addWidget(title);
    stats_layout->addSpacing(6);
    const std::vector<std::pair<std::string, QString>> specs = {
        {"total_channels", QStringLiteral("通道总数")},
        {"valid_channels", QStringLiteral("有效通道数")},
        {"abnormal_channels", QStringLiteral("异常通道数")},
        {"total_spikes", QStringLiteral("全部通道检测到的 Spike 总数")},
        {"global_noise", QStringLiteral("全局噪声水平")},
        {"global_amplitude", QStringLiteral("全局信号幅值水平")},
        {"global_rms", QStringLiteral("全局 RMS")},
        {"global_snr", QStringLiteral("全局信噪比")},
    };
    for (const auto& kv : specs) {
        auto* name = new QLabel(kv.second, stats_panel);
        name->setWordWrap(true);
        name->setStyleSheet(QString("color:%1; font-size:13px;").arg(theme::PLOT_MUTED));
        bool is_measure = (kv.first == "global_noise" || kv.first == "global_amplitude" ||
                           kv.first == "global_rms" || kv.first == "global_snr");
        auto* value = new QLabel(is_measure ? QStringLiteral("—") : QStringLiteral("0"), stats_panel);
        value->setWordWrap(true);
        value->setStyleSheet(QString("color:%1; font-size:20px; font-weight:600;").arg(theme::PLOT_FG));
        stats_layout->addWidget(name);
        stats_layout->addWidget(value);
        stats_layout->addSpacing(8);
        stat_values_[kv.first] = value;
        stat_labels_[kv.first] = name;
    }
    // 统计描述说明（悬停 tooltip，与原版一致）
    const std::map<std::string, QString> tips = {
        {"global_noise", QStringLiteral("有效通道的连续波形稳健噪声 σ（迭代 MAD 估计）的中位数")},
        {"global_amplitude", QStringLiteral("有效通道 |波形| 的 99 分位幅值取中位数")},
        {"global_rms", QStringLiteral("有效通道波形均方根 RMS=sqrt(mean(x²)) 的中位数")},
        {"global_snr", QStringLiteral("有效通道信噪比 SNR=波形幅值/噪声σ 的中位数")},
        {"valid_channels", QStringLiteral("有效通道：全部采集通道中有连续波形数据的通道")},
        {"abnormal_channels", QStringLiteral("异常通道：噪声 σ 超过全局中位数 3 倍、低于中位数 1/4 或为 0 的有效通道")},
        {"total_spikes", QStringLiteral("全部通道自连接/清除数据以来累计检测到的 Spike 事件数")},
    };
    for (const auto& kv : tips) {
        if (stat_labels_.count(kv.first)) stat_labels_[kv.first]->setToolTip(kv.second);
        if (stat_values_.count(kv.first)) stat_values_[kv.first]->setToolTip(kv.second);
    }
    stats_layout->addStretch(1);

    // 右侧：分页网格
    auto* right = new QWidget(splitter);
    auto* right_layout = new QVBoxLayout(right);
    right_layout->setContentsMargins(0, 0, 0, 0);
    right_layout->setSpacing(4);
    grid_ = new ChannelGrid(right);
    right_layout->addWidget(grid_, 1);
    auto* bar = new QHBoxLayout();
    bar->setSpacing(8);
    page_label_ = new QLabel(right);
    page_label_->setStyleSheet(QString("color:%1; font-size:12px;").arg(theme::PLOT_MUTED));
    prev_btn_ = new QPushButton(QStringLiteral("◀ 上一页"), right);
    next_btn_ = new QPushButton(QStringLiteral("下一页 ▶"), right);
    for (auto* b : {prev_btn_, next_btn_})
        b->setStyleSheet(QString("color:%1; background:#1e1e1e; border:1px solid #444;"
                                 " border-radius:3px; padding:3px 10px; font-size:12px;")
                             .arg(theme::PLOT_FG));
    connect(prev_btn_, &QPushButton::clicked, this, &MultiChannelPanel::prev_page);
    connect(next_btn_, &QPushButton::clicked, this, &MultiChannelPanel::next_page);
    bar->addStretch(1);
    bar->addWidget(page_label_);
    bar->addWidget(prev_btn_);
    bar->addWidget(next_btn_);
    right_layout->addLayout(bar);

    splitter->addWidget(stats_panel);
    splitter->addWidget(right);
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 4);
    splitter->setSizes({200, 920});
    root->addWidget(splitter, 1);
    blit_timer_.start();
    bg_thread_ = std::thread([this] { bg_loop(); });
}

MultiChannelPanel::~MultiChannelPanel() {
    bg_stop_ = true;
    if (bg_thread_.joinable()) bg_thread_.join();
}

int MultiChannelPanel::total_pages() const {
    return std::max(1, (state_->num_channels() + kPageSize - 1) / kPageSize);
}

void MultiChannelPanel::prev_page() { if (page_ > 0) page_--; }
void MultiChannelPanel::next_page() { if (page_ < total_pages() - 1) page_++; }

// 后台渲染线程：算好统计 + 每格 QImage 存起来，UI 只取结果（仿原版 _bg_loop）。
void MultiChannelPanel::bg_loop() {
    while (!bg_stop_) {
        BgResult r = compute_frame();
        {
            std::lock_guard<std::mutex> lk(bg_mtx_);
            bg_result_ = std::move(r);
            bg_has_new_ = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

MultiChannelPanel::BgResult MultiChannelPanel::compute_frame() {
    BgResult r;
    r.stats = state_->compute_stats();
    const int pages = total_pages();
    int page = std::max(0, std::min(page_.load(), pages - 1));
    const int total = state_->num_channels();
    const int start = page * kPageSize;
    const int end = std::min(start + kPageSize, total);
    for (int ch = start; ch < end; ++ch) {
        r.tiles.push_back(render_tile(ch, state_->channel_all_unit_waveforms(ch),
                                      state_->channel_enabled(ch), state_->channel_abnormal(ch)));
        r.channels.push_back(ch);
    }
    r.page = page; r.pages = pages; r.start = start; r.end = end; r.valid = true;
    return r;
}

void MultiChannelPanel::blit_result(const BgResult& r) {
    std::vector<QPixmap> tiles;
    tiles.reserve(r.tiles.size());
    for (const auto& img : r.tiles) tiles.push_back(QPixmap::fromImage(img));
    grid_->set_tiles(std::move(tiles), r.channels);
    stat_values_["total_channels"]->setText(QString::number(r.stats.total_channels));
    stat_values_["valid_channels"]->setText(QString::number(r.stats.valid_channels));
    stat_values_["abnormal_channels"]->setText(QString::number(r.stats.abnormal_channels));
    stat_values_["total_spikes"]->setText(QString::number(r.stats.total_spikes));
    stat_values_["global_noise"]->setText(QString("%1 µV").arg(r.stats.global_noise, 0, 'f', 1));
    stat_values_["global_amplitude"]->setText(QString("%1 µV").arg(r.stats.global_amplitude, 0, 'f', 1));
    stat_values_["global_rms"]->setText(QString("%1 µV").arg(r.stats.global_rms, 0, 'f', 1));
    stat_values_["global_snr"]->setText(QString("%1").arg(r.stats.global_snr, 0, 'f', 2));
    page_label_->setText(QStringLiteral("第 %1 / %2 页 · 通道 %3-%4")
                             .arg(r.page + 1).arg(r.pages).arg(r.start).arg(std::max(r.start, r.end - 1)));
    prev_btn_->setEnabled(r.page > 0);
    next_btn_->setEnabled(r.page < r.pages - 1);
}

void MultiChannelPanel::refresh() {
    // UI 线程只取后台算好的结果 blit（QImage→QPixmap），不做重计算。
    if (blit_timer_.elapsed() < 100) return;
    blit_timer_.restart();
    BgResult r;
    {
        std::lock_guard<std::mutex> lk(bg_mtx_);
        if (!bg_has_new_) return;
        r = bg_result_;
        bg_has_new_ = false;
    }
    if (r.valid) blit_result(r);
}

}  // namespace app
