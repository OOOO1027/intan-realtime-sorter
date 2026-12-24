#include "single_channel_panel.h"
#include "theme.h"

#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QScrollArea>
#include <QSplitter>
#include <QVBoxLayout>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

namespace app {

// ---- TracePlot ----
TracePlot::TracePlot(QWidget* parent) : QWidget(parent) { setFixedHeight(78); }
void TracePlot::set_trace(std::vector<float> trace, float threshold) {
    trace_ = std::move(trace); threshold_ = threshold; update();
}
void TracePlot::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(theme::BG_PLOT));
    const int left = 46, right = width() - 6, top = 4, bottom = height() - 4;
    p.setPen(QColor(60, 60, 60));
    p.drawRect(left, top, right - left, bottom - top);
    const float scale = 200.0f;  // 固定量程 -200~200 µV
    float mid = (top + bottom) / 2.0f, amp = (bottom - top) / 2.0f;
    auto yof = [&](float v) { return mid - amp * (v / scale); };
    // 刻度 -200/-100/0/100/200
    p.setFont(QFont("Microsoft YaHei", 7));
    for (int tick = -200; tick <= 200; tick += 100) {
        float yy = yof(static_cast<float>(tick));
        p.setPen(QColor(50, 50, 50));
        p.drawLine(QPointF(left, yy), QPointF(right, yy));
        p.setPen(QColor(theme::PLOT_MUTED));
        p.drawText(2, static_cast<int>(yy + 4), QString::number(tick));
    }
    // 阈值线
    p.setPen(QPen(QColor("#F59E0B"), 1, Qt::DashLine));
    float ty = yof(threshold_);
    p.drawLine(QPointF(left, ty), QPointF(right, ty));
    // 波形
    p.setPen(QColor("#E5E5E5"));
    int n = static_cast<int>(trace_.size());
    for (int i = 1; i < n; ++i) {
        float x0 = left + (right - left) * (i - 1) / float(std::max(1, n - 1));
        float x1 = left + (right - left) * i / float(std::max(1, n - 1));
        p.drawLine(QPointF(x0, yof(trace_[i - 1])), QPointF(x1, yof(trace_[i])));
    }
}

// ---- OverlayPlot ----
OverlayPlot::OverlayPlot(QWidget* parent) : QWidget(parent) { setMinimumHeight(175); }
void OverlayPlot::set_waves(std::vector<LabeledWave> waves) { waves_ = std::move(waves); update(); }
void OverlayPlot::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(theme::BG_PLOT));
    p.setPen(QColor(theme::PLOT_MUTED));
    p.setFont(QFont("Microsoft YaHei", 9));
    p.drawText(6, 14, QStringLiteral("叠加波形"));
    const int left = 46, right = width() - 8, top = 22, bottom = height() - 20;
    p.setPen(QColor(60, 60, 60));
    p.drawRect(left, top, right - left, bottom - top);
    if (waves_.empty()) {
        p.setPen(QColor(theme::PLOT_MUTED));
        p.drawText(rect(), Qt::AlignCenter, QStringLiteral("暂无波形"));
        return;
    }
    float scale = 1.0f;
    for (const auto& w : waves_) for (float v : w.waveform) scale = std::max(scale, std::fabs(v));
    // 取整到便于读数的量程
    float nice = std::ceil(scale / 50.0f) * 50.0f;
    if (nice < 50.0f) nice = 50.0f;
    float mid = (top + bottom) / 2.0f, amp = (bottom - top) / 2.0f - 3;
    auto yof = [&](float v) { return mid - amp * (v / nice); };
    // Y 刻度
    p.setFont(QFont("Microsoft YaHei", 7));
    for (int k = -2; k <= 2; ++k) {
        float val = nice * k / 2.0f;
        float yy = yof(val);
        p.setPen(QColor(50, 50, 50));
        p.drawLine(QPointF(left, yy), QPointF(right, yy));
        p.setPen(QColor(theme::PLOT_MUTED));
        p.drawText(2, static_cast<int>(yy + 4), QString::number(static_cast<int>(val)));
    }
    int W = static_cast<int>(waves_.front().waveform.size());
    for (const auto& w : waves_) {
        QColor c = theme::unit_color(w.unit_id); c.setAlpha(150); p.setPen(c);
        int n = static_cast<int>(w.waveform.size());
        for (int i = 1; i < n; ++i) {
            float x0 = left + (right - left) * (i - 1) / float(W - 1);
            float x1 = left + (right - left) * i / float(W - 1);
            p.drawLine(QPointF(x0, yof(w.waveform[i - 1])),
                       QPointF(x1, yof(w.waveform[i])));
        }
    }
    p.setPen(QColor(theme::PLOT_MUTED));
    p.setFont(QFont("Microsoft YaHei", 7));
    p.drawText(left, height() - 6, QStringLiteral("0 ms"));
    p.drawText(right - 36, height() - 6, QStringLiteral("2 ms"));
}

// ---- FeaturePlot ----
FeaturePlot::FeaturePlot(QWidget* parent) : QWidget(parent) { setMinimumHeight(175); }
void FeaturePlot::set_waves(std::vector<LabeledWave> waves) { waves_ = std::move(waves); update(); }
void FeaturePlot::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(theme::BG_PLOT));
    p.setPen(QColor(theme::PLOT_MUTED));
    p.setFont(QFont("Microsoft YaHei", 9));
    p.drawText(6, 14, QStringLiteral("3D 特征簇（2 维展示）"));
    const int left = 10, right = width() - 10, top = 22, bottom = height() - 10;
    p.setPen(QColor(40, 40, 40));
    p.drawRect(left, top, right - left, bottom - top);
    float mnx = 1e9f, mxx = -1e9f, mny = 1e9f, mxy = -1e9f;
    int cnt = 0;
    for (const auto& w : waves_)
        if (w.coords.size() >= 2) {
            mnx = std::min(mnx, w.coords[0]); mxx = std::max(mxx, w.coords[0]);
            mny = std::min(mny, w.coords[1]); mxy = std::max(mxy, w.coords[1]); cnt++;
        }
    if (cnt == 0) {
        p.setPen(QColor(theme::PLOT_MUTED));
        p.drawText(rect(), Qt::AlignCenter, QStringLiteral("暂无特征点"));
        return;
    }
    float rx = std::max(1e-6f, mxx - mnx), ry = std::max(1e-6f, mxy - mny);
    for (const auto& w : waves_)
        if (w.coords.size() >= 2) {
            float x = left + (right - left) * (w.coords[0] - mnx) / rx;
            float y = bottom - (bottom - top) * (w.coords[1] - mny) / ry;
            QColor c = theme::unit_color(w.unit_id); c.setAlpha(180);
            p.setPen(c); p.setBrush(c);
            p.drawEllipse(QPointF(x, y), 2.0, 2.0);
        }
}

// ---- SingleChannelPanel ----
SingleChannelPanel::SingleChannelPanel(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {
    setStyleSheet(QString(
        "QWidget { background-color: %1; color: %2; }"
        "QLabel { background: transparent; color: %2; }"
        "QComboBox { background-color: #F5F5F5; color: #000000; border: 1px solid #ADADAD; border-radius: 4px; padding: 3px 8px; }"
        "QToolTip { color: #000000; background-color: #F5F5F5; border: 1px solid #ADADAD; padding: 3px 5px; }")
        .arg(theme::BG_PLOT, theme::PLOT_FG));
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(0);
    auto* splitter = new QSplitter(Qt::Horizontal, this);

    // 左侧统计
    auto* stats_panel = new QWidget(splitter);
    stats_panel->setMinimumWidth(200); stats_panel->setMaximumWidth(320);
    stats_panel->setStyleSheet(QString("background-color:%1;").arg(theme::BG_PLOT));
    auto* sl = new QVBoxLayout(stats_panel);
    sl->setContentsMargins(10, 10, 10, 10); sl->setSpacing(2);
    auto* title = new QLabel(QStringLiteral("单通道统计"), stats_panel);
    title->setStyleSheet(QString("color:%1; font-size:15px; font-weight:600;").arg(theme::PLOT_MUTED));
    sl->addWidget(title); sl->addSpacing(6);
    const std::vector<std::pair<std::string, QString>> specs = {
        {"spikes", QStringLiteral("检测 Spike 数")},
        {"units", QStringLiteral("已分选单元")},
        {"rate", QStringLiteral("发放率")},
        {"noise", QStringLiteral("噪声 σ")},
        {"std", QStringLiteral("波形标准差")},
        {"amplitude", QStringLiteral("波形幅值")},
    };
    for (const auto& kv : specs) {
        auto* name = new QLabel(kv.second, stats_panel);
        name->setStyleSheet(QString("color:%1; font-size:13px;").arg(theme::PLOT_MUTED));
        auto* value = new QLabel(QStringLiteral("—"), stats_panel);
        value->setStyleSheet(QString("color:%1; font-size:20px; font-weight:600;").arg(theme::PLOT_FG));
        sl->addWidget(name); sl->addWidget(value); sl->addSpacing(8);
        stat_values_[kv.first] = value;
    }
    sl->addStretch(1);

    // 右侧
    auto* right = new QWidget(splitter);
    auto* rl = new QVBoxLayout(right);
    rl->setContentsMargins(0, 0, 0, 0); rl->setSpacing(5);
    auto* header = new QHBoxLayout();
    auto* ch_label = new QLabel(QStringLiteral("通道"), right);
    ch_label->setStyleSheet(QString("color:%1; font-size:12px;").arg(theme::PLOT_MUTED));
    channel_combo_ = new QComboBox(right);
    channel_combo_->setMinimumWidth(200); channel_combo_->setMaximumWidth(280);
    for (int i = 0; i < state_->num_channels(); ++i)
        channel_combo_->addItem(QString("Ch-%1").arg(i, 3, 10, QChar('0')));
    connect(channel_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &SingleChannelPanel::on_channel_changed);
    header->addWidget(ch_label); header->addWidget(channel_combo_); header->addStretch(1);
    rl->addLayout(header);

    trace_ = new TracePlot(right);
    rl->addWidget(trace_);

    auto* middle = new QHBoxLayout(); middle->setSpacing(6);
    overlay_ = new OverlayPlot(right);
    feature_ = new FeaturePlot(right);
    middle->addWidget(overlay_, 1); middle->addWidget(feature_, 1);
    rl->addLayout(middle, 1);

    auto* scroll = new QScrollArea(right);
    scroll->setWidgetResizable(false);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setFixedHeight(185);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    scroll->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    unit_container_ = new QWidget(scroll);
    unit_layout_ = new QHBoxLayout(unit_container_);
    unit_layout_->setContentsMargins(4, 4, 4, 4); unit_layout_->setSpacing(4);
    scroll->setWidget(unit_container_);
    rl->addWidget(scroll);

    splitter->addWidget(stats_panel); splitter->addWidget(right);
    splitter->setStretchFactor(0, 1); splitter->setStretchFactor(1, 4);
    splitter->setSizes({200, 920});
    root->addWidget(splitter, 1);
}

void SingleChannelPanel::on_channel_changed(int index) { channel_ = index; last_unit_sig_ = -1; refresh(); }

void SingleChannelPanel::set_channel(int ch) {
    if (ch < 0 || ch >= state_->num_channels()) return;
    channel_ = ch;
    channel_combo_->blockSignals(true);
    channel_combo_->setCurrentIndex(ch);
    channel_combo_->blockSignals(false);
    last_unit_sig_ = -1;
    refresh();
}

void SingleChannelPanel::rebuild_unit_row(const std::vector<LabeledWave>& waves) {
    std::map<int, std::vector<const LabeledWave*>> by_unit;
    for (const auto& w : waves) by_unit[w.unit_id].push_back(&w);
    int sig = 0;
    for (const auto& kv : by_unit) sig = sig * 31 + kv.first;
    if (sig == last_unit_sig_) return;
    last_unit_sig_ = sig;
    // 清空旧 box
    QLayoutItem* item;
    while ((item = unit_layout_->takeAt(0)) != nullptr) {
        if (item->widget()) item->widget()->deleteLater();
        delete item;
    }
    for (const auto& kv : by_unit) {
        int uid = kv.first;
        const auto& ws = kv.second;
        auto* box = new QFrame(unit_container_);
        box->setFixedSize(300, 160);
        box->setStyleSheet(QString("background:%1; border:1px solid #444;").arg(theme::BG_PLOT));
        auto* bl = new QVBoxLayout(box);
        bl->setContentsMargins(4, 4, 4, 4); bl->setSpacing(2);
        auto* hdr = new QLabel(QString("Unit %1").arg(uid), box);
        hdr->setStyleSheet(QString("color:%1; font-size:12px; font-weight:600;")
                               .arg(theme::unit_color(uid).name()));
        bl->addWidget(hdr);
        auto* body = new QHBoxLayout();
        body->setSpacing(4);
        // 波形缩略（左）
        auto* wave_label = new QLabel(box);
        const int img_w = 170, img_h = 120;
        QImage img(img_w, img_h, QImage::Format_RGB32);
        img.fill(QColor(theme::BG_PLOT));
        QPainter pp(&img);
        float scale = 1.0f;
        for (const auto* w : ws) for (float v : w->waveform) scale = std::max(scale, std::fabs(v));
        float mid = img_h / 2.0f, amp = img_h / 2.0f - 4;
        int W = ws.front()->waveform.size();
        for (const auto* w : ws) {
            QColor c = theme::unit_color(uid); c.setAlpha(120); pp.setPen(c);
            int n = static_cast<int>(w->waveform.size());
            for (int i = 1; i < n; ++i)
                pp.drawLine(QPointF(img_w * (i - 1) / (W - 1), mid - amp * w->waveform[i - 1] / scale),
                            QPointF(img_w * i / (W - 1), mid - amp * w->waveform[i] / scale));
        }
        pp.end();
        wave_label->setPixmap(QPixmap::fromImage(img));
        body->addWidget(wave_label);
        // 统计（右侧竖排）：数量/占比/放电率/标准差
        double sum = 0.0, sq = 0.0; int cnt = 0;
        int64_t tmin = INT64_MAX, tmax = INT64_MIN;
        for (const auto* w : ws) {
            tmin = std::min(tmin, w->timestamp); tmax = std::max(tmax, w->timestamp);
            for (float v : w->waveform) { sum += v; sq += v * v; cnt++; }
        }
        float mean = cnt > 0 ? static_cast<float>(sum / cnt) : 0.0f;
        float stdv = cnt > 0 ? static_cast<float>(std::sqrt(std::max(0.0, sq / cnt - mean * mean))) : 0.0f;
        float rate = (tmax > tmin) ? ws.size() * 30000.0f / float(tmax - tmin) : 0.0f;
        auto* stats = new QLabel(QString("数量 %1\n占比 %2%\n放电率 %3 Hz\n标准差 %4 µV")
                                     .arg(ws.size())
                                     .arg(waves.empty() ? 0 : 100.0 * ws.size() / waves.size(), 0, 'f', 0)
                                     .arg(rate, 0, 'f', 1)
                                     .arg(stdv, 0, 'f', 1), box);
        stats->setStyleSheet(QString("color:%1; font-size:10px;").arg(theme::PLOT_FG));
        stats->setWordWrap(true);
        stats->setAlignment(Qt::AlignTop | Qt::AlignLeft);
        body->addWidget(stats, 1);
        bl->addLayout(body, 1);
        unit_layout_->addWidget(box);
    }
    unit_container_->adjustSize();
}

void SingleChannelPanel::refresh() {
    if (channel_combo_->count() != state_->num_channels()) {
        channel_combo_->blockSignals(true);
        channel_combo_->clear();
        for (int i = 0; i < state_->num_channels(); ++i)
            channel_combo_->addItem(QString("Ch-%1").arg(i, 3, 10, QChar('0')));
        channel_combo_->blockSignals(false);
    }
    auto waves = state_->channel_waveforms(channel_, 80);
    auto trace = state_->channel_trace(channel_, 1500);
    trace_->set_trace(trace, threshold_);
    overlay_->set_waves(waves);
    feature_->set_waves(waves);
    rebuild_unit_row(waves);

    std::set<int> units;
    float mx = 0.0f; double sq = 0.0f; int n = 0;
    for (const auto& w : waves) {
        if (w.unit_id > 0) units.insert(w.unit_id);
        for (float v : w.waveform) { mx = std::max(mx, std::fabs(v)); sq += v * v; n++; }
    }
    float rms = n > 0 ? static_cast<float>(std::sqrt(sq / n)) : 0.0f;
    stat_values_["spikes"]->setText(QString::number(state_->total_spikes()));
    stat_values_["units"]->setText(QString::number(units.size()));
    stat_values_["rate"]->setText(QStringLiteral("—"));
    stat_values_["noise"]->setText(QString("%1 µV").arg(rms, 0, 'f', 1));
    stat_values_["std"]->setText(QString("%1 µV").arg(rms, 0, 'f', 1));
    stat_values_["amplitude"]->setText(QString("%1 µV").arg(mx, 0, 'f', 1));
}

}  // namespace app
