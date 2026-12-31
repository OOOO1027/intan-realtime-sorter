#include "row_view_panel.h"
#include "theme.h"

#include <QGridLayout>
#include <QHBoxLayout>
#include <QComboBox>
#include <QStyleFactory>
#include <QLabel>
#include <QLineEdit>
#include <QMouseEvent>
#include <QPainter>
#include <QPolygonF>
#include <QPushButton>
#include <QScrollArea>
#include <QSplitter>
#include <QVBoxLayout>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

namespace app {

namespace {
constexpr int kRowHeight = 136;

QColor heat_color(float t) {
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

void grid_dims(int n, int& cols, int& rows) {
    if (n <= 16) cols = 4;
    else if (n <= 64) cols = 8;
    else if (n <= 256) cols = 16;
    else cols = 32;
    rows = std::max(1, (n + cols - 1) / cols);
}
}  // namespace

// ---- HeatmapCanvas ----
HeatmapCanvas::HeatmapCanvas(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {
    setMinimumHeight(220);
    setMouseTracking(true);
}

void HeatmapCanvas::refresh() {
    int n = state_->num_channels();
    grid_dims(n, cols_, rows_);
    rates_.assign(n, 0.0f);
    units_.assign(n, 0);
    for (int ch = 0; ch < n; ++ch) {
        rates_[ch] = state_->channel_rate(ch);
        auto waves = state_->channel_waveforms(ch, 60);
        std::set<int> us;
        for (const auto& w : waves) if (w->unit_id > 0) us.insert(w->unit_id);
        units_[ch] = static_cast<int>(us.size());
    }
    update();
}

void HeatmapCanvas::set_active(const std::vector<int>& chans) {
    active_.clear();
    for (int ch : chans) active_.insert(ch);
    update();
}

int HeatmapCanvas::channel_at(const QPoint& pos) const {
    float fw = static_cast<float>(width()) / cols_;
    float fh = static_cast<float>(height()) / rows_;
    int col = static_cast<int>(pos.x() / fw);
    int row = static_cast<int>(pos.y() / fh);
    if (col < 0 || col >= cols_ || row < 0 || row >= rows_) return -1;
    int ch = row * cols_ + col;
    return (ch >= 0 && ch < state_->num_channels()) ? ch : -1;
}

void HeatmapCanvas::mousePressEvent(QMouseEvent* event) {
    if (event->button() != Qt::LeftButton) return;
    int ch = channel_at(event->pos());
    if (ch >= 0) emit channelClicked(ch, event->modifiers() & Qt::ShiftModifier);
}

void HeatmapCanvas::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, false);
    p.fillRect(rect(), QColor("#F5F5F5"));
    int n = state_->num_channels();
    float w = static_cast<float>(width()) / cols_;
    float h = static_cast<float>(height()) / rows_;
    float max_rate = 10.0f;
    for (float r : rates_) max_rate = std::max(max_rate, r);
    bool draw_numbers = cols_ <= 16 && w >= 22 && h >= 18;
    bool draw_badges = cols_ <= 16 && w >= 28 && h >= 22;
    QFont num_font("Consolas", std::max(8, std::min(14, static_cast<int>(std::min(w, h) * 0.34))));
    QFont badge_font("Consolas", std::max(7, std::min(11, static_cast<int>(std::min(w, h) * 0.22))));
    for (int ch = 0; ch < n; ++ch) {
        int col = ch % cols_, row = ch / cols_;
        QRectF rect(col * w + 1.5f, row * h + 1.5f, std::max(1.0f, w - 3.0f), std::max(1.0f, h - 3.0f));
        if (!state_->channel_enabled(ch)) {  // 禁用通道：暗灰 + 斜杠标记
            p.fillRect(rect, QColor("#D8D8D8"));
            p.setPen(QPen(QColor("#9A9A9A"), 1.0));
            p.drawRect(rect);
            p.drawLine(rect.topLeft(), rect.bottomRight());
            continue;
        }
        float rate = ch < static_cast<int>(rates_.size()) ? rates_[ch] : 0.0f;
        float ratio = std::min(1.0f, std::max(0.0f, rate / max_rate));
        QColor fill = heat_color(ratio);
        float brightness = 0.299f * fill.red() + 0.587f * fill.green() + 0.114f * fill.blue();
        p.fillRect(rect, fill);
        if (active_.count(ch)) p.setPen(QPen(QColor(theme::ACCENT_PRIMARY), 2.0));
        else p.setPen(QPen(QColor(theme::BORDER_COLOR), 1.0));
        p.drawRect(rect);
        QColor text = brightness > 140 ? QColor("#1A1A1A") : QColor("#FFFFFF");
        if (draw_numbers) {
            p.setFont(num_font);
            p.setPen(text);
            QString num = QString::number(ch);
            int tw = p.fontMetrics().horizontalAdvance(num);
            p.drawText(static_cast<int>(rect.center().x() - tw / 2),
                       static_cast<int>(rect.center().y() + p.fontMetrics().ascent() / 2 - 1), num);
        }
        int uc = ch < static_cast<int>(units_.size()) ? units_[ch] : 0;
        if (uc > 0 && draw_badges) {
            p.setFont(badge_font);
            p.setPen(text);
            QString badge = QString("U%1").arg(uc);
            int bw = p.fontMetrics().horizontalAdvance(badge);
            p.drawText(static_cast<int>(rect.right() - bw - 3), static_cast<int>(rect.bottom() - 3), badge);
        }
    }
}

// ---- RowOverlay ----
RowOverlay::RowOverlay(QWidget* parent) : QWidget(parent) {
    setMinimumWidth(200); setMaximumWidth(320);
}
void RowOverlay::set_data(std::vector<std::shared_ptr<const SpikeRecord>> waves, float threshold) {
    waves_ = std::move(waves); threshold_ = threshold; update();
}
void RowOverlay::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(theme::BG_PLOT));
    QRectF ov(0, 0, width(), height());
    float pl = ov.left() + 38, pr = ov.right() - 6;
    float pt = ov.top() + 4, pb = ov.bottom() - 20;
    // 自动对称量程（与单通道一致）：maxabs 取整到 50，最小 50
    float scale = 1.0f;
    for (const auto& w : waves_) for (float v : w->waveform) scale = std::max(scale, std::fabs(v));
    float nice = std::max(50.0f, std::ceil(scale / 50.0f) * 50.0f);
    float mid = (pt + pb) / 2.0f, amp = (pb - pt) / 2.0f - 1;
    auto yof = [&](float v) { return mid - amp * (v / nice); };
    int W0 = waves_.empty() ? 60 : static_cast<int>(waves_.front()->waveform.size());
    float xmax_ms = (W0 - 1) / 30.0f;
    auto xof = [&](float ms) { return pl + (pr - pl) * ms / xmax_ms; };
    p.setFont(QFont("Microsoft YaHei", 7));
    QPen grid(QColor(255, 255, 255, 41));
    for (int k = -2; k <= 2; ++k) {
        float val = nice * k / 2.0f;
        float yy = yof(val);
        p.setPen(grid); p.drawLine(QPointF(pl, yy), QPointF(pr, yy));
        p.setPen(QColor(theme::PLOT_FG));
        p.drawText(static_cast<int>(ov.left() + 16), static_cast<int>(yy + 4), QString::number(static_cast<int>(val)));
    }
    for (float ms = 0.0f; ms <= xmax_ms + 0.01f; ms += 0.5f) {
        float xx = xof(ms);
        p.setPen(grid); p.drawLine(QPointF(xx, pt), QPointF(xx, pb));
        p.setPen(QColor(theme::PLOT_FG));
        QString lab = (static_cast<int>(ms * 2) % 2 == 0) ? QString::number(ms, 'f', 0) : QString::number(ms, 'f', 1);
        p.drawText(static_cast<int>(xx - 6), static_cast<int>(ov.bottom() - 11), lab);
    }
    p.setPen(QPen(QColor("#94A3B8"), 1, Qt::DashLine));
    float ty = yof(threshold_);
    if (ty > pt && ty < pb) p.drawLine(QPointF(pl, ty), QPointF(pr, ty));
    for (const auto& w : waves_) {
        QColor c = theme::unit_color(w->unit_id); c.setAlpha(150); p.setPen(c);
        int W = static_cast<int>(w->waveform.size());
        QPolygonF poly; poly.reserve(W);
        for (int i = 0; i < W; ++i)
            poly << QPointF(pl + (pr - pl) * i / (W - 1), yof(w->waveform[i]));
        p.drawPolyline(poly);
    }
    p.setBrush(Qt::NoBrush);
    p.setPen(QColor(theme::PLOT_FG));
    p.drawLine(QPointF(pl, pt), QPointF(pl, pb));
    p.drawLine(QPointF(pl, pb), QPointF(pr, pb));
    p.save();
    p.translate(ov.left() + 7, (pt + pb) / 2);
    p.rotate(-90);
    p.drawText(QRectF(-18, -7, 36, 14), Qt::AlignCenter, QStringLiteral("µV"));
    p.restore();
    p.drawText(QRectF(pl, ov.bottom() - 10, pr - pl, 10), Qt::AlignHCenter | Qt::AlignTop, QStringLiteral("ms"));
}

// ---- RowFeature ----
RowFeature::RowFeature(QWidget* parent) : QWidget(parent) {
    setMinimumWidth(140); setMaximumWidth(230);
}
void RowFeature::set_data(std::vector<std::shared_ptr<const SpikeRecord>> waves) {
    waves_ = std::move(waves); update();
}
void RowFeature::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(theme::BG_PLOT));
    QRectF ft(0, 0, width(), height());
    p.setPen(QColor(theme::PLOT_BORDER)); p.drawRect(ft.adjusted(0, 0, -1, -1));
    float mnx = 1e9f, mxx = -1e9f, mny = 1e9f, mxy = -1e9f; int cnt = 0;
    for (const auto& w : waves_) if (w->coords.size() >= 2) {
        mnx = std::min(mnx, w->coords[0]); mxx = std::max(mxx, w->coords[0]);
        mny = std::min(mny, w->coords[1]); mxy = std::max(mxy, w->coords[1]); cnt++;
    }
    if (cnt > 0) {
        float rx = std::max(1e-6f, mxx - mnx), ry = std::max(1e-6f, mxy - mny);
        for (const auto& w : waves_) if (w->coords.size() >= 2) {
            float x = ft.left() + ft.width() * (w->coords[0] - mnx) / rx;
            float yy = ft.bottom() - ft.height() * (w->coords[1] - mny) / ry;
            QColor c = theme::unit_color(w->unit_id); c.setAlpha(180);
            p.setPen(c); p.setBrush(c);
            p.drawEllipse(QPointF(x, yy), 2.0, 2.0);
        }
    } else {
        p.setPen(QColor(theme::PLOT_MUTED));
        p.drawText(ft, Qt::AlignCenter, QStringLiteral("无特征（未校准）"));
    }
    p.setBrush(Qt::NoBrush);
}

// ---- RowUnitPane ----
RowUnitPane::RowUnitPane(QWidget* parent) : QWidget(parent) {
    setFixedSize(130, kRowHeight - 34);
}
void RowUnitPane::set_data(int uid, int64_t count, std::vector<std::shared_ptr<const SpikeRecord>> waves,
                           float threshold) {
    uid_ = uid; count_ = count; waves_ = std::move(waves); threshold_ = threshold; update();
}
void RowUnitPane::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(theme::BG_PLOT));
    QRectF pane(0, 0, width(), height());
    p.setPen(QColor(theme::PLOT_BORDER)); p.drawRect(pane.adjusted(0, 0, -1, -1));
    p.setFont(QFont("Microsoft YaHei", 8));
    p.setPen(theme::unit_color(uid_));
    p.drawText(pane.left() + 4, pane.top() + 12, QString("U%1 · %2 条").arg(uid_).arg(count_));
    float upt = pane.top() + 16, upb = pane.bottom() - 2;
    auto uyof = [&](float v) { return upt + (upb - upt) * (140.0f - v) / 400.0f; };
    p.setPen(QPen(QColor("#94A3B8"), 1, Qt::DashLine));
    float uthy = uyof(threshold_);
    if (uthy > upt && uthy < upb) p.drawLine(QPointF(pane.left(), uthy), QPointF(pane.right(), uthy));
    QColor c = theme::unit_color(uid_); c.setAlpha(160); p.setPen(c);
    for (const auto& w : waves_) {
        int W = static_cast<int>(w->waveform.size());
        QPolygonF poly; poly.reserve(W);
        for (int i = 0; i < W; ++i)
            poly << QPointF(pane.left() + pane.width() * i / (W - 1), uyof(w->waveform[i]));
        p.drawPolyline(poly);
    }
}

// ---- ChannelRow ----
ChannelRow::ChannelRow(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {
    setFixedHeight(kRowHeight);
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(6, 4, 6, 2); root->setSpacing(2);
    header_ = new QLabel(this);
    header_->setStyleSheet(QString("color:%1; font-size:11px; font-weight:600;").arg(theme::PLOT_FG));
    root->addWidget(header_);
    auto* body = new QHBoxLayout(); body->setSpacing(6);
    overlay_ = new RowOverlay(this);
    body->addWidget(overlay_, 3);
    feature_ = new RowFeature(this);
    body->addWidget(feature_, 3);
    unit_scroll_ = new QScrollArea(this);
    unit_scroll_->setWidgetResizable(true);
    unit_scroll_->setFrameShape(QFrame::NoFrame);
    unit_scroll_->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    unit_scroll_->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    unit_scroll_->setMinimumWidth(180);
    unit_scroll_->setStyleSheet(QString("QScrollArea{background:%1;border:none;}").arg(theme::BG_PLOT));
    unit_container_ = new QWidget(unit_scroll_);
    unit_container_->setStyleSheet(QString("background:%1;").arg(theme::BG_PLOT));
    unit_layout_ = new QHBoxLayout(unit_container_);
    unit_layout_->setContentsMargins(0, 0, 0, 0); unit_layout_->setSpacing(4);
    unit_layout_->addStretch(1);
    unit_scroll_->setWidget(unit_container_);
    body->addWidget(unit_scroll_, 5);
    root->addLayout(body, 1);
}
void ChannelRow::refresh(int ch, float threshold) {
    auto agg = state_->channel_all_unit_waveforms(ch);   // 叠加=各 unit 汇总
    auto feat = state_->channel_detail(ch, 600);         // 特征散点 detail 600
    float rate = state_->channel_rate(ch);
    float eff_thr = state_->channel_threshold(ch, threshold);  // 实际检波阈值
    auto ucount = state_->channel_unit_counts(ch);
    int units = 0;
    for (const auto& kv : ucount) if (kv.first > 0) units++;
    header_->setText(QString("Ch %1 · F-%2 | %3 Hz | %4 单元")
                         .arg(ch, 2, 10, QChar('0')).arg(ch, 3, 10, QChar('0'))
                         .arg(rate, 0, 'f', 1).arg(units));
    // 异常通道名称标红。
    header_->setStyleSheet(QString("color:%1; font-size:11px; font-weight:600;")
                               .arg(state_->channel_abnormal(ch) ? "#E03131" : theme::PLOT_FG));
    overlay_->set_data(agg, eff_thr);
    feature_->set_data(feat);
    for (auto it = panes_.begin(); it != panes_.end();) {
        if (ucount.find(it->first) == ucount.end()) {
            unit_layout_->removeWidget(it->second);
            it->second->deleteLater();
            it = panes_.erase(it);
        } else ++it;
    }
    for (const auto& kv : ucount) {
        int uid = kv.first;
        if (panes_.find(uid) == panes_.end()) {
            auto* pane = new RowUnitPane(unit_container_);
            unit_layout_->insertWidget(unit_layout_->count() - 1, pane);
            panes_[uid] = pane;
        }
        panes_[uid]->set_data(uid, kv.second, state_->channel_unit_waveforms(ch, uid), eff_thr);
    }
}

// ---- ChannelRows ----
ChannelRows::ChannelRows(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {
    setStyleSheet(QString("background-color:%1;").arg(theme::BG_PLOT));
    layout_ = new QVBoxLayout(this);
    layout_->setContentsMargins(0, 0, 0, 0); layout_->setSpacing(2);
    layout_->addStretch(1);
}
void ChannelRows::set_channels(std::vector<int> chans) { chans_ = std::move(chans); rebuild(); }
void ChannelRows::rebuild() {
    std::vector<int> list = chans_;
    if (list.empty()) {
        int n = std::min(default_count_, state_->num_channels());
        for (int i = 0; i < n; ++i) list.push_back(i);
    }
    while (static_cast<int>(rows_.size()) < static_cast<int>(list.size())) {
        auto* r = new ChannelRow(state_, this);
        layout_->insertWidget(layout_->count() - 1, r);
        rows_.push_back(r);
    }
    while (rows_.size() > list.size()) {
        auto* r = rows_.back();
        layout_->removeWidget(r); r->deleteLater(); rows_.pop_back();
    }
    for (size_t i = 0; i < rows_.size(); ++i) rows_[i]->refresh(list[i], threshold_);
}
void ChannelRows::refresh() { rebuild(); }

// ---- RowViewPanel ----
RowViewPanel::RowViewPanel(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    auto* splitter = new QSplitter(Qt::Horizontal, this);

    auto* left = new QWidget(splitter);
    left->setMinimumWidth(150);
    left->setMaximumWidth(240);
    auto* ll = new QVBoxLayout(left);
    ll->setContentsMargins(8, 8, 8, 8);
    ll->setSpacing(6);
    auto* header = new QHBoxLayout();
    title_ = new QLabel(left);
    title_->setStyleSheet("font-size:13px; font-weight:600;");
    summary_ = new QLabel(left);
    summary_->setStyleSheet(QString("color:%1;").arg(theme::TEXT_MUTED));
    header->addWidget(title_);
    header->addStretch(1);
    header->addWidget(summary_);
    ll->addLayout(header);
    heatmap_ = new HeatmapCanvas(state_, left);
    connect(heatmap_, &HeatmapCanvas::channelClicked, this, &RowViewPanel::on_heatmap_clicked);
    ll->addWidget(heatmap_, 1);
    auto* quick = new QGridLayout();
    quick->setSpacing(6);
    auto* top16 = new QPushButton(QStringLiteral("Top16"), left);
    auto* top32 = new QPushButton(QStringLiteral("Top32"), left);
    auto* sorted = new QPushButton(QStringLiteral("已分选"), left);
    auto* reset = new QPushButton(QStringLiteral("重置"), left);
    connect(top16, &QPushButton::clicked, this, &RowViewPanel::on_top16);
    connect(top32, &QPushButton::clicked, this, &RowViewPanel::on_top32);
    connect(sorted, &QPushButton::clicked, this, &RowViewPanel::on_sorted_only);
    connect(reset, &QPushButton::clicked, this, &RowViewPanel::on_reset);
    quick->addWidget(top16, 0, 0);
    quick->addWidget(top32, 0, 1);
    quick->addWidget(sorted, 1, 0);
    quick->addWidget(reset, 1, 1);
    ll->addLayout(quick);
    hint_ = new QLabel(QStringLiteral("当前：默认前 32 通道（0–31）"), left);
    hint_->setWordWrap(true);
    hint_->setStyleSheet(QString("color:%1; font-size:11px;").arg(theme::TEXT_MUTED));
    ll->addWidget(hint_);

    auto* right = new QWidget(splitter);
    right->setStyleSheet(QString(
        "QWidget{background-color:%1;}"
        "QLabel{background:transparent;color:%2;}"
        "QComboBox{background-color:#F5F5F5;color:#000000;border:1px solid #ADADAD;border-radius:4px;padding:3px 8px;}"
        "QComboBox QAbstractItemView{background-color:#F5F5F5;color:#000000;}")
        .arg(theme::BG_PLOT, theme::PLOT_FG));
    auto* rl = new QVBoxLayout(right);
    rl->setContentsMargins(4, 4, 4, 4);
    rl->setSpacing(2);
    auto* header_row = new QHBoxLayout();
    header_row->setSpacing(8);
    auto* desc = new QLabel(QStringLiteral("逐通道 Spike 视图：叠加波形 | PCA 3D特征空间(2维展示) | 各分类波形"), right);
    desc->setStyleSheet(QString("color:%1; font-size:13px; font-weight:600;").arg(theme::PLOT_MUTED));
    header_row->addWidget(desc);
    header_row->addStretch(1);
    header_row->addWidget(new QLabel(QStringLiteral("网格通道："), right));
    grid_combo_ = new QComboBox(right);
    grid_combo_->setStyle(QStyleFactory::create("windowsvista"));
    grid_combo_->addItem(QStringLiteral("16 通道"), 16);
    grid_combo_->addItem(QStringLiteral("32 通道"), 32);
    grid_combo_->setCurrentIndex(1);
    connect(grid_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &RowViewPanel::on_grid_changed);
    header_row->addWidget(grid_combo_);
    rl->addLayout(header_row);

    auto* scroll = new QScrollArea(right);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setStyleSheet(QString("QScrollArea{background-color:%1;border:none;}").arg(theme::BG_PLOT));
    scroll->viewport()->setStyleSheet(QString("background-color:%1;").arg(theme::BG_PLOT));
    rows_ = new ChannelRows(state_, scroll);
    scroll->setWidget(rows_);
    rl->addWidget(scroll, 1);
    splitter->addWidget(left);
    splitter->addWidget(right);
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 4);
    splitter->setSizes({180, 960});
    root->addWidget(splitter, 1);
    apply_filter();
}

void RowViewPanel::on_top16() { top_n_ = 16; sorted_only_ = false; click_select_ = false; apply_filter(); }
void RowViewPanel::on_top32() { top_n_ = 32; sorted_only_ = false; click_select_ = false; apply_filter(); }
void RowViewPanel::on_sorted_only() { sorted_only_ = true; top_n_ = 0; click_select_ = false; apply_filter(); }
void RowViewPanel::on_reset() { top_n_ = 0; sorted_only_ = false; click_select_ = false; apply_filter(); }

void RowViewPanel::on_grid_changed(int index) {
    grid_size_ = grid_combo_->itemData(index).toInt();
    rows_->set_default_count(grid_size_);
    apply_filter();
}

// 热图点击（对齐 Python _on_channel_clicked）：普通点击在当前显示集上增减，Shift+点击单选。
void RowViewPanel::on_heatmap_clicked(int ch, bool shift) {
    if (!click_select_) clicked_channels_ = shown_;  // 进入点选模式：从当前显示集开始
    if (shift) {
        clicked_channels_ = {ch};
    } else {
        auto it = std::find(clicked_channels_.begin(), clicked_channels_.end(), ch);
        if (it != clicked_channels_.end() && clicked_channels_.size() > 1) {
            clicked_channels_.erase(it);
        } else if (it == clicked_channels_.end()) {
            clicked_channels_.push_back(ch);
            if (static_cast<int>(clicked_channels_.size()) > grid_size_)
                clicked_channels_.erase(clicked_channels_.begin());  // 满网格替换最旧
        }
    }
    click_select_ = true;
    top_n_ = 0; sorted_only_ = false;
    apply_filter();
}

void RowViewPanel::apply_filter() {
    int n = state_->num_channels();
    std::vector<int> chans;
    if (click_select_) {
        chans = clicked_channels_;
        std::sort(chans.begin(), chans.end());
        if (chans.size() == 1)
            hint_->setText(QStringLiteral("已选通道 %1（Shift+点击可单选其他通道）").arg(chans[0]));
        else
            hint_->setText(QStringLiteral("已选热图方块：共 %1 通道（点击增减，Shift+点击单选）").arg(chans.size()));
    } else if (top_n_ > 0) {
        std::vector<std::pair<float, int>> act;
        for (int ch = 0; ch < n; ++ch) {
            if (!state_->channel_enabled(ch)) continue;  // 跳过禁用通道
            act.emplace_back(state_->channel_rate(ch), ch);
        }
        std::sort(act.begin(), act.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < std::min(top_n_, static_cast<int>(act.size())); ++i) chans.push_back(act[i].second);
        std::sort(chans.begin(), chans.end());
        hint_->setText(QStringLiteral("当前：发放率 Top %1 通道").arg(top_n_));
    } else if (sorted_only_) {
        for (int ch = 0; ch < n; ++ch) {
            if (!state_->channel_enabled(ch)) continue;  // 跳过禁用通道
            auto waves = state_->channel_waveforms(ch, 60);
            bool has_unit = false;
            for (const auto& w : waves) if (w->unit_id > 0) { has_unit = true; break; }
            if (has_unit) chans.push_back(ch);
        }
        hint_->setText(QStringLiteral("当前：已分选通道（%1）").arg(chans.size()));
    } else {
        hint_->setText(QStringLiteral("当前：默认前 %1 个启用通道").arg(grid_size_));
    }
    rows_->set_channels(chans);
    // 热图蓝边 = 当前右侧展示的通道集合。
    std::vector<int> shown = chans;
    if (shown.empty()) {
        for (int ch = 0; ch < state_->num_channels() && static_cast<int>(shown.size()) < grid_size_; ++ch)
            if (state_->channel_enabled(ch)) shown.push_back(ch);  // 默认取启用通道
    }
    shown_ = shown;
    heatmap_->set_active(shown);
}

void RowViewPanel::refresh() {
    if (refresh_timer_.isValid() && refresh_timer_.elapsed() < 200) return;  // 原版 0.2s 节流
    refresh_timer_.restart();
    int n = state_->num_channels();
    int cols, rows;
    grid_dims(n, cols, rows);
    title_->setText(QStringLiteral("%1 通道总览（%2×%3）").arg(n).arg(cols).arg(rows));
    summary_->setText(QStringLiteral("共 %1 通道").arg(n));
    heatmap_->refresh();
    rows_->refresh();
}

}  // namespace app
