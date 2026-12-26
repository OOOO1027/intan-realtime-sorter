#include "row_view_panel.h"
#include "theme.h"

#include <QGridLayout>
#include <QHBoxLayout>
#include <QComboBox>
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
        for (const auto& w : waves) if (w.unit_id > 0) us.insert(w.unit_id);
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
    if (ch >= 0) emit channelClicked(ch);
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

// ---- ChannelRows ----
ChannelRows::ChannelRows(std::shared_ptr<StateStore> state, QWidget* parent)
    : QWidget(parent), state_(std::move(state)) {
    setAttribute(Qt::WA_OpaquePaintEvent);
    setStyleSheet(QString("background-color:%1;").arg(theme::BG_PLOT));
}

void ChannelRows::set_channels(std::vector<int> chans) { chans_ = std::move(chans); update(); }
void ChannelRows::refresh() { update(); }

void ChannelRows::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), QColor(theme::BG_PLOT));
    std::vector<int> list = chans_;
    if (list.empty()) {
        int n = std::min(default_count_, state_->num_channels());
        for (int i = 0; i < n; ++i) list.push_back(i);
    }
    p.setFont(QFont("Microsoft YaHei", 8));
    for (size_t idx = 0; idx < list.size(); ++idx) {
        int ch = list[idx];
        int y = static_cast<int>(idx) * kRowHeight;
        if (y + kRowHeight > height()) break;
        auto waves = state_->channel_detail(ch, 600);          // 叠加/特征用 detail 600
        auto gwaves = state_->channel_waveforms(ch, 100);      // unit 缩略用 grid 100
        float rate = state_->channel_rate(ch);
        std::set<int> uset;
        for (const auto& w : waves) if (w.unit_id > 0) uset.insert(w.unit_id);
        int units = static_cast<int>(uset.size());
        // 头（与原版一致：Ch XX · F-XXX | rate Hz | N 单元）
        p.setPen(QColor(theme::PLOT_FG));
        p.setFont(QFont("Microsoft YaHei", 9, QFont::Bold));
        p.drawText(6, y + 14, QString("Ch %1 · F-%2 | %3 Hz | %4 单元")
                   .arg(ch, 2, 10, QChar('0')).arg(ch, 3, 10, QChar('0'))
                   .arg(rate, 0, 'f', 1).arg(units));
        int body_top = y + 20, body_h = kRowHeight - 24;
        int overlay_w = std::min(320, width() / 4);
        int feature_w = std::min(230, width() / 5);
        int unit_left = 6 + overlay_w + 6 + feature_w + 6;
        const QColor frame(theme::PLOT_BORDER);  // #8A8A8A，原版框色
        // 叠加波形（照搬原版：Y 固定 -260~140、网格 alpha0.16、轴字 PLOT_FG 雅黑7pt、
        // 阈值 #94A3B8 虚线、PLOT_BORDER 框）
        QRectF ov(6, body_top, overlay_w, body_h);
        const float ytop = 140.0f, ybot = -260.0f;
        float pl = ov.left() + 38, pr = ov.right() - 6;
        float pt = ov.top() + 4, pb = ov.bottom() - 20;
        auto yof = [&](float v) { return pt + (pb - pt) * (ytop - v) / (ytop - ybot); };
        int W0 = waves.empty() ? 60 : static_cast<int>(waves.front().waveform.size());
        float xmax_ms = (W0 - 1) / 30.0f;
        auto xof = [&](float ms) { return pl + (pr - pl) * ms / xmax_ms; };
        p.setFont(QFont("Microsoft YaHei", 7));
        QPen grid(QColor(255, 255, 255, 41));  // alpha≈0.16
        // Y 刻度 -200/-100/0/100（数字右移，给竖排 µV 让位）
        for (float val = -200.0f; val <= 100.5f; val += 100.0f) {
            float yy = yof(val);
            p.setPen(grid);
            p.drawLine(QPointF(pl, yy), QPointF(pr, yy));
            p.setPen(QColor(theme::PLOT_FG));
            p.drawText(static_cast<int>(ov.left() + 16), static_cast<int>(yy + 4), QString::number(static_cast<int>(val)));
        }
        // X 刻度 0/0.5/1/1.5/2 ms（独立行，下方再放 ms 单位）
        for (float ms = 0.0f; ms <= xmax_ms + 0.01f; ms += 0.5f) {
            float xx = xof(ms);
            p.setPen(grid);
            p.drawLine(QPointF(xx, pt), QPointF(xx, pb));
            p.setPen(QColor(theme::PLOT_FG));
            QString lab = (static_cast<int>(ms * 2) % 2 == 0) ? QString::number(ms, 'f', 0) : QString::number(ms, 'f', 1);
            p.drawText(static_cast<int>(xx - 6), static_cast<int>(ov.bottom() - 11), lab);
        }
        // 阈值虚线（#94A3B8）
        p.setPen(QPen(QColor("#94A3B8"), 1, Qt::DashLine));
        float ty = yof(threshold_);
        if (ty > pt && ty < pb) p.drawLine(QPointF(pl, ty), QPointF(pr, ty));
        // 波形（叠加渲染限最近 50 条保帧率；特征散点仍用全窗）
        size_t ov_start = waves.size() > 50 ? waves.size() - 50 : 0;
        for (size_t wi = ov_start; wi < waves.size(); ++wi) {
            const auto& w = waves[wi];
            QColor c = theme::unit_color(w.unit_id); c.setAlpha(150); p.setPen(c);
            int W = static_cast<int>(w.waveform.size());
            QPolygonF poly; poly.reserve(W);
            for (int i = 0; i < W; ++i)
                poly << QPointF(pl + (pr - pl) * i / (W - 1), yof(w.waveform[i]));
            p.drawPolyline(poly);
        }
        p.setBrush(Qt::NoBrush);
        // 原版 overlay 无全框，仅 pyqtgraph 左/下坐标轴线（PLOT_FG）
        p.setPen(QColor(theme::PLOT_FG));
        p.drawLine(QPointF(pl, pt), QPointF(pl, pb));
        p.drawLine(QPointF(pl, pb), QPointF(pr, pb));
        // µV 竖排左轴（与刻度数字分离）
        p.save();
        p.translate(ov.left() + 7, (pt + pb) / 2);
        p.rotate(-90);
        p.drawText(QRectF(-18, -7, 36, 14), Qt::AlignCenter, QStringLiteral("µV"));
        p.restore();
        // ms 单位放刻度下方独立行
        p.drawText(QRectF(pl, ov.bottom() - 10, pr - pl, 10), Qt::AlignHCenter | Qt::AlignTop, QStringLiteral("ms"));
        // 特征散点（白框）
        QRectF ft(6 + overlay_w + 6, body_top, feature_w, body_h);
        p.setPen(frame); p.drawRect(ft);
        float mnx = 1e9f, mxx = -1e9f, mny = 1e9f, mxy = -1e9f; int cnt = 0;
        for (const auto& w : waves) if (w.coords.size() >= 2) {
            mnx = std::min(mnx, w.coords[0]); mxx = std::max(mxx, w.coords[0]);
            mny = std::min(mny, w.coords[1]); mxy = std::max(mxy, w.coords[1]); cnt++;
        }
        if (cnt > 0) {
            float rx = std::max(1e-6f, mxx - mnx), ry = std::max(1e-6f, mxy - mny);
            for (const auto& w : waves) if (w.coords.size() >= 2) {
                float x = ft.left() + ft.width() * (w.coords[0] - mnx) / rx;
                float yy = ft.bottom() - ft.height() * (w.coords[1] - mny) / ry;
                QColor c = theme::unit_color(w.unit_id); c.setAlpha(180);
                p.setPen(c); p.setBrush(c);
                p.drawEllipse(QPointF(x, yy), 2.0, 2.0);
            }
        } else {
            p.setPen(QColor(theme::PLOT_MUTED));
            p.drawText(ft, Qt::AlignCenter, QStringLiteral("无特征（未校准）"));
        }
        p.setBrush(Qt::NoBrush);
        // unit 小窗（白框 + 阈值虚线），含 U0 未分选；缩略用 grid 100
        std::map<int, int> ucount;
        for (const auto& w : gwaves) if (w.unit_id >= 0) ucount[w.unit_id]++;
        int ux = unit_left;
        int pane_w = 130;
        p.setFont(QFont("Microsoft YaHei", 8));
        for (const auto& kv : ucount) {
            int uid = kv.first;
            if (ux + pane_w > width()) break;
            QRectF pane(ux, body_top, pane_w - 6, body_h);
            p.setPen(frame); p.drawRect(pane);
            p.setPen(theme::unit_color(uid));
            p.drawText(pane.left() + 4, pane.top() + 12, QString("U%1 · %2 条").arg(uid).arg(kv.second));
            // Y 固定 -260~140（与原版 _UnitPane 一致）
            float upt = pane.top() + 16, upb = pane.bottom() - 2;
            auto uyof = [&](float v) { return upt + (upb - upt) * (140.0f - v) / 400.0f; };
            // 阈值虚线（#94A3B8）
            p.setPen(QPen(QColor("#94A3B8"), 1, Qt::DashLine));
            float uthy = uyof(threshold_);
            if (uthy > upt && uthy < upb)
                p.drawLine(QPointF(pane.left(), uthy), QPointF(pane.right(), uthy));
            QColor c = theme::unit_color(uid); c.setAlpha(160); p.setPen(c);
            for (const auto& w : gwaves) if (w.unit_id == uid) {
                int W = static_cast<int>(w.waveform.size());
                QPolygonF poly; poly.reserve(W);
                for (int i = 0; i < W; ++i)
                    poly << QPointF(pane.left() + pane.width() * i / (W - 1), uyof(w.waveform[i]));
                p.drawPolyline(poly);
            }
            ux += pane_w;
        }
    }
}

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
    connect(heatmap_, &HeatmapCanvas::channelClicked, this, &RowViewPanel::channelSelected);
    ll->addWidget(heatmap_, 1);
    auto* search_row = new QHBoxLayout();
    search_ = new QLineEdit(left);
    search_->setPlaceholderText(QStringLiteral("通道号/名称，如 0,5,17"));
    connect(search_, &QLineEdit::returnPressed, this, &RowViewPanel::on_search);
    auto* apply_btn = new QPushButton(QStringLiteral("筛选"), left);
    apply_btn->setObjectName("PrimaryButton");
    connect(apply_btn, &QPushButton::clicked, this, &RowViewPanel::on_search);
    search_row->addWidget(search_, 1);
    search_row->addWidget(apply_btn);
    ll->addLayout(search_row);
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
    rows_->setMinimumHeight(32 * kRowHeight);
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

void RowViewPanel::on_search() { search_text_ = search_->text().trimmed(); top_n_ = 0; sorted_only_ = false; apply_filter(); }
void RowViewPanel::on_top16() { top_n_ = 16; sorted_only_ = false; search_text_.clear(); search_->clear(); apply_filter(); }
void RowViewPanel::on_top32() { top_n_ = 32; sorted_only_ = false; search_text_.clear(); search_->clear(); apply_filter(); }
void RowViewPanel::on_sorted_only() { sorted_only_ = true; top_n_ = 0; search_text_.clear(); search_->clear(); apply_filter(); }
void RowViewPanel::on_reset() { top_n_ = 0; sorted_only_ = false; search_text_.clear(); search_->clear(); apply_filter(); }

void RowViewPanel::on_grid_changed(int index) {
    grid_size_ = grid_combo_->itemData(index).toInt();
    rows_->set_default_count(grid_size_);
    apply_filter();
}

void RowViewPanel::apply_filter() {
    int n = state_->num_channels();
    std::vector<int> chans;
    if (top_n_ > 0) {
        std::vector<std::pair<float, int>> act;
        for (int ch = 0; ch < n; ++ch) act.emplace_back(state_->channel_rate(ch), ch);
        std::sort(act.begin(), act.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < std::min(top_n_, static_cast<int>(act.size())); ++i) chans.push_back(act[i].second);
        std::sort(chans.begin(), chans.end());
        hint_->setText(QStringLiteral("当前：发放率 Top %1 通道").arg(top_n_));
    } else if (sorted_only_) {
        for (int ch = 0; ch < n; ++ch) {
            auto waves = state_->channel_waveforms(ch, 60);
            bool has_unit = false;
            for (const auto& w : waves) if (w.unit_id > 0) { has_unit = true; break; }
            if (has_unit) chans.push_back(ch);
        }
        hint_->setText(QStringLiteral("当前：已分选通道（%1）").arg(chans.size()));
    } else if (!search_text_.isEmpty()) {
        const auto parts = search_text_.split(',', Qt::SkipEmptyParts);
        std::set<int> wanted;
        for (const auto& p : parts) {
            bool ok = false; int num = p.trimmed().toInt(&ok);
            if (ok) wanted.insert(num);
        }
        for (int ch = 0; ch < n; ++ch) {
            QString name = QString("Ch-%1").arg(ch, 3, 10, QChar('0'));
            if (wanted.count(ch) || name.contains(search_text_, Qt::CaseInsensitive)) chans.push_back(ch);
        }
        hint_->setText(QStringLiteral("当前：筛选 %1 通道").arg(chans.size()));
    } else {
        hint_->setText(QStringLiteral("当前：默认前 %1 通道（0–%2）").arg(grid_size_).arg(grid_size_ - 1));
    }
    rows_->set_channels(chans);
    // 热图蓝边 = 当前右侧展示的通道集合。
    std::vector<int> shown = chans;
    if (shown.empty()) {
        int n = std::min(grid_size_, state_->num_channels());
        for (int i = 0; i < n; ++i) shown.push_back(i);
    }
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
