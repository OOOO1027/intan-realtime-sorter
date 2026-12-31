#include "main_window.h"
#include "mock_source.h"
#include "multi_channel_panel.h"
#include "rhx_client.h"
#include "row_view_panel.h"
#include "single_channel_panel.h"
#include "theme.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QSettings>
#include <thread>
#include <QSpinBox>
#include <QStatusBar>
#include <QTabWidget>
#include <QTimer>
#include <QVBoxLayout>

namespace app {

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent) {
    state_ = std::make_shared<StateStore>(128);
    worker_ = std::make_unique<Worker>(state_, std::make_unique<RhxClient>());
    setup_ui();
    load_settings();
    on_source_changed(source_combo_->currentIndex());  // 按保存的数据源重建 worker 并应用参数
    setStyleSheet(theme::light_stylesheet());
    setWindowTitle(QStringLiteral("Intan 1024 通道实时 Spike 分选监控系统"));
    resize(1360, 840);

    timer_ = new QTimer(this);
    connect(timer_, &QTimer::timeout, this, &MainWindow::on_tick);
    timer_->start(40);
    fps_timer_.start();

    sync_controls();  // 启动默认断开（连接状态不持久化），手动点连接
}

MainWindow::~MainWindow() {
    if (worker_) worker_->stop();
}

static QFrame* vsep() {
    auto* s = new QFrame();
    s->setFrameShape(QFrame::VLine);
    s->setStyleSheet(QString("color:%1;").arg(theme::BORDER_COLOR));
    return s;
}

void MainWindow::setup_ui() {
    auto* central = new QWidget(this);
    setCentralWidget(central);
    auto* root = new QVBoxLayout(central);
    root->setContentsMargins(8, 8, 8, 6);
    root->setSpacing(8);

    // 顶部控制栏
    auto* control_bar = new QFrame(central);
    control_bar->setObjectName("ControlBar");
    auto* ctrl = new QHBoxLayout(control_bar);
    ctrl->setContentsMargins(8, 6, 8, 6);
    ctrl->setSpacing(8);

    ctrl->addWidget(new QLabel(QStringLiteral("数据源："), control_bar));
    source_combo_ = new QComboBox(control_bar);
    source_combo_->addItem(QStringLiteral("RHX"), static_cast<int>(SourceMode::Rhx));
    source_combo_->addItem(QStringLiteral("Mock"), static_cast<int>(SourceMode::Mock));
    source_combo_->setMinimumWidth(60);
    connect(source_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &MainWindow::on_source_changed);
    ctrl->addWidget(source_combo_);

    ctrl->addWidget(new QLabel(QStringLiteral("缓冲区："), control_bar));
    recv_buffer_spin_ = new QDoubleSpinBox(control_bar);
    recv_buffer_spin_->setRange(1.0, 16.0);
    recv_buffer_spin_->setValue(4.0);
    recv_buffer_spin_->setDecimals(0);
    recv_buffer_spin_->setSuffix(QStringLiteral(" MB"));
    recv_buffer_spin_->setMaximumWidth(96);
    recv_buffer_spin_->setToolTip(QStringLiteral("RHX TCP 接收缓冲区；连接前修改会在下次连接生效"));
    connect(recv_buffer_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this](double v) { if (worker_) worker_->set_recv_buffer_mb(static_cast<float>(v)); });
    ctrl->addWidget(recv_buffer_spin_);

    acquire_btn_ = new QPushButton(QStringLiteral("连接"), control_bar);
    acquire_btn_->setObjectName("PrimaryButton");
    connect(acquire_btn_, &QPushButton::clicked, this, &MainWindow::on_acquire_clicked);
    ctrl->addWidget(acquire_btn_);

    clear_btn_ = new QPushButton(QStringLiteral("清除数据"), control_bar);
    connect(clear_btn_, &QPushButton::clicked, this, &MainWindow::on_clear_clicked);
    ctrl->addWidget(clear_btn_);

    ctrl->addWidget(vsep());

    ctrl->addWidget(new QLabel(QStringLiteral("阈值："), control_bar));
    threshold_mode_combo_ = new QComboBox(control_bar);
    threshold_mode_combo_->addItem(QStringLiteral("NSD倍数"), 0);
    threshold_mode_combo_->addItem(QStringLiteral("固定值"), 1);
    threshold_mode_combo_->setMinimumWidth(80);
    connect(threshold_mode_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &MainWindow::on_threshold_mode_changed);
    ctrl->addWidget(threshold_mode_combo_);

    multiplier_spin_ = new QDoubleSpinBox(control_bar);
    multiplier_spin_->setRange(0.5, 10.0);
    multiplier_spin_->setSingleStep(0.5);
    multiplier_spin_->setDecimals(1);
    multiplier_spin_->setValue(3.5);
    multiplier_spin_->setSuffix(QStringLiteral(" ×NSD"));
    multiplier_spin_->setToolTip(QStringLiteral("自动阈值 = 倍数 × 每通道噪声标准差 NSD"));
    connect(multiplier_spin_->findChild<QLineEdit*>(), &QLineEdit::returnPressed, this, [this] {
        on_multiplier_changed(multiplier_spin_->value());
        multiplier_spin_->clearFocus();
    });
    ctrl->addWidget(multiplier_spin_);

    threshold_spin_ = new QDoubleSpinBox(control_bar);
    threshold_spin_->setRange(-500.0, -5.0);
    threshold_spin_->setSingleStep(5.0);
    threshold_spin_->setDecimals(1);
    threshold_spin_->setValue(-50.0);
    threshold_spin_->setSuffix(QStringLiteral(" µV"));
    connect(threshold_spin_->findChild<QLineEdit*>(), &QLineEdit::returnPressed, this, [this] {
        on_threshold_changed(threshold_spin_->value());
        threshold_spin_->clearFocus();
    });
    threshold_spin_->setVisible(false);  // 默认 MAD倍数模式，只显示倍数框
    ctrl->addWidget(threshold_spin_);
    artifact_reject_check_ = new QCheckBox(QStringLiteral("抑制同步伪迹"), control_bar);
    connect(artifact_reject_check_, &QCheckBox::toggled, this, &MainWindow::on_artifact_toggled);
    ctrl->addWidget(artifact_reject_check_);

    ctrl->addWidget(vsep());

    ctrl->addWidget(new QLabel(QStringLiteral("分选算法："), control_bar));
    sorter_combo_ = new QComboBox(control_bar);
    sorter_combo_->addItem(QStringLiteral("PCA + GMM"), QStringLiteral("pca_gmm"));
    sorter_combo_->addItem(QStringLiteral("PCA + K-means"), QStringLiteral("pca_kmeans"));
    sorter_combo_->addItem(QStringLiteral("PCA + Bayesian EM"), QStringLiteral("pca_bayes"));
    sorter_combo_->setMinimumWidth(90);
    connect(sorter_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &MainWindow::on_sorter_changed);
    ctrl->addWidget(sorter_combo_);

    ctrl->addWidget(new QLabel(QStringLiteral("模式："), control_bar));
    mode_combo_ = new QComboBox(control_bar);
    mode_combo_->addItem(QStringLiteral("单通道"));
    mode_combo_->addItem(QStringLiteral("四通道联合"));
    mode_combo_->setMinimumWidth(80);
    ctrl->addWidget(mode_combo_);
    connect(mode_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int idx) {
        if (worker_) worker_->set_spatial_mode(idx == 1);
    });

    max_clusters_label_ = new QLabel(QStringLiteral("最大聚类数："), control_bar);
    ctrl->addWidget(max_clusters_label_);
    max_clusters_spin_ = new QSpinBox(control_bar);
    max_clusters_spin_->setRange(1, 8);
    max_clusters_spin_->setValue(4);
    connect(max_clusters_spin_, QOverload<int>::of(&QSpinBox::valueChanged),
            this, &MainWindow::on_max_clusters_changed);
    ctrl->addWidget(max_clusters_spin_);
    ctrl->addStretch(1);
    root->addWidget(control_bar);

    // 三标签页
    tabs_ = new QTabWidget(central);
    tabs_->setObjectName("RightTabs");
    multi_ = new MultiChannelPanel(state_, tabs_);
    row_view_ = new RowViewPanel(state_, tabs_);
    single_ = new SingleChannelPanel(state_, tabs_);
    tabs_->addTab(multi_, QStringLiteral("多通道视图"));
    tabs_->addTab(row_view_, QStringLiteral("逐通道视图"));
    tabs_->addTab(single_, QStringLiteral("单通道视图"));
    root->addWidget(tabs_, 1);

    // 状态栏
    auto* sb = new QStatusBar(this);
    setStatusBar(sb);
    fps_label_ = new QLabel(QStringLiteral("UI 刷新: 0.0 FPS"), sb);
    latency_label_ = new QLabel(QStringLiteral("分选延迟: 0.00 ms"), sb);
    dropped_label_ = new QLabel(QStringLiteral("丢帧数: 0"), sb);
    buffer_dropped_label_ = new QLabel(QStringLiteral("接收缓冲丢弃: 0 B / 0 次"), sb);
    artifact_label_ = new QLabel(QStringLiteral("伪迹抑制: 0"), sb);
    active_ch_label_ = new QLabel(QStringLiteral("激活通道: 128 / 1024"), sb);
    for (auto* w : {fps_label_, latency_label_, dropped_label_, buffer_dropped_label_,
                    artifact_label_, active_ch_label_})
        sb->addPermanentWidget(w);

    toast_ = new QLabel(this);
    toast_->setAttribute(Qt::WA_TransparentForMouseEvents, true);
    toast_->setAlignment(Qt::AlignCenter);
    toast_->hide();
    toast_timer_ = new QTimer(this);
    toast_timer_->setSingleShot(true);
    connect(toast_timer_, &QTimer::timeout, toast_, &QLabel::hide);

    // 顶部参数任一变更即持久化（重启保留）
    connect(source_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int){ save_settings(); });
    connect(recv_buffer_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double){ save_settings(); });
    connect(threshold_mode_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int){ save_settings(); });
    connect(multiplier_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double){ save_settings(); });
    connect(threshold_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double){ save_settings(); });
    connect(artifact_reject_check_, &QCheckBox::toggled, this, [this](bool){ save_settings(); });
    connect(sorter_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int){ save_settings(); });
    connect(mode_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int){ save_settings(); });
    connect(max_clusters_spin_, QOverload<int>::of(&QSpinBox::valueChanged), this, [this](int){ save_settings(); });

    update_algorithm_controls();
}

void MainWindow::apply_settings() {
    worker_->set_threshold(static_cast<float>(threshold_spin_->value()));
    worker_->set_auto_threshold(threshold_mode_combo_->currentIndex() == 0);
    worker_->set_threshold_multiplier(static_cast<float>(multiplier_spin_->value()));
    worker_->set_spatial_mode(mode_combo_->currentIndex() == 1);
    worker_->set_sorter(method_, max_clusters_spin_->value());
    worker_->set_artifact_rejection(artifact_reject_check_->isChecked());
}

void MainWindow::sync_controls() {
    bool running = worker_ && worker_->running();
    source_combo_->setEnabled(!running);      // 连接中禁改数据源（同原版）
    recv_buffer_spin_->setEnabled(!running);  // 连接中禁改缓冲区（需重连生效）
}

void MainWindow::on_acquire_clicked() {
    if (op_inflight_) return;  // 防重入（对齐原版 _op_inflight）
    op_inflight_ = true;
    int gen = ++op_generation_;
    acquire_btn_->setEnabled(false);
    if (worker_->running()) {
        acquire_btn_->setText(QStringLiteral("断开中…"));
        std::thread([this, gen] {
            worker_->stop();
            QMetaObject::invokeMethod(this, [this, gen] {
                if (gen != op_generation_) return;
                op_inflight_ = false;
                acquire_btn_->setText(QStringLiteral("连接"));
                acquire_btn_->setEnabled(true);
                sync_controls();
                show_toast(QStringLiteral("已断开数据源连接"));
            }, Qt::QueuedConnection);
        }).detach();
    } else {
        acquire_btn_->setText(QStringLiteral("连接中…"));
        apply_settings();
        std::thread([this, gen] {
            bool ok = worker_->start();
            QString st = QString::fromStdString(worker_->status());
            QMetaObject::invokeMethod(this, [this, gen, ok, st] {
                if (gen != op_generation_) return;
                op_inflight_ = false;
                acquire_btn_->setEnabled(true);
                if (ok) {
                    acquire_btn_->setText(QStringLiteral("断开"));
                    show_toast(QStringLiteral("已连接（%1 通道）").arg(state_->num_channels()));
                } else {
                    acquire_btn_->setText(QStringLiteral("连接"));
                    show_toast(st, false);
                }
                sync_controls();
            }, Qt::QueuedConnection);
        }).detach();
    }
}

void MainWindow::start_worker() {
    apply_settings();
    if (worker_->start()) {
        acquire_btn_->setText(QStringLiteral("断开"));
        show_toast(QStringLiteral("已连接（%1 通道）").arg(state_->num_channels()));
    } else {
        acquire_btn_->setText(QStringLiteral("连接"));
        show_toast(QString::fromStdString(worker_->status()), false);
    }
    sync_controls();
}

void MainWindow::load_settings() {
    QSettings s(QStringLiteral("IntanSorter"), QStringLiteral("IntanSorterGui"));
    const QSignalBlocker b1(source_combo_), b2(recv_buffer_spin_), b3(threshold_mode_combo_),
        b4(multiplier_spin_), b5(threshold_spin_), b6(artifact_reject_check_),
        b7(sorter_combo_), b8(mode_combo_), b9(max_clusters_spin_);
    source_combo_->setCurrentIndex(s.value("source", 0).toInt());
    recv_buffer_spin_->setValue(s.value("recv_buffer_mb", 4.0).toDouble());
    threshold_mode_combo_->setCurrentIndex(s.value("threshold_mode", 0).toInt());
    multiplier_spin_->setValue(s.value("multiplier", 3.5).toDouble());
    threshold_spin_->setValue(s.value("threshold", -50.0).toDouble());
    artifact_reject_check_->setChecked(s.value("artifact_reject", false).toBool());
    sorter_combo_->setCurrentIndex(s.value("sorter", 0).toInt());
    mode_combo_->setCurrentIndex(s.value("mode", 0).toInt());
    max_clusters_spin_->setValue(s.value("max_clusters", 4).toInt());
    method_ = sorter_combo_->currentIndex() == 1 ? sorter::ClusterMethod::Kmeans
              : (sorter_combo_->currentIndex() == 2 ? sorter::ClusterMethod::Bayes : sorter::ClusterMethod::Gmm);
    update_algorithm_controls();
    bool mad = threshold_mode_combo_->currentIndex() == 0;
    multiplier_spin_->setVisible(mad);
    threshold_spin_->setVisible(!mad);
}

void MainWindow::save_settings() {
    QSettings s(QStringLiteral("IntanSorter"), QStringLiteral("IntanSorterGui"));
    s.setValue("source", source_combo_->currentIndex());
    s.setValue("recv_buffer_mb", recv_buffer_spin_->value());
    s.setValue("threshold_mode", threshold_mode_combo_->currentIndex());
    s.setValue("multiplier", multiplier_spin_->value());
    s.setValue("threshold", threshold_spin_->value());
    s.setValue("artifact_reject", artifact_reject_check_->isChecked());
    s.setValue("sorter", sorter_combo_->currentIndex());
    s.setValue("mode", mode_combo_->currentIndex());
    s.setValue("max_clusters", max_clusters_spin_->value());
}

void MainWindow::show_toast(const QString& text, bool success, int duration_ms) {
    // 照搬原版 _show_toast：顶部居中、无按钮、自动消失（绿成功/红失败）。
    const char* bg = success ? "#DFF6DD" : "#FDE7E9";
    const char* fg = success ? "#123B12" : "#7A1A1A";
    toast_->setStyleSheet(QString("background-color:%1; color:%2; border-radius:6px;"
                                  " padding:6px 14px; font-weight:600;").arg(bg, fg));
    toast_->setText(text);
    toast_->adjustSize();
    int w = std::min(std::max(toast_->width() + 28, 260), std::max(220, width() - 40));
    int h = std::max(32, toast_->height() + 8);
    toast_->resize(w, h);
    toast_->move((width() - w) / 2, 8);
    toast_->show();
    toast_->raise();
    toast_timer_->start(duration_ms);
}

void MainWindow::on_clear_clicked() {
    state_->clear();
    if (worker_) worker_->reset_data();
}

void MainWindow::on_source_changed(int index) {
    auto mode = static_cast<SourceMode>(source_combo_->itemData(index).toInt());
    bool was_running = worker_ && worker_->running();
    if (worker_) worker_->stop();
    std::unique_ptr<BlockSource> src;
    if (mode == SourceMode::Mock) src = std::make_unique<MockSource>(state_->num_channels());
    else src = std::make_unique<RhxClient>();
    worker_ = std::make_unique<Worker>(state_, std::move(src));
    worker_->set_threshold(static_cast<float>(threshold_spin_->value()));
    worker_->set_sorter(method_, max_clusters_spin_->value());
    worker_->set_auto_threshold(threshold_mode_combo_->currentIndex() == 0);
    worker_->set_threshold_multiplier(static_cast<float>(multiplier_spin_->value()));
    worker_->set_artifact_rejection(artifact_reject_check_->isChecked());
    if (was_running) {
        start_worker();
    } else {
        acquire_btn_->setText(QStringLiteral("连接"));
    }
}

void MainWindow::on_threshold_changed(double v) {
    worker_->set_threshold(static_cast<float>(v));
    single_->set_threshold(static_cast<float>(v));
    row_view_->set_threshold(static_cast<float>(v));
    show_toast(QStringLiteral("阈值修改成功：%1 µV").arg(v, 0, 'f', 0));
}

void MainWindow::on_sorter_changed(int index) {
    QString key = sorter_combo_->itemData(index).toString();
    if (key == "pca_kmeans") method_ = sorter::ClusterMethod::Kmeans;
    else if (key == "pca_bayes") method_ = sorter::ClusterMethod::Bayes;
    else method_ = sorter::ClusterMethod::Gmm;
    worker_->set_sorter(method_, max_clusters_spin_->value());
    update_algorithm_controls();
}

void MainWindow::update_algorithm_controls() {
    // 最大聚类数仅 K-means 有意义（K 上限），其余算法自动选簇。
    QString key = sorter_combo_->currentData().toString();
    bool show_max_clusters = (key == "pca_kmeans");
    max_clusters_label_->setVisible(show_max_clusters);
    max_clusters_spin_->setVisible(show_max_clusters);
}

void MainWindow::on_max_clusters_changed(int v) {
    worker_->set_sorter(method_, v);
}

void MainWindow::on_threshold_mode_changed(int index) {
    bool mad = (index == 0);  // 0=MAD倍数（自动），1=固定值
    worker_->set_auto_threshold(mad);
    multiplier_spin_->setVisible(mad);
    threshold_spin_->setVisible(!mad);
}

void MainWindow::on_multiplier_changed(double v) {
    worker_->set_threshold_multiplier(static_cast<float>(v));
    show_toast(QStringLiteral("阈值倍数修改成功：%1 ×NSD").arg(v, 0, 'f', 1));
}

void MainWindow::on_artifact_toggled(bool on) {
    worker_->set_artifact_rejection(on);
}

void MainWindow::on_tick() {
    QWidget* cur = tabs_->currentWidget();
    if (cur == multi_) multi_->refresh();
    else if (cur == row_view_) row_view_->refresh();
    else if (cur == single_) single_->refresh();
    tick_count_++;
    fps_frames_++;
    qint64 elapsed = fps_timer_.elapsed();
    if (elapsed >= 1000) {
        double fps = fps_frames_ * 1000.0 / static_cast<double>(elapsed);
        fps_label_->setText(QStringLiteral("UI 刷新: %1 FPS").arg(fps, 0, 'f', 1));
        latency_label_->setText(QStringLiteral("分选延迟: %1 ms").arg(worker_->latency_ms(), 0, 'f', 2));
        dropped_label_->setText(QStringLiteral("丢帧数: %1").arg(worker_->dropped()));
        buffer_dropped_label_->setText(
            QStringLiteral("接收缓冲丢弃: %1 B / %2 次")
                .arg(static_cast<qlonglong>(worker_->buffer_dropped_bytes()))
                .arg(static_cast<qlonglong>(worker_->buffer_dropped_events())));
        artifact_label_->setText(QStringLiteral("伪迹抑制: %1").arg(worker_->artifacts_suppressed()));
        fps_frames_ = 0;
        fps_timer_.restart();
        active_ch_label_->setText(QStringLiteral("激活通道: %1 / 1024").arg(state_->num_channels()));
    }
}

}  // namespace app
