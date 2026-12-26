#include "main_window.h"
#include "multi_channel_panel.h"
#include "row_view_panel.h"
#include "single_channel_panel.h"
#include "theme.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QSpinBox>
#include <QStatusBar>
#include <QTabWidget>
#include <QTimer>
#include <QVBoxLayout>

namespace app {

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent) {
    state_ = std::make_shared<StateStore>(128);
    worker_ = std::make_unique<Worker>(state_, 128);
    setup_ui();
    setStyleSheet(theme::light_stylesheet());
    setWindowTitle(QStringLiteral("Intan 1024 通道实时 Spike 分选监控系统"));
    resize(1360, 840);

    timer_ = new QTimer(this);
    connect(timer_, &QTimer::timeout, this, &MainWindow::on_tick);
    timer_->start(40);
    fps_timer_.start();

    worker_->start();
    acquire_btn_->setText(QStringLiteral("断开"));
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
    source_combo_->addItem(QStringLiteral("RHX"));
    source_combo_->setMinimumWidth(60);
    ctrl->addWidget(source_combo_);

    ctrl->addWidget(new QLabel(QStringLiteral("缓冲区："), control_bar));
    recv_buffer_spin_ = new QDoubleSpinBox(control_bar);
    recv_buffer_spin_->setRange(1.0, 16.0);
    recv_buffer_spin_->setValue(4.0);
    recv_buffer_spin_->setDecimals(0);
    recv_buffer_spin_->setSuffix(QStringLiteral(" MB"));
    recv_buffer_spin_->setMaximumWidth(96);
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
    threshold_spin_ = new QDoubleSpinBox(control_bar);
    threshold_spin_->setRange(-500.0, -5.0);
    threshold_spin_->setSingleStep(5.0);
    threshold_spin_->setDecimals(1);
    threshold_spin_->setValue(-50.0);
    threshold_spin_->setSuffix(QStringLiteral(" µV"));
    connect(threshold_spin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, &MainWindow::on_threshold_changed);
    ctrl->addWidget(threshold_spin_);

    auto_threshold_check_ = new QCheckBox(QStringLiteral("自动阈值"), control_bar);
    connect(auto_threshold_check_, &QCheckBox::toggled, this, &MainWindow::on_auto_threshold_toggled);
    ctrl->addWidget(auto_threshold_check_);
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

    max_clusters_label_ = new QLabel(QStringLiteral("最大聚类数："), control_bar);
    ctrl->addWidget(max_clusters_label_);
    max_clusters_spin_ = new QSpinBox(control_bar);
    max_clusters_spin_->setRange(1, 8);
    max_clusters_spin_->setValue(4);
    connect(max_clusters_spin_, QOverload<int>::of(&QSpinBox::valueChanged),
            this, &MainWindow::on_max_clusters_changed);
    ctrl->addWidget(max_clusters_spin_);

    ctrl->addWidget(new QLabel(QStringLiteral("波形窗："), control_bar));
    auto* detail_window_spin = new QSpinBox(control_bar);
    detail_window_spin->setRange(100, 5000);
    detail_window_spin->setSingleStep(100);
    detail_window_spin->setValue(600);
    detail_window_spin->setToolTip(QStringLiteral("unit 小窗/特征散点的近期波形条数（仿 TDT 可调窗，默认 600）"));
    connect(detail_window_spin, QOverload<int>::of(&QSpinBox::valueChanged),
            this, [this](int v) { state_->set_detail_window(v); });
    ctrl->addWidget(detail_window_spin);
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
    connect(row_view_, &RowViewPanel::channelSelected, this, [this](int ch) {
        single_->set_channel(ch);
        tabs_->setCurrentWidget(single_);
    });
    root->addWidget(tabs_, 1);

    // 状态栏
    auto* sb = new QStatusBar(this);
    setStatusBar(sb);
    fps_label_ = new QLabel(QStringLiteral("UI 刷新: 0.0 FPS"), sb);
    latency_label_ = new QLabel(QStringLiteral("分选延迟: 0.00 ms"), sb);
    dropped_label_ = new QLabel(QStringLiteral("丢帧数: 0"), sb);
    artifact_label_ = new QLabel(QStringLiteral("伪迹抑制: 0"), sb);
    active_ch_label_ = new QLabel(QStringLiteral("激活通道: 128 / 1024"), sb);
    for (auto* w : {fps_label_, latency_label_, dropped_label_, artifact_label_,
                    active_ch_label_})
        sb->addPermanentWidget(w);

    update_algorithm_controls();
}

void MainWindow::on_acquire_clicked() {
    if (worker_->running()) {
        worker_->stop();
        acquire_btn_->setText(QStringLiteral("连接"));
    } else {
        worker_->start();
        acquire_btn_->setText(QStringLiteral("断开"));
    }
}

void MainWindow::on_clear_clicked() { state_->clear(); }

void MainWindow::on_threshold_changed(double v) {
    worker_->set_threshold(static_cast<float>(v));
    single_->set_threshold(static_cast<float>(v));
    row_view_->set_threshold(static_cast<float>(v));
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

void MainWindow::on_auto_threshold_toggled(bool on) {
    worker_->set_auto_threshold(on);
    threshold_spin_->setEnabled(!on);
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
        artifact_label_->setText(QStringLiteral("伪迹抑制: %1").arg(worker_->artifacts_suppressed()));
        fps_frames_ = 0;
        fps_timer_.restart();
        active_ch_label_->setText(QStringLiteral("激活通道: %1 / 1024").arg(state_->num_channels()));
    }
}

}  // namespace app
