// Qt 主窗口（对应 Python MainWindow）：顶部控制栏 + 三标签页 + 底部状态栏。
#ifndef APP_MAIN_WINDOW_H
#define APP_MAIN_WINDOW_H

#include <QMainWindow>
#include <QElapsedTimer>
#include <memory>

#include "state_store.h"
#include "worker.h"

class QComboBox;
class QDoubleSpinBox;
class QSpinBox;
class QCheckBox;
class QPushButton;
class QLabel;
class QTabWidget;
class QTimer;

namespace app {

class MultiChannelPanel;
class SingleChannelPanel;
class RowViewPanel;

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow() override;

private slots:
    void on_acquire_clicked();
    void on_source_changed(int index);
    void on_clear_clicked();
    void on_threshold_changed(double v);
    void on_threshold_mode_changed(int index);
    void on_multiplier_changed(double v);
    void on_sorter_changed(int index);
    void on_max_clusters_changed(int v);
    void on_artifact_toggled(bool on);
    void on_tick();

private:
    void setup_ui();
    void update_algorithm_controls();
    void start_worker();
    void apply_settings();
    void sync_controls();
    void load_settings();
    void save_settings();
    void show_toast(const QString& text, bool success = true, int duration_ms = 1800);

    std::shared_ptr<StateStore> state_;
    std::unique_ptr<Worker> worker_;

    QComboBox* source_combo_;
    QDoubleSpinBox* recv_buffer_spin_;
    QPushButton* acquire_btn_;
    QPushButton* clear_btn_;
    QComboBox* threshold_mode_combo_;
    QDoubleSpinBox* multiplier_spin_;
    QDoubleSpinBox* threshold_spin_;
    QCheckBox* artifact_reject_check_;
    QComboBox* sorter_combo_;
    QComboBox* mode_combo_;
    QLabel* max_clusters_label_;
    QSpinBox* max_clusters_spin_;

    QTabWidget* tabs_;
    MultiChannelPanel* multi_;
    RowViewPanel* row_view_;
    SingleChannelPanel* single_;

    QLabel* fps_label_;
    QLabel* latency_label_;
    QLabel* dropped_label_;
    QLabel* buffer_dropped_label_;
    QLabel* artifact_label_;
    QLabel* active_ch_label_;

    QLabel* toast_;
    QTimer* toast_timer_;

    QTimer* timer_;
    int tick_count_ = 0;
    bool op_inflight_ = false;
    int op_generation_ = 0;
    QElapsedTimer fps_timer_;
    int fps_frames_ = 0;
    sorter::ClusterMethod method_ = sorter::ClusterMethod::Gmm;
};

}  // namespace app

#endif  // APP_MAIN_WINDOW_H
