// Qt 多通道视图：左侧全通道统计 + 右侧 8x8 分页波形网格（每页 64，右下角翻页）。
#ifndef APP_MULTI_CHANNEL_PANEL_H
#define APP_MULTI_CHANNEL_PANEL_H

#include <QWidget>
#include <QPixmap>
#include <QImage>
#include <QElapsedTimer>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "state_store.h"

class QPushButton;
class QLabel;
class QSplitter;

namespace app {

class ChannelGrid : public QWidget {
    Q_OBJECT
public:
    explicit ChannelGrid(QWidget* parent = nullptr);
    void set_tiles(std::vector<QPixmap> tiles, std::vector<int> channels);
protected:
    void paintEvent(QPaintEvent* event) override;
private:
    std::vector<QPixmap> tiles_;
    std::vector<int> channels_;
};

class MultiChannelPanel : public QWidget {
    Q_OBJECT
public:
    explicit MultiChannelPanel(std::shared_ptr<StateStore> state, QWidget* parent = nullptr);
    void refresh();

private slots:
    void prev_page();
    void next_page();

private:
    void render_page();
    int total_pages() const;

    std::shared_ptr<StateStore> state_;
    ChannelGrid* grid_;
    QPushButton* prev_btn_;
    QPushButton* next_btn_;
    QLabel* page_label_;
    std::map<std::string, QLabel*> stat_values_;
    std::map<std::string, QLabel*> stat_labels_;
    int page_ = 0;
    QElapsedTimer stats_timer_;
    QElapsedTimer render_timer_;
    static constexpr int kPageSize = 64;
    static constexpr int kCols = 8;
};

}  // namespace app

#endif  // APP_MULTI_CHANNEL_PANEL_H
