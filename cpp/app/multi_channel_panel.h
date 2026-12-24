// Qt 多通道视图：8x8 网格波形叠加 + 分页（每页 64 通道，控件右下角）。
#ifndef APP_MULTI_CHANNEL_PANEL_H
#define APP_MULTI_CHANNEL_PANEL_H

#include <QWidget>
#include <QPixmap>
#include <QImage>
#include <memory>
#include <vector>

#include "state_store.h"

class QPushButton;
class QLabel;

namespace app {

class ChannelGrid : public QWidget {
    Q_OBJECT
public:
    explicit ChannelGrid(QWidget* parent = nullptr);
    void set_tiles(std::vector<QPixmap> tiles);
protected:
    void paintEvent(QPaintEvent* event) override;
private:
    std::vector<QPixmap> tiles_;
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
    int page_ = 0;
    static constexpr int kPageSize = 64;
    static constexpr int kCols = 8;
};

}  // namespace app

#endif  // APP_MULTI_CHANNEL_PANEL_H
