"""RHX endpoint settings."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QWidget,
)

from ..io import RHXConnectionConfig


class SettingsDialog(QDialog):
    """Edit the command and data endpoints before connecting."""

    def __init__(self, host: str, mb: float, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("高级设置 · Intan RHX")
        form = QFormLayout(self)
        self.host = QLineEdit(host)
        form.addRow("RHX Host", self.host)
        self.ports = []
        for i, label in enumerate(("命令", "波形", "事件")):
            port = QSpinBox()
            port.setRange(1, 65535)
            port.setValue(5000 + i)
            self.ports.append(port)
            form.addRow(label, port)
        self.recv = QDoubleSpinBox()
        self.recv.setRange(0.25, 16)
        self.recv.setSingleStep(0.25)
        self.recv.setValue(mb)
        self.actual = QLabel("未连接")
        form.addRow("TCP 接收缓冲 (MiB)", self.recv)
        form.addRow("当前实值", self.actual)
        form.addRow(
            QLabel(
                "RHX → Remote TCP Control → Connect → Pending\n"
                "只读模式请先打开 HIGH 与事件输出。连接本程序后在 RHX 点 Run。\n"
                "控制模式会修改输出与阈值，断开时尝试恢复。"
            )
        )
        ok = QPushButton("完成")
        ok.clicked.connect(self.accept)
        form.addRow(ok)

    def config(self, read_only: bool) -> RHXConnectionConfig:
        """Capture Qt values on the GUI thread."""
        return RHXConnectionConfig(
            self.host.text().strip(),
            *[p.value() for p in self.ports],
            read_only=read_only,
            recv_buffer_bytes=round(self.recv.value() * 2**20),
        )
