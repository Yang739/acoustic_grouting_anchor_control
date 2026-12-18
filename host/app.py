# -*- coding: utf-8 -*-
"""模块职责：可选的上位机 GUI——波形图、段号/状态/分级/建议、手动自动切换与日志面板。

依赖：host.controller（编排器）、core.models（快照）；PySide6/pyqtgraph 全部在 main() 内延迟导入。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 模块顶层绝不 import 任何 Qt 库，缺依赖时 import host.app 不报错；
    2. main() 在缺少 PySide6/pyqtgraph 时打印友好提示并返回 1，不影响无头演示与测试；
    3. GUI 只做观察者：通过 add_observer 接收快照，用 QTimer 驱动 controller.step()；
    4. MainWindow 在 main() 内定义（因需要 Qt 基类），对外行为与类图一致。
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Sequence

from core.models import RuntimeSnapshot, SystemState
from host.controller import GroutingController

GUI_INSTALL_HINT = "未安装 GUI 依赖，请执行：python -m pip install PySide6 pyqtgraph"


def build_parser() -> argparse.ArgumentParser:
    """用途：GUI 启动参数解析器（配置路径与段数）。"""
    parser = argparse.ArgumentParser(prog="python -m host.app", description="注浆锚杆自动控制上位机")
    parser.add_argument("--config", type=str, default="", help="自定义配置 JSON 路径")
    parser.add_argument("--segments", type=int, default=3, help="演示段数（默认 3）")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """用途：延迟导入 Qt 并启动窗口；缺依赖时给出中文提示并安全返回。"""
    try:
        from PySide6.QtCore import QTimer  # type: ignore[import-not-found]
        from PySide6.QtWidgets import (  # type: ignore[import-not-found]
            QApplication,
            QComboBox,
            QHBoxLayout,
            QLabel,
            QMainWindow,
            QPushButton,
            QTextEdit,
            QVBoxLayout,
            QWidget,
        )
        import pyqtgraph as pg  # type: ignore[import-not-found]
    except ImportError:
        print(GUI_INSTALL_HINT)
        return 1

    class MainWindow(QMainWindow):
        """主窗口：观察者视图 + 启动/停止 + 手动自动切换。"""

        def __init__(self, controller: GroutingController) -> None:
            """用途：构造窗口、波形图、状态标签、日志面板与定时驱动。"""
            super().__init__()
            self.controller: GroutingController = controller
            self.controller.add_observer(self.on_snapshot)
            self._log_lines: List[str] = []
            self._last_state: Optional[SystemState] = None

            self.setWindowTitle("声波感知式智能分段注浆锚杆自动控制系统")
            self.resize(1000, 700)

            central = QWidget(self)
            self.setCentralWidget(central)
            layout = QVBoxLayout(central)

            # 顶部信息栏
            info_layout = QHBoxLayout()
            self.state_label = QLabel("状态：待机")
            self.segment_label = QLabel("段号：-")
            self.pressure_label = QLabel("压力：0.0 kPa")
            self.grade_label = QLabel("分级：UNKNOWN")
            for label in (
                self.state_label,
                self.segment_label,
                self.pressure_label,
                self.grade_label,
            ):
                info_layout.addWidget(label)
            layout.addLayout(info_layout)

            # 波形图
            self.plot = pg.PlotWidget(title="实时声波波形")
            self.plot.setLabel("bottom", "采样点")
            self.plot.setLabel("left", "归一化幅值")
            self.curve = self.plot.plot([], [], pen="y")
            layout.addWidget(self.plot, stretch=3)

            # 建议与日志
            self.advice_label = QLabel("注浆建议：等待启动")
            self.advice_label.setWordWrap(True)
            layout.addWidget(self.advice_label)
            self.log_panel = QTextEdit()
            self.log_panel.setReadOnly(True)
            layout.addWidget(self.log_panel, stretch=2)

            # 控制栏
            control_layout = QHBoxLayout()
            self.start_button = QPushButton("启动自动控制")
            self.start_button.clicked.connect(self.on_start_clicked)
            self.stop_button = QPushButton("停止")
            self.stop_button.clicked.connect(self.on_stop_clicked)
            self.mode_combo = QComboBox()
            self.mode_combo.addItems(["自动", "手动"])
            self.mode_combo.currentTextChanged.connect(self.on_mode_toggled)
            control_layout.addWidget(self.start_button)
            control_layout.addWidget(self.stop_button)
            control_layout.addWidget(self.mode_combo)
            layout.addLayout(control_layout)

            self.timer = QTimer(self)
            self.timer.timeout.connect(self._on_tick)

        def on_snapshot(self, snapshot: RuntimeSnapshot) -> None:
            """用途：接收控制器快照，刷新波形、状态标签与日志面板。"""
            self.state_label.setText(f"状态：{snapshot.state.value}")
            self.segment_label.setText(f"段号：{snapshot.segment_id}")
            self.pressure_label.setText(f"压力：{snapshot.pressure_kpa:.1f} kPa")
            self.grade_label.setText(f"分级：{snapshot.grade.value}")
            self.advice_label.setText(f"注浆建议：{snapshot.advice}")
            samples = self.controller.last_samples
            if samples:
                # 波形点数较多时抽稀显示，保持绘制流畅
                step = max(1, len(samples) // 1000)
                self.curve.setData(list(range(0, len(samples), step)), samples[::step])
            if snapshot.state != self._last_state:
                self._last_state = snapshot.state
                self._append_log(f"[{snapshot.segment_id}] {snapshot.state.value}：{snapshot.message}")

        def on_start_clicked(self) -> None:
            """用途：初始化控制器并开始定时推进闭环。"""
            try:
                self.controller.initialize()
                self.timer.start(50)
                self._append_log("自动控制已启动")
            except Exception as exc:
                self._append_log(f"启动失败：{exc}")

        def on_stop_clicked(self) -> None:
            """用途：停止定时器并安全停泵。"""
            self.timer.stop()
            self.controller.stop()
            self._append_log("人工停止自动控制")

        def on_mode_toggled(self, mode: str) -> None:
            """用途：切换自动/手动；手动模式暂停自动 tick。"""
            if mode == "手动":
                self.timer.stop()
                self._append_log("已切换手动接管，自动 tick 暂停")
            else:
                self._append_log("已切换自动模式；如需继续请点击启动自动控制")

        def _on_tick(self) -> None:
            """用途：定时器回调，推进一个闭环 tick 并在结束时停止。"""
            snapshot = self.controller.step()
            if snapshot.state in (SystemState.COMPLETED, SystemState.FAULT):
                self.timer.stop()
                self._append_log(f"自动控制结束：{snapshot.state.value}，数据已入库")

        def _append_log(self, message: str) -> None:
            """用途：向日志面板追加一行中文信息。"""
            self._log_lines.append(message)
            self.log_panel.setPlainText("\n".join(self._log_lines[-300:]))

    args = build_parser().parse_args(argv)
    controller = GroutingController(config_path=args.config)
    if args.segments > 0:
        enabled = [
            item for item in controller.config["plan"]["segments"] if item.get("enabled", True)
        ]
        controller.config["plan"]["segments"] = enabled[: args.segments]

    application = QApplication(sys.argv)
    window = MainWindow(controller)
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
