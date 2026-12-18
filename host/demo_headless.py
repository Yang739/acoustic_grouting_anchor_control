# -*- coding: utf-8 -*-
"""模块职责：无头演示入口，用命令行一条命令在无 GUI/无硬件环境跑完整闭环并落库。

依赖：argparse/sys/pathlib、host.controller、core.models；绝不导入 PySide6 / pyqtgraph。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. --segments N 会截取配置中的前 N 个启用段，便于 QA 快速验证；
    2. 观察者只在状态/段号变化时打印，避免逐 tick 刷屏；
    3. 所有异常在 main() 内部转为友好提示与退出码，不向用户抛栈。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from config import load_standard_table
from core.models import RuntimeSnapshot, SystemState
from host.controller import GroutingController


def build_parser() -> argparse.ArgumentParser:
    """用途：构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="python -m host.demo_headless",
        description="声波感知式分段注浆锚杆自动控制——无头仿真演示",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="自定义配置 JSON 路径（默认读取 config/settings.json，可用环境变量 ACOUSTIC_CONFIG 覆盖）",
    )
    parser.add_argument(
        "--segments",
        type=int,
        default=3,
        help="本次演示的注浆段数（默认 3，最多使用配置中启用的段）",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=60.0,
        help="自动控制流程最长运行墙钟时间（秒，默认 60）",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="只打印结果摘要，不打印每个状态变化",
    )
    parser.add_argument(
        "--show-standard",
        action="store_true",
        help="只打印四级注浆标准表（压力区间/浆液/控制说明/判据），不启动自动控制流程",
    )
    return parser


class StatePrinter:
    """观察者：在状态或段号变化时打印一行中文进度。"""

    def __init__(self, quiet: bool = False) -> None:
        """用途：构造打印器，quiet=True 时完全静默。"""
        self.quiet: bool = quiet
        self._last_state: Optional[SystemState] = None
        self._last_segment: int = -1
        self.lines: List[str] = []

    def __call__(self, snapshot: RuntimeSnapshot) -> None:
        """用途：接收快照并按变化打印，格式为'[段号] 状态：说明'。"""
        if self.quiet:
            return
        if snapshot.state == self._last_state and snapshot.segment_id == self._last_segment:
            return
        self._last_state = snapshot.state
        self._last_segment = snapshot.segment_id
        line = f"[段 {snapshot.segment_id}] {snapshot.state.value}：{snapshot.message}"
        self.lines.append(line)
        print(line, flush=True)


def apply_segment_limit(controller: GroutingController, segments: int) -> None:
    """用途：按 --segments 截取配置中段序列（只保留启用段的前 N 个）。"""
    if segments <= 0:
        return
    enabled = [item for item in controller.config["plan"]["segments"] if item.get("enabled", True)]
    controller.config["plan"]["segments"] = enabled[:segments]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """用途：程序入口，返回 0 表示闭环成功完成，非 0 表示失败。"""
    args = build_parser().parse_args(argv)
    controller = GroutingController(config_path=args.config)

    if args.show_standard:
        grading_config = dict(controller.config.get("grading", {}) or {})
        table = load_standard_table(str(grading_config.get("standard_table_path", "")))
        print("来源：", grading_config.get("standard_table_path", "config/standard_table.json"))
        print(table.format_table())
        return 0

    apply_segment_limit(controller, args.segments)

    printer = StatePrinter(quiet=args.quiet)
    controller.add_observer(printer)

    try:
        controller.initialize()
        controller.run(max_seconds=args.max_seconds)
    except KeyboardInterrupt:
        print("\n用户中断演示，正在安全收尾……")
        controller.stop()
        return 130
    except Exception as exc:  # 绝不把异常栈抛给终端用户
        print(f"演示启动失败：{exc}", file=sys.stderr)
        return 1

    state = controller.fsm.state.value if controller.fsm else "UNKNOWN"
    print("\n========== 自动控制流程完成 ==========")
    print(f"最终状态：{state}")
    print(f"本次运行 run_id：{controller.run_id}")
    print(f"演示段数：{min(args.segments, len(controller.config['plan']['segments']))}")
    if controller.repository is not None:
        print(f"样本记录数：{controller.repository.count_samples(controller.run_id)}")
    print(f"数据库文件：{controller.config['database']['path']}")
    print(f"导出数据文件：{controller.export_path}")
    if state != SystemState.COMPLETED.value:
        print("提示：流程未正常完成，请查看日志 logs/run.log 与事件表。", file=sys.stderr)
        return 2
    print("自动控制流程完成，共 {} 段，数据已入库。".format(
        min(args.segments, len(controller.config["plan"]["segments"]))
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
