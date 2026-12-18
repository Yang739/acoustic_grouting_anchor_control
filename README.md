# 声波感知式智能分段注浆锚杆闭环控制软件系统

> 面向大学生创新训练计划的**实验室科研验证软件**：用纯 Python 复现
> "声波预扫描 → 智能判识 → 分段对位 → 逐段注浆 → 实时检测 → 达标自动切换 → 全过程入库"闭环。

## 1. 一句话说明

在没有 STM32 / 传感器 / 阀门 / 注浆泵等任何硬件的电脑上，一条命令即可跑通完整的 3 段闭环：

```bash
python -m host.demo_headless --segments 3
```

仿真后端（固定随机种子 42）会生成**随填充度增强的声波波形**，使达标判定自然地从"未达标"收敛到"达标"，
从而真实地驱动 FSM 完成"未达标持续注浆、达标自动切换下一段"。

## 2. 安装

要求 Python 3.10+（推荐 3.10 / 3.11 / 3.12）。

```bash
python -m pip install -r requirements.txt
```

GUI 依赖（PySide6 / pyqtgraph）默认不安装；需要界面时取消 `requirements.txt` 中对应两行的注释并重新安装，
或手动执行 `python -m pip install PySide6 pyqtgraph`。**无 GUI 环境不会影响无头演示与全部单元测试。**

## 3. 快速开始

| 目的 | 命令 |
|---|---|
| 跑完整闭环（默认 3 段） | `python -m host.demo_headless --segments 3` |
| 指定自定义配置 | `python -m host.demo_headless --config path/to/settings.json --segments 3` |
| 运行全部测试 | `python -m pytest tests/ -q` |
| 启动上位机 GUI（需先安装 Qt 依赖） | `python -m host.app` |

演示结束后会打印段数、判定次数与数据库/CSV 文件路径。默认数据库位于 `data/grouting.db`，
导出文件位于 `data/export_run_*.csv`。

## 4. 目录导航

```
config/     配置唯一来源（settings.json + 深合并加载器）
core/       领域核心：枚举/数据类、FSM、声波算法、决策引擎；不依赖硬件/DB/GUI
hal/        硬件适配层：抽象基类 + 仿真后端 + 串口后端（预留）
comm/       JSON 帧编解码（换行分隔，容错静默跳过）
data/       SQLite 表结构 + DataRepository（所有写库唯一入口）
host/       GroutingController 编排器、无头演示入口、可选 PySide6 GUI
firmware/   Arduino 下位机骨架（不要求编译，供硬件同学对接）
tests/      单元测试 + 端到端集成测试（无需硬件与网络）
docs/       PRD、架构设计、类图/时序图、使用与联调说明、代码摘要
```

## 5. 设计约定（速查）

- 分层铁律：`core/` 绝不 import HAL / GUI / DB / serial；上层依赖下层，反向禁止。
- 数据契约单一来源：所有枚举与数据类定义在 `core/models.py`。
- 状态机 11 状态 / 10 事件 / 7 指令；达标规则为"三选二 + 连续 3 次确认"。
- 单位：长度 mm、压力 kPa、时间 s、频率 Hz、声速 m/s；时间戳统一 ISO 8601 UTC。
- 通信帧：`{"type","seq","ts","payload"}` + `\n` 分隔，单帧上限 8 KB。
- 真机切换：只改 `config/settings.json` 的 `hardware.backend` 为 `"serial"` 并填串口号，核心代码零改动。

## 6. 后续工作

阈值（1.5 dB / 5% / 10%）为软件侧临时标定值，需在试验台用真实数据回归修正；
随机森林/CNN 训练、LoRa/4G 传输、动态成像属于 P1/P2，本期仅预留接口。

详细使用与联调步骤见 `docs/03-使用与联调说明.md`，代码结构与自测结论见 `docs/03-代码摘要.md`。
