# 下位机 Arduino 骨架说明

> 文件：`grouting_anchor_controller.ino`（**不要求编译**，供硬件同学对接时按真机引脚/时序改造）。

## 1. 与上位机共享的约定

| 项目 | 约定 | 对应上位机位置 |
|---|---|---|
| 状态 | `IDLE / PRE_SCAN / IDENTIFY / ALIGN / GROUTING / DETECTING / JUDGING / SWITCHING / COMPLETED / FAULT / MANUAL` | `core/models.py::SystemState` |
| 事件 | `START / SCAN_DONE / FEATURES_READY / ALIGNED / GROUT_TICK / JUDGEMENT / TIMEOUT / STOP / MANUAL_OVERRIDE / RESET` | `core/models.py::FSMEvent` |
| 指令 | `MOVE_MOTOR / SET_VALVE / SET_PUMP / SAMPLE_ACOUSTIC / SWITCH_SEGMENT / FINISH / ALARM` | `core/models.py::CommandType` |
| 帧格式 | `{"type":"...","seq":N,"ts":"...","payload":{...}}\n` | `comm/frame.py::FrameCodec` |
| 波特率 | 115200（与 `config/settings.json` 的 `hardware.serial.baudrate` 一致） | `config/settings.json` |

**无需翻译表**：`.ino` 里的 cmd 字符串与上位机 `CommandType.value` 完全一致。

## 2. 引脚约定（示例值，真机标定后修改文件顶部常量）

| 常量 | 示例引脚 | 用途 |
|---|---|---|
| `PIN_MOTOR_STEP` / `PIN_MOTOR_DIR` | D2 / D3 | 步进电机驱动 STEP/DIR |
| `PIN_VALVE_1..3` | D4 / D5 / D6 | 三段阀门继电器/MOSFET |
| `PIN_PUMP_PWM` | D9 | 注浆泵 PWM 调速 |
| `PIN_PRESSURE_ADC` | A0 | 压力传感器模拟输入 |
| `PIN_ACOUSTIC_ADC` | A1 | 声波传感器模拟输入 |

单位约定：位置 mm、压力 kPa、时间 s、频率 Hz、波形归一化无量纲值。

## 3. 典型帧交互（与上位机时序图一致）

1. 上位机 `MOVE_MOTOR`：`{"cmd":"MOVE_MOTOR","position_mm":200}`
   → 下位机移动电机、触发 `EV_ALIGNED`、回 `ACK{"cmd":"MOVE_MOTOR","ok":true}`。
2. 上位机 `SET_VALVE`：`{"cmd":"SET_VALVE","segment_id":2,"open":true}` → `ACK`。
3. 上位机 `SET_PUMP`：`{"cmd":"SET_PUMP","on":true,"pressure_kpa":220}` → `ACK`。
4. 下位机周期发送 `STATUS`（电机位置/阀门/泵/压力）供上位机 `get_status()` 使用。
5. 下位机 `SCAN_DATA`：声波采样数组，供上位机去噪与特征提取。
6. 达标后上位机发送 `SWITCH_SEGMENT`，下位机关旧阀、移电机，再按 `ALIGNED` 开新阀。
7. 超压时下位机主动发 `ALERT{"level":"WARN","message":"pressure_over_limit"}`。

## 4. 与上位机联调步骤

1. 用 Arduino IDE 打开本文件（目录名需与文件名一致），选择对应板卡与端口。
2. 确认波特率 115200，编译并烧录；打开串口监视器应看到周期 `STATUS` 帧。
3. 上位机改 `config/settings.json`：`hardware.backend = "serial"`，`hardware.serial.port` 填实际端口。
4. 先单独测试对位/开阀/开泵 ACK，再跑 `python -m host.demo_headless --segments 1`。
5. 达标阈值目前由上位机判定；下位机只执行，不重复实现判定逻辑。

## 5. 已知限制

- 简易 JSON 解析只覆盖本骨架用到的键，不支持嵌套数组解析；正式对接建议换成 ArduinoJson。
- `ts` 字段示例用 `millis()`（毫秒整数），上位机 `FrameCodec.decode` 只做结构校验；正式对接请改真 RTC 的 ISO 8601 UTC 字符串。
- 电机步数/压力换算为示例值，必须按实际硬件标定；超限保护在下位机与上位机各做一遍（双保险）。
