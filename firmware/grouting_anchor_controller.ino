/*
 * 模块职责：下位机（Arduino）控制骨架——与上位机同构的 11 状态 FSM、
 *          电机/阀门/泵/ADC 声波采样与 JSON 帧收发（换行分隔）。
 * 依赖：Arduino 核心库（HardwareSerial / String / millis），不依赖第三方库。
 * 作者：寇豆码（Kou，工程师），供硬件同学对接，本文件不要求编译。
 * 关键约定：
 *   1. 状态/指令字符串与上位机 core/models.py 完全一致，无需翻译表；
 *   2. 帧格式：{"type":"COMMAND","seq":12,"ts":"...","payload":{...}}\n；
 *   3. 达标切换由上位机声波判定后下发 SWITCH_SEGMENT，下位机只负责执行；
 *   4. 所有引脚号、采样率、压力换算均为示例值，真机标定后在此文件修改。
 */

#include <Arduino.h>

// ===== 引脚与采样参数（示例值，真机标定后修改）=====
const int PIN_MOTOR_STEP   = 2;   // 步进电机 STEP
const int PIN_MOTOR_DIR    = 3;   // 步进电机 DIR
const int PIN_VALVE_1      = 4;   // 第 1 段阀门
const int PIN_VALVE_2      = 5;   // 第 2 段阀门
const int PIN_VALVE_3      = 6;   // 第 3 段阀门
const int PIN_PUMP_PWM     = 9;   // 注浆泵 PWM 调速
const int PIN_PRESSURE_ADC = A0;  // 压力传感器模拟输入
const int PIN_ACOUSTIC_ADC = A1;  // 声波传感器模拟输入

const int   SEGMENT_COUNT       = 3;      // 段数
const long  SAMPLE_RATE_HZ      = 10000;  // 声波采样率（Hz）
const int   SAMPLE_COUNT        = 200;    // 单帧回传的采样点数（演示用）
const float PRESSURE_SCALE      = 0.5;    // ADC 码值 → kPa 的换算系数（示例）
const float MAX_PRESSURE_KPA    = 400.0;  // 压力硬上限
const long  FRAME_INTERVAL_MS   = 20;     // STATUS 心跳周期（毫秒）

// ===== 状态枚举：与 core.models.SystemState 一一对应 =====
enum State {
  ST_IDLE, ST_PRE_SCAN, ST_IDENTIFY, ST_ALIGN, ST_GROUTING,
  ST_DETECTING, ST_JUDGING, ST_SWITCHING, ST_COMPLETED, ST_FAULT, ST_MANUAL
};

// ===== 事件枚举：与 core.models.FSMEvent 一一对应 =====
enum Event {
  EV_START, EV_SCAN_DONE, EV_FEATURES_READY, EV_ALIGNED, EV_GROUT_TICK,
  EV_JUDGEMENT, EV_TIMEOUT, EV_STOP, EV_MANUAL_OVERRIDE, EV_RESET
};

// ===== 指令字符串：与 core.models.CommandType.value 完全一致 =====
const char* CMD_MOVE_MOTOR     = "MOVE_MOTOR";
const char* CMD_SET_VALVE      = "SET_VALVE";
const char* CMD_SET_PUMP       = "SET_PUMP";
const char* CMD_SAMPLE_ACOUSTIC= "SAMPLE_ACOUSTIC";
const char* CMD_SWITCH_SEGMENT = "SWITCH_SEGMENT";
const char* CMD_FINISH         = "FINISH";
const char* CMD_ALARM          = "ALARM";

// ===== 全局状态 =====
State  currentState     = ST_IDLE;
int    currentSegment   = 1;      // 当前段号（1 起）
float  targetPositionMm = 0.0;    // 电机目标位置（mm）
float  currentPositionMm= 0.0;    // 电机当前位置（mm，示例：按步数换算）
float  targetPressureKpa= 0.0;    // 目标压力（kPa）
bool   pumpOn           = false;  // 泵状态
bool   valveOpen[SEGMENT_COUNT + 1] = {false};  // 阀门状态（索引 1..N）
int    frameSeq         = 0;      // 发送帧序号（单调递增）
String inputBuffer      = "";     // 串口行缓冲
unsigned long lastStatusMs = 0;   // 上次发送 STATUS 的时间

// ===== 工具函数：把状态枚举转成与上位机一致的字符串 =====
const char* stateToString(State state) {
  switch (state) {
    case ST_IDLE:       return "IDLE";
    case ST_PRE_SCAN:   return "PRE_SCAN";
    case ST_IDENTIFY:   return "IDENTIFY";
    case ST_ALIGN:      return "ALIGN";
    case ST_GROUTING:   return "GROUTING";
    case ST_DETECTING:  return "DETECTING";
    case ST_JUDGING:    return "JUDGING";
    case ST_SWITCHING:  return "SWITCHING";
    case ST_COMPLETED:  return "COMPLETED";
    case ST_FAULT:      return "FAULT";
    case ST_MANUAL:     return "MANUAL";
    default:            return "UNKNOWN";
  }
}

// ===== 工具函数：从字符串解析上位机下发的指令枚举 =====
bool parseCommand(const String& text, String& cmdOut) {
  int start = text.indexOf("\"cmd\":");
  if (start < 0) return false;
  start += 6;
  while (start < (int)text.length() && text.charAt(start) == ' ') start++;
  if (text.charAt(start) != '"') return false;
  int end = text.indexOf('"', start + 1);
  if (end < 0) return false;
  cmdOut = text.substring(start + 1, end);
  return true;
}

// ===== 工具函数：从 payload 中提取数字 / 布尔值（简易 JSON 解析示例）=====
float extractNumber(const String& text, const String& key, float fallback) {
  String pattern = "\"" + key + "\":";
  int start = text.indexOf(pattern);
  if (start < 0) return fallback;
  start += pattern.length();
  String digits = "";
  for (int i = start; i < (int)text.length() && i < start + 24; i++) {
    char c = text.charAt(i);
    if (c == '-' || c == '.' || (c >= '0' && c <= '9')) digits += c;
    else break;
  }
  return digits.length() > 0 ? digits.toFloat() : fallback;
}

bool extractBool(const String& text, const String& key, bool fallback) {
  String pattern = "\"" + key + "\":";
  int start = text.indexOf(pattern);
  if (start < 0) return fallback;
  String tail = text.substring(start + pattern.length(), start + pattern.length() + 6);
  tail.trim();
  if (tail.startsWith("true")) return true;
  if (tail.startsWith("false")) return false;
  return fallback;
}

// ===== 通信：发送一帧 JSON（type / seq / ts / payload）=====
void sendFrame(const char* type, const String& payload) {
  frameSeq++;
  Serial.print("{\"type\":\"");
  Serial.print(type);
  Serial.print("\",\"seq\":");
  Serial.print(frameSeq);
  Serial.print(",\"ts\":\"");
  Serial.print(String(millis()));
  Serial.print("\",\"payload\":");
  Serial.print(payload);
  Serial.println("}");
}

// ===== 通信：发送 ACK 帧 =====
void sendAck(const String& cmd, bool ok) {
  String payload = "{\"cmd\":\"" + cmd + "\",\"ok\":" + String(ok ? "true" : "false") + "}";
  sendFrame("ACK", payload);
}

// ===== 通信：发送 STATUS 帧（语义与上位机 HardwareStatus 一致）=====
void sendStatus() {
  String valves = "{";
  for (int i = 1; i <= SEGMENT_COUNT; i++) {
    if (i > 1) valves += ",";
    valves += "\"" + String(i) + "\":" + String(valveOpen[i] ? "true" : "false");
  }
  valves += "}";
  String payload = "{\"state\":\"" + String(stateToString(currentState)) + "\"";
  payload += ",\"segment_id\":" + String(currentSegment);
  payload += ",\"motor_position_mm\":" + String(currentPositionMm, 2);
  payload += ",\"pump_on\":" + String(pumpOn ? "true" : "false");
  payload += ",\"pressure_kpa\":" + String(readPressureKpa(), 2);
  payload += ",\"valves\":" + valves + "}";
  sendFrame("STATUS", payload);
}

// ===== 硬件：读取压力（ADC 码值换算为 kPa）=====
float readPressureKpa() {
  int raw = analogRead(PIN_PRESSURE_ADC);
  float pressure = raw * (5.0 / 1023.0) * PRESSURE_SCALE * 100.0;
  if (pressure > MAX_PRESSURE_KPA) {
    sendFrame("ALERT", "{\"level\":\"WARN\",\"message\":\"pressure_over_limit\"}");
  }
  return pressure;
}

// ===== 硬件：电机移动到目标位置（步进脉冲示例）=====
bool moveMotorTo(float positionMm) {
  targetPositionMm = constrain(positionMm, 0.0, 400.0);
  float delta = targetPositionMm - currentPositionMm;
  digitalWrite(PIN_MOTOR_DIR, delta >= 0 ? HIGH : LOW);
  long steps = (long)(fabs(delta) * 20.0);  // 示例：1mm = 20 步
  for (long i = 0; i < steps && i < 8000; i++) {
    digitalWrite(PIN_MOTOR_STEP, HIGH);
    delayMicroseconds(500);
    digitalWrite(PIN_MOTOR_STEP, LOW);
    delayMicroseconds(500);
  }
  currentPositionMm = targetPositionMm;
  return true;
}

// ===== 硬件：打开/关闭第 segmentId 段阀门 =====
bool setValve(int segmentId, bool openFlag) {
  if (segmentId < 1 || segmentId > SEGMENT_COUNT) return false;
  valveOpen[segmentId] = openFlag;
  int pins[] = {0, PIN_VALVE_1, PIN_VALVE_2, PIN_VALVE_3};
  digitalWrite(pins[segmentId], openFlag ? HIGH : LOW);
  return true;
}

// ===== 硬件：启停泵并设置目标压力（PWM 占空比示例）=====
bool setPump(bool onFlag, float pressureKpa) {
  pumpOn = onFlag;
  targetPressureKpa = constrain(pressureKpa, 0.0, MAX_PRESSURE_KPA);
  int duty = (int)(targetPressureKpa / MAX_PRESSURE_KPA * 255.0);
  analogWrite(PIN_PUMP_PWM, onFlag ? duty : 0);
  return true;
}

// ===== 硬件：采集一段声波波形并以 SCAN_DATA 帧回传 =====
void sampleAndSendAcoustic() {
  String samples = "[";
  for (int i = 0; i < SAMPLE_COUNT; i++) {
    if (i > 0) samples += ",";
    int value = analogRead(PIN_ACOUSTIC_ADC);
    samples += String((value - 512) / 512.0, 4);  // 归一化到 [-1,1]
    delayMicroseconds(1000000 / SAMPLE_RATE_HZ);
  }
  samples += "]";
  String payload = "{\"segment_id\":" + String(currentSegment);
  payload += ",\"sample_rate_hz\":" + String(SAMPLE_RATE_HZ);
  payload += ",\"samples\":" + samples + "}";
  sendFrame("SCAN_DATA", payload);
}

// ===== FSM：事件驱动迁移，与上位机 GroutingFSM 语义对应 =====
void processEvent(Event event) {
  switch (event) {
    case EV_START:
      if (currentState == ST_IDLE) {
        currentState = ST_PRE_SCAN;
        sampleAndSendAcoustic();  // 预扫描：采集基线波形
      }
      break;
    case EV_SCAN_DONE:
      currentState = ST_IDENTIFY;
      break;
    case EV_FEATURES_READY:
      currentState = ST_ALIGN;
      moveMotorTo(targetPositionMm);
      break;
    case EV_ALIGNED:
      currentState = ST_GROUTING;
      setValve(currentSegment, true);
      setPump(true, targetPressureKpa);
      break;
    case EV_GROUT_TICK:
      if (currentState == ST_GROUTING || currentState == ST_DETECTING) {
        currentState = ST_DETECTING;
        sampleAndSendAcoustic();  // 实时检测：波形交由上位机判定
      }
      break;
    case EV_JUDGEMENT:
      currentState = ST_JUDGING;
      break;
    case EV_TIMEOUT:
      currentState = ST_FAULT;
      setPump(false, 0.0);
      sendFrame("ALERT", "{\"level\":\"ERROR\",\"message\":\"grouting_timeout\"}");
      break;
    case EV_STOP:
      currentState = ST_COMPLETED;
      setPump(false, 0.0);
      break;
    case EV_MANUAL_OVERRIDE:
      currentState = ST_MANUAL;
      setPump(false, 0.0);
      break;
    case EV_RESET:
      currentState = ST_IDLE;
      setPump(false, 0.0);
      currentSegment = 1;
      break;
    default:
      break;
  }
}

// ===== 通信：处理上位机下发的 COMMAND 帧 =====
void handleCommandFrame(const String& frame) {
  String cmd;
  if (!parseCommand(frame, cmd)) return;

  if (cmd == CMD_MOVE_MOTOR) {
    float position = extractNumber(frame, "position_mm", currentPositionMm);
    bool ok = moveMotorTo(position);
    processEvent(EV_ALIGNED);
    sendAck(cmd, ok);
  } else if (cmd == CMD_SET_VALVE) {
    int segment = (int)extractNumber(frame, "segment_id", currentSegment);
    bool openFlag = extractBool(frame, "open", false);
    bool ok = setValve(segment, openFlag);
    sendAck(cmd, ok);
  } else if (cmd == CMD_SET_PUMP) {
    bool onFlag = extractBool(frame, "on", false);
    float pressure = extractNumber(frame, "pressure_kpa", 0.0);
    bool ok = setPump(onFlag, pressure);
    sendAck(cmd, ok);
  } else if (cmd == CMD_SAMPLE_ACOUSTIC) {
    sampleAndSendAcoustic();
    sendAck(cmd, true);
  } else if (cmd == CMD_SWITCH_SEGMENT) {
    int next = (int)extractNumber(frame, "segment_id", currentSegment + 1);
    setValve(currentSegment, false);
    if (next >= 1 && next <= SEGMENT_COUNT) {
      currentSegment = next;
      processEvent(EV_FEATURES_READY);  // 重新对位 → GROUTING
      sendAck(cmd, true);
    } else {
      currentState = ST_COMPLETED;
      sendFrame("ACK", "{\"cmd\":\"SWITCH_SEGMENT\",\"ok\":true,\"reason\":\"no_more_segments\"}");
    }
  } else if (cmd == CMD_FINISH) {
    processEvent(EV_STOP);
    sendAck(cmd, true);
  } else if (cmd == CMD_ALARM) {
    sendFrame("ALERT", "{\"level\":\"WARN\",\"message\":\"host_alarm\"}");
  } else {
    sendAck(cmd, false);  // 未知指令：明确回复失败，便于上位机定位
  }
}

// ===== 初始化 =====
void setup() {
  Serial.begin(115200);
  pinMode(PIN_MOTOR_STEP, OUTPUT);
  pinMode(PIN_MOTOR_DIR, OUTPUT);
  for (int i = 1; i <= SEGMENT_COUNT; i++) {
    pinMode(i == 1 ? PIN_VALVE_1 : (i == 2 ? PIN_VALVE_2 : PIN_VALVE_3), OUTPUT);
  }
  pinMode(PIN_PUMP_PWM, OUTPUT);
  setPump(false, 0.0);
  currentState = ST_IDLE;
  sendStatus();
}

// ===== 主循环：收帧 + 周期状态上报 + 安全监控 =====
void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      inputBuffer.trim();
      if (inputBuffer.length() > 0) handleCommandFrame(inputBuffer);
      inputBuffer = "";
    } else if (inputBuffer.length() < 1024) {
      inputBuffer += c;
    }
  }

  if (millis() - lastStatusMs >= FRAME_INTERVAL_MS) {
    lastStatusMs = millis();
    sendStatus();
    if (currentState == ST_GROUTING || currentState == ST_DETECTING) {
      processEvent(EV_GROUT_TICK);  // 周期采样交上位机判定
    }
    if (readPressureKpa() > MAX_PRESSURE_KPA) {
      processEvent(EV_TIMEOUT);
    }
  }
}
