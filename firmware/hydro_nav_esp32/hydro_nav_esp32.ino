/*
================================================================================
SYSTEM: Hydro-Nav Tactical OS - ESP32 Hardware Core
ARCHITECTURE: WebSocket Client (Connects to Python Master Node on Port 81)
FEATURES:
  - Step-and-Wait pulse execution with STEP_COMPLETE handshake
  - Continuous binary motor commands (FORWARD, REVERSE, TURN_LEFT, TURN_RIGHT, STOP)
  - Optional MPU6050 I2C IMU yaw integration (set USE_PHYSICAL_IMU 1)
  - Bench-test LED indicators + L298N H-bridge motor driver pin outputs
  - Automatic motor failsafe on WiFi or WebSocket disconnect
================================================================================
*/

#include <WiFi.h>
#include <WebSocketsClient.h>
#include <ArduinoJson.h>
#include <Wire.h>

#if __has_include("secrets.h")
  #include "secrets.h"
#else
  #define WIFI_SSID       "YOUR_WIFI_SSID"
  #define WIFI_PASSWORD   "YOUR_WIFI_PASSWORD"
  #define MASTER_NODE_IP  "192.168.1.100"
  #define MASTER_NODE_PORT 81
#endif

// ------------------------------------------------------------------------------
// Hardware Configuration
// ------------------------------------------------------------------------------
// Set to 1 if an MPU6050 is wired to I2C (SDA=21, SCL=22); 0 for bench simulation.
#define USE_PHYSICAL_IMU 0

// Bench LED pins (reflect steering / drive state)
#define LEFT_LED   5
#define RIGHT_LED  18

// L298N / H-Bridge motor driver pins (safe ESP32 GPIOs, I2C 21/22 kept free)
#define LEFT_IN1   25
#define LEFT_IN2   26
#define RIGHT_IN1  27
#define RIGHT_IN2  14

// MPU6050 I2C constants
static const uint8_t MPU_ADDR = 0x68;
static const float   GYRO_LSB_PER_DEG_S = 131.0f; // +/- 250 deg/s full scale

WebSocketsClient webSocket;

// Connection & Hardware State
bool   ws_connected   = false;
bool   imu_connected  = false;
float  current_yaw    = 0.0f;
float  gyro_z_bias    = 0.0f;
unsigned long last_imu_us = 0;

String current_cmd    = "STOP";
bool   is_moving      = false;

// Overflow-safe Step-and-Wait timer
bool          pulse_active      = false;
unsigned long pulse_start_ms    = 0;
unsigned long pulse_duration_ms = 0;

static float normalizeYaw(float deg) {
  while (deg > 180.0f)  deg -= 360.0f;
  while (deg < -180.0f) deg += 360.0f;
  return deg;
}

static void setMotorPins(int l1, int l2, int r1, int r2, int ledL, int ledR) {
  digitalWrite(LEFT_IN1, l1);
  digitalWrite(LEFT_IN2, l2);
  digitalWrite(RIGHT_IN1, r1);
  digitalWrite(RIGHT_IN2, r2);
  digitalWrite(LEFT_LED, ledL);
  digitalWrite(RIGHT_LED, ledR);
}

static void applyCommand(const String& rawCmd) {
  if (rawCmd == "FORWARD") {
    current_cmd = "FORWARD";
    setMotorPins(HIGH, LOW, HIGH, LOW, HIGH, HIGH);
    is_moving = true;
  } else if (rawCmd == "REVERSE") {
    current_cmd = "REVERSE";
    setMotorPins(LOW, HIGH, LOW, HIGH, HIGH, HIGH);
    is_moving = true;
  } else if (rawCmd == "LEFT" || rawCmd == "TURN_LEFT") {
    current_cmd = "LEFT";
    setMotorPins(LOW, HIGH, HIGH, LOW, HIGH, LOW);
    is_moving = true;
  } else if (rawCmd == "RIGHT" || rawCmd == "TURN_RIGHT") {
    current_cmd = "RIGHT";
    setMotorPins(HIGH, LOW, LOW, HIGH, LOW, HIGH);
    is_moving = true;
  } else {
    current_cmd = "STOP";
    setMotorPins(LOW, LOW, LOW, LOW, LOW, LOW);
    is_moving = false;
  }
}

static void stopAllAndResetPulse() {
  pulse_active = false;
  pulse_duration_ms = 0;
  applyCommand("STOP");
}

static void sendTelemetryJson(const char* eventName) {
  if (!ws_connected) return;

#if ARDUINOJSON_VERSION_MAJOR >= 7
  JsonDocument out;
#else
  StaticJsonDocument<192> out;
#endif
  if (eventName != nullptr) {
    out["event"] = eventName;
  }
  out["yaw"] = current_yaw;
  out["moving"] = is_moving;
  out["imu_connected"] = imu_connected;
  out["cmd"] = current_cmd;

  String json;
  serializeJson(out, json);
  webSocket.sendTXT(json);
}

static void finishPulse() {
  if (!pulse_active) return;
  pulse_active = false;
  pulse_duration_ms = 0;
  applyCommand("STOP");
  sendTelemetryJson("STEP_COMPLETE");
  Serial.println("[HANDSHAKE] STEP_COMPLETE sent.");
}

// ------------------------------------------------------------------------------
// Optional MPU6050 I2C Support
// ------------------------------------------------------------------------------
static bool initMPU6050() {
#if USE_PHYSICAL_IMU
  Wire.begin(21, 22);
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75); // WHO_AM_I
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)1) != 1) return false;
  uint8_t who = Wire.read();
  if (who != 0x68 && who != 0x70) return false;

  // Wake up MPU6050
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0x00);
  if (Wire.endTransmission(true) != 0) return false;

  // Gyro +/- 250 deg/s
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1B);
  Wire.write(0x00);
  Wire.endTransmission(true);

  delay(100);
  // Calibrate stationary gyro-Z bias
  long sum = 0;
  const int samples = 200;
  int valid = 0;
  for (int i = 0; i < samples; i++) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x47); // GYRO_ZOUT_H
    if (Wire.endTransmission(false) == 0 && Wire.requestFrom(MPU_ADDR, (uint8_t)2) == 2) {
      int16_t raw = (Wire.read() << 8) | Wire.read();
      sum += raw;
      valid++;
    }
    delay(3);
  }
  if (valid > 0) {
    gyro_z_bias = (float)sum / (float)valid;
  }
  last_imu_us = micros();
  return true;
#else
  return false;
#endif
}

static void updatePhysicalIMU() {
#if USE_PHYSICAL_IMU
  if (!imu_connected) return;
  unsigned long now_us = micros();
  float dt = (float)(now_us - last_imu_us) / 1000000.0f;
  last_imu_us = now_us;
  if (dt <= 0.0f || dt > 0.5f) return;

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x47);
  if (Wire.endTransmission(false) != 0) return;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)2) != 2) return;

  int16_t raw_gz = (Wire.read() << 8) | Wire.read();
  float gz_deg_s = ((float)raw_gz - gyro_z_bias) / GYRO_LSB_PER_DEG_S;
  if (fabsf(gz_deg_s) < 0.25f) gz_deg_s = 0.0f; // Deadband against drift
  current_yaw = normalizeYaw(current_yaw - gz_deg_s * dt);
#endif
}

// ------------------------------------------------------------------------------
// WebSocket Handler
// ------------------------------------------------------------------------------
void onWebSocketEvent(WStype_t type, uint8_t* payload, size_t length) {
  switch (type) {
    case WStype_CONNECTED:
      ws_connected = true;
      Serial.println("[NETWORK] Linked to Python Master Node.");
      sendTelemetryJson(nullptr);
      break;

    case WStype_DISCONNECTED:
      ws_connected = false;
      stopAllAndResetPulse();
      Serial.println("[NETWORK] Link lost. Motors stopped for safety.");
      break;

    case WStype_TEXT: {
#if ARDUINOJSON_VERSION_MAJOR >= 7
      JsonDocument doc;
#else
      StaticJsonDocument<256> doc;
#endif
      DeserializationError err = deserializeJson(doc, payload, length);
      if (err) {
        Serial.print("[JSON] Parse error: ");
        Serial.println(err.c_str());
        return;
      }

      const char* raw_cmd = doc["cmd"] | "STOP";
      long duration_ms = doc["duration_ms"] | 0;
      String cmd = String(raw_cmd);
      cmd.trim();
      cmd.toUpperCase();

      if (cmd == "STOP" || cmd == "IDLE") {
        stopAllAndResetPulse();
        return;
      }

      applyCommand(cmd);
      if (duration_ms > 0) {
        pulse_active = true;
        pulse_start_ms = millis();
        pulse_duration_ms = (unsigned long)duration_ms;
      } else {
        pulse_active = false;
        pulse_duration_ms = 0;
      }
      break;
    }

    default:
      break;
  }
}

void setup() {
  Serial.begin(115200);

  pinMode(LEFT_LED, OUTPUT);
  pinMode(RIGHT_LED, OUTPUT);
  pinMode(LEFT_IN1, OUTPUT);
  pinMode(LEFT_IN2, OUTPUT);
  pinMode(RIGHT_IN1, OUTPUT);
  pinMode(RIGHT_IN2, OUTPUT);
  stopAllAndResetPulse();

  imu_connected = initMPU6050();
  Serial.print("[IMU] Physical MPU6050: ");
  Serial.println(imu_connected ? "CONNECTED" : "DISABLED / NOT FOUND (simulated yaw)");

  Serial.print("[WIFI] Connecting to ");
  Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.print("\n[WIFI] Connected. IP: ");
  Serial.println(WiFi.localIP());

  webSocket.begin(MASTER_NODE_IP, MASTER_NODE_PORT, "/");
  webSocket.onEvent(onWebSocketEvent);
  webSocket.setReconnectInterval(3000);
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    if (ws_connected) {
      ws_connected = false;
    }
    stopAllAndResetPulse();
    delay(50);
    return;
  }

  webSocket.loop();
  updatePhysicalIMU();

  // Check overflow-safe timed pulse completion
  if (pulse_active && (millis() - pulse_start_ms) >= pulse_duration_ms) {
    finishPulse();
  }

  // 20 Hz telemetry tick (every 50 ms)
  static unsigned long last_telemetry_ms = 0;
  unsigned long now_ms = millis();
  if ((now_ms - last_telemetry_ms) >= 50) {
    last_telemetry_ms = now_ms;

    if (!imu_connected) {
      if (current_cmd == "LEFT") {
        current_yaw = normalizeYaw(current_yaw - 5.0f);
      } else if (current_cmd == "RIGHT") {
        current_yaw = normalizeYaw(current_yaw + 5.0f);
      }
    }

    sendTelemetryJson(nullptr);
  }
}
