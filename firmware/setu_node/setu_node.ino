/*
 * SETU node - ESP32-S3 + Sensirion SPS30 + Plantower PMS5003 + BME280
 *             + RS485 ultrasonic anemometer
 *
 * STATUS: written against the vendor libraries' documented APIs and the pure
 * logic in node_logic.h (which IS compiled and tested on a host). This sketch
 * itself has not been built for, or flashed to, a board. First bench action:
 * build it, then read firmware/README.md "Bring-up".
 *
 * The one job this firmware has that a generic sensor sketch does not: it must
 * never present a reading it cannot defend. Every frame carries the humidity it
 * was taken at, a health byte, and a sequence number, and a value that was not
 * measured is JSON null - never 0, because a dead optical bench reports a
 * plausible zero and must not be allowed to look like clean air.
 *
 * Pin map (ESP32-S3-DevKitC-1):
 *   SPS30   TX -> GPIO 18 (RX), RX <- GPIO 17 (TX), 3V3, GND       [UART2]
 *   PMS5003 TX -> GPIO  8 (RX), RX <- GPIO  9 (TX), 5V, GND        [UART1]
 *   BME280  SDA = GPIO 21, SCL = GPIO 20                           [I2C 0x76]
 *   MAX485  RE/DE -> GPIO 4, RXD -> GPIO 11, TXD -> GPIO 10        [UART0, remapped]
 *   BATTERY divider (2:1) -> GPIO 1 (ADC1_CH0)
 *   STATUS LED <- GPIO 2;  TAMPER switch -> GPIO 6 (pull-up, opens on entry)
 * The serial console runs on the native USB port (USB CDC On Boot = Enabled),
 * which is what frees UART0 for the anemometer.
 *
 * Libraries:
 *   Sensirion UART SPS30         ^1.0   (sensirion/arduino-uart-sps30)
 *   Adafruit BME280 Library      ^2.2
 *   ESP32 core: WiFiClientSecure, HTTPClient, esp_task_wdt
 */

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <esp_task_wdt.h>
#include <time.h>

#include <Adafruit_BME280.h>
#include <SensirionUartSps30.h>

#include "node_logic.h"
#include "secrets.h"      /* copy secrets.example.h; never commit the copy */

using namespace setu;

/* ------------------------------------------------------------------ config */

/* 300 s matches configs/rajkot.yaml. Suppression on an arterial lasts roughly
 * 62 minutes, so a network reporting hourly cannot see the lever being pulled. */
static const uint32_t SAMPLE_PERIOD_MS = 300UL * 1000UL;
static const uint32_t SPS_WARMUP_MS    = 15UL * 1000UL;   /* fan + laser settle */
static const size_t   FRAME_CAP        = 768;
static const uint8_t  CACHE_FRAMES     = 48;              /* ~4 h offline        */
static const uint8_t  BATCH_MAX        = 12;
static const uint8_t  WIND_ADDR        = 1;
static const uint8_t  BME_ADDR         = 0x76;
static const uint32_t WDT_SECONDS      = 90;
static const uint16_t LOW_BATTERY_MV   = 3500;

#define PIN_SPS_RX 18
#define PIN_SPS_TX 17
#define PIN_PMS_RX  8
#define PIN_PMS_TX  9
#define PIN_RS_RX  11
#define PIN_RS_TX  10
#define PIN_RS_DE   4
#define PIN_LED     2
#define PIN_TAMPER  6
#define PIN_BATT    1

HardwareSerial spsSerial(2);
HardwareSerial pmsSerial(1);
HardwareSerial rsSerial(0);
SensirionUartSps30 sps30;
Adafruit_BME280 bme;
static bool bmeReady = false;

/* ----------------------------------------------------------- store-forward */

static char     cache[CACHE_FRAMES][FRAME_CAP];
static uint8_t  cacheHead = 0, cacheCount = 0;
static uint32_t seq = 0;

/* When the buffer is full the OLDEST frame is dropped, not the newest: the
 * newest describes the air now, and the dropout shows up as a gap in `seq`
 * that the server counts rather than a silent hole. */
static void cachePush(const char *frame) {
  strncpy(cache[cacheHead], frame, FRAME_CAP - 1);
  cache[cacheHead][FRAME_CAP - 1] = 0;
  cacheHead = (cacheHead + 1) % CACHE_FRAMES;
  if (cacheCount < CACHE_FRAMES) cacheCount++;
}

static const char *cacheAt(uint8_t i) {          /* i = 0 is the oldest */
  uint8_t idx = (cacheHead + CACHE_FRAMES - cacheCount + i) % CACHE_FRAMES;
  return cache[idx];
}

/* ------------------------------------------------------------------ upload */

static bool postBatch(uint8_t n) {
  if (WiFi.status() != WL_CONNECTED) return false;
  static char body[BATCH_MAX * FRAME_CAP + 32];
  size_t off = snprintf(body, sizeof body, "{\"frames\":[");
  for (uint8_t i = 0; i < n; i++) {
    off += snprintf(body + off, sizeof body - off, "%s%s", i ? "," : "", cacheAt(i));
  }
  snprintf(body + off, sizeof body - off, "]}");

  WiFiClientSecure client;
  client.setCACert(ROOT_CA_PEM);     /* verified TLS: no setInsecure(), ever */
  client.setTimeout(15);
  HTTPClient http;
  String url = String("https://") + SERVER_HOST + ":" + SERVER_PORT + INGEST_PATH;
  if (!http.begin(client, url)) return false;
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-Token", DEVICE_TOKEN);
  int code = http.POST((uint8_t *)body, strlen(body));
  http.end();
  /* 2xx: the server has them, including any it called duplicates. 4xx other
   * than 429 means these frames will never be accepted, so they are dropped
   * rather than retried forever and blocking the queue behind them. */
  return (code >= 200 && code < 300) || (code >= 400 && code < 500 && code != 429
                                         && code != 408);
}

static void flushCache() {
  while (cacheCount > 0) {
    uint8_t n = cacheCount < BATCH_MAX ? cacheCount : BATCH_MAX;
    if (!postBatch(n)) return;             /* link still down: keep everything */
    cacheCount -= n;
    esp_task_wdt_reset();
  }
}

/* ------------------------------------------------------------------ sensors */

static bool readSps30(Sample &s) {
  float mc1, mc25, mc4, mc10, nc05, nc1, nc25, nc4, nc10, size;
  if (sps30.readMeasurementValuesFloat(mc1, mc25, mc4, mc10, nc05, nc1, nc25,
                                       nc4, nc10, size) != 0) return false;
  if (!sps_plausible(mc1, mc25, mc4, mc10)) return false;
  s.pm1 = mc1; s.pm25 = mc25; s.pm4 = mc4; s.pm10 = mc10;
  return true;
}

/* The PMS5003 streams a frame about once a second; scan for the header, then
 * take 32 bytes. The counts it reports are cumulative and go out unaltered. */
static bool readPms(Sample &s) {
  uint32_t deadline = millis() + 3000;
  while (pmsSerial.available()) pmsSerial.read();       /* drop stale bytes */
  uint8_t f[32];
  while (millis() < deadline) {
    if (pmsSerial.available() && pmsSerial.read() == 0x42) {
      f[0] = 0x42;
      uint32_t t = millis() + 200;
      while (pmsSerial.available() < 31 && millis() < t) delay(2);
      if (pmsSerial.available() < 31) continue;
      for (int i = 1; i < 32; i++) f[i] = pmsSerial.read();
      Pms p;
      if (!parse_pms5003(f, &p)) continue;
      s.gt[0] = p.gt03; s.gt[1] = p.gt05; s.gt[2] = p.gt10;
      s.gt[3] = p.gt25; s.gt[4] = p.gt50; s.gt[5] = p.gt100;
      return true;
    }
    delay(2);
  }
  return false;
}

static bool readBme(Sample &s) {
  if (!bmeReady) bmeReady = bme.begin(BME_ADDR);
  if (!bmeReady) return false;
  float t = bme.readTemperature(), h = bme.readHumidity();
  float p = bme.readPressure() / 100.0f;
  if (!isfinite(t) || !isfinite(h) || !isfinite(p) || h > 100.5f) return false;
  s.temp_c = t; s.rh = h; s.pressure_hpa = p;
  return true;
}

static bool readWind(Sample &s) {
  uint8_t req[8], resp[9];
  modbus_read_request(WIND_ADDR, 0x0000, 2, req);
  while (rsSerial.available()) rsSerial.read();
  digitalWrite(PIN_RS_DE, HIGH);
  rsSerial.write(req, 8);
  rsSerial.flush();
  digitalWrite(PIN_RS_DE, LOW);
  size_t got = 0;
  uint32_t deadline = millis() + 300;
  while (got < 9 && millis() < deadline) {
    if (rsSerial.available()) resp[got++] = rsSerial.read(); else delay(1);
  }
  return got == 9 && parse_wind(resp, 9, WIND_ADDR, &s.wind_speed_ms, &s.wind_dir_deg);
}

static uint32_t batteryMv() { return analogReadMilliVolts(PIN_BATT) * 2; }

static Sample sampleOnce() {
  Sample s{};
  s.pm1 = s.pm25 = s.pm4 = s.pm10 = NAN;
  for (float &g : s.gt) g = NAN;
  s.rh = s.temp_c = s.pressure_hpa = s.wind_speed_ms = s.wind_dir_deg = NAN;

  if (readSps30(s))  s.health |= HEALTH_SPS_OK;
  if (readPms(s))    s.health |= HEALTH_PMS_OK;
  if (readBme(s))    s.health |= HEALTH_BME_OK;
  if (readWind(s))   s.health |= HEALTH_WIND_OK;
  if (digitalRead(PIN_TAMPER) == LOW) s.health |= HEALTH_TAMPER;
  s.battery_mv = batteryMv();
  if (s.battery_mv < LOW_BATTERY_MV) s.health |= HEALTH_LOW_POWER;
  s.uptime_s = millis() / 1000UL;
  return s;
}

/* -------------------------------------------------------------------- time */

/* A frame without a trustworthy clock is worse than no frame: the server
 * refuses timestamps from before 2020's clock-never-synced era anyway, but the
 * node should not even try. */
static bool isoNow(char *out, size_t cap) {
  time_t now = time(nullptr);
  if (now < 1700000000) return false;                 /* NTP has not synced */
  struct tm tm;
  gmtime_r(&now, &tm);
  strftime(out, cap, "%Y-%m-%dT%H:%M:%SZ", &tm);
  return true;
}

static void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  for (uint8_t i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++) {
    delay(500);
    esp_task_wdt_reset();
  }
  if (WiFi.status() == WL_CONNECTED) configTime(0, 0, "pool.ntp.org", "time.google.com");
}

/* ------------------------------------------------------------------- setup */

void setup() {
  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_TAMPER, INPUT_PULLUP);
  pinMode(PIN_RS_DE, OUTPUT);
  digitalWrite(PIN_RS_DE, LOW);
  Serial.begin(115200);
  Wire.begin(21, 20);

  esp_task_wdt_init(WDT_SECONDS, true);     /* a hung sensor must reboot the node */
  esp_task_wdt_add(nullptr);

  spsSerial.begin(115200, SERIAL_8N1, PIN_SPS_RX, PIN_SPS_TX);
  sps30.begin(spsSerial);
  sps30.stopMeasurement();
  sps30.startMeasurement(SPS30_OUTPUT_FORMAT_FLOAT);
  pmsSerial.begin(9600, SERIAL_8N1, PIN_PMS_RX, PIN_PMS_TX);
  rsSerial.begin(9600, SERIAL_8N1, PIN_RS_RX, PIN_RS_TX);

  connectWifi();
  uint32_t until = millis() + SPS_WARMUP_MS;
  while (millis() < until) { delay(250); esp_task_wdt_reset(); }
  Serial.println(F("SETU node up"));
}

/* -------------------------------------------------------------------- loop */

static uint32_t lastSample = 0;

void loop() {
  esp_task_wdt_reset();
  uint32_t now = millis();
  if (lastSample != 0 && now - lastSample < SAMPLE_PERIOD_MS) { delay(200); return; }
  lastSample = now;
  digitalWrite(PIN_LED, HIGH);

  if (WiFi.status() != WL_CONNECTED) connectWifi();
  Sample s = sampleOnce();
  char ts[24], frame[FRAME_CAP];
  if (isoNow(ts, sizeof ts) &&
      render_frame(frame, sizeof frame, NODE_ID, ++seq, ts, s) > 0) {
    cachePush(frame);
  } else {
    Serial.println(F("no synced clock or frame too large; frame dropped"));
  }
  flushCache();
  digitalWrite(PIN_LED, LOW);
}
