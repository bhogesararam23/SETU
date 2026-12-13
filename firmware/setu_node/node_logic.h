/*
 * SETU node - the parts of the firmware that are pure logic.
 *
 * Nothing here includes Arduino.h. That is deliberate: the frame the server
 * will accept, the Modbus CRC, the PMS5003 parser and the humidity correction
 * are the places a silent bug costs the most, and they are the places that can
 * be compiled and tested on a laptop. firmware/test/test_node_logic.cpp does
 * exactly that, and tests/test_firmware_logic.py feeds what it renders into the
 * server's own validator, so the wire contract is checked from both ends.
 */
#ifndef SETU_NODE_LOGIC_H
#define SETU_NODE_LOGIC_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

namespace setu {

/* Hygroscopic growth exponent. Must equal HYGROSCOPIC_B in
 * src/setu/field/cycle.py and twin.TwinConfig.hygroscopic_b. */
static const float HYGROSCOPIC_B = 0.20f;

enum : uint8_t {
  HEALTH_SPS_OK = 1 << 0, HEALTH_PMS_OK = 1 << 1, HEALTH_BME_OK = 1 << 2,
  HEALTH_WIND_OK = 1 << 3, HEALTH_TAMPER = 1 << 4, HEALTH_LOW_POWER = 1 << 5,
};

/* ---------------------------------------------------------------- humidity */

inline float hygroscopic_growth(float rh_percent) {
  float rh = rh_percent < 0.0f ? 0.0f : (rh_percent > 99.5f ? 99.5f : rh_percent);
  return powf(1.0f - rh / 100.0f, -HYGROSCOPIC_B);
}

/* ------------------------------------------------------------------ Modbus */

inline uint16_t modbus_crc16(const uint8_t *data, size_t len) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < len; i++) {
    crc ^= data[i];
    for (int b = 0; b < 8; b++)
      crc = (crc & 1) ? (uint16_t)((crc >> 1) ^ 0xA001) : (uint16_t)(crc >> 1);
  }
  return crc;
}

/* Read `count` holding registers starting at `reg` from device `addr`.
 * Writes 8 bytes to `out`; returns 8. The CRC goes out low byte first. */
inline size_t modbus_read_request(uint8_t addr, uint16_t reg, uint16_t count,
                                  uint8_t out[8]) {
  out[0] = addr; out[1] = 0x03;
  out[2] = reg >> 8; out[3] = reg & 0xFF;
  out[4] = count >> 8; out[5] = count & 0xFF;
  uint16_t crc = modbus_crc16(out, 6);
  out[6] = crc & 0xFF; out[7] = crc >> 8;
  return 8;
}

/* Parse a two-register answer: speed then direction, both tenths. Rejects a
 * wrong address, a function error, a wrong length, a bad CRC and a direction
 * outside 0-360, because a plausible wrong wind is worse than none. */
inline bool parse_wind(const uint8_t *buf, size_t len, uint8_t addr,
                       float *speed_ms, float *dir_deg) {
  if (len != 9 || buf[0] != addr || buf[1] != 0x03 || buf[2] != 4) return false;
  uint16_t want = modbus_crc16(buf, 7);
  if (buf[7] != (want & 0xFF) || buf[8] != (want >> 8)) return false;
  float s = ((buf[3] << 8) | buf[4]) / 10.0f;
  float d = ((buf[5] << 8) | buf[6]) / 10.0f;
  if (d < 0.0f || d > 360.0f || s > 80.0f) return false;
  *speed_ms = s;
  *dir_deg = d >= 360.0f ? 0.0f : d;
  return true;
}

/* ----------------------------------------------------------------- PMS5003 */

struct Pms {
  uint16_t pm1, pm25, pm10;          /* ug/m3, atmospheric environment      */
  uint16_t gt03, gt05, gt10, gt25, gt50, gt100; /* cumulative, per 0.1 L    */
};

/* 32-byte frame: 0x42 0x4D, length 28, 13 big-endian words, checksum of the
 * first 30 bytes. Returns false on any structural error. */
inline bool parse_pms5003(const uint8_t f[32], Pms *out) {
  if (f[0] != 0x42 || f[1] != 0x4D || f[2] != 0 || f[3] != 28) return false;
  uint16_t sum = 0;
  for (int i = 0; i < 30; i++) sum += f[i];
  if (sum != (uint16_t)((f[30] << 8) | f[31])) return false;
  auto w = [&](int i) { return (uint16_t)((f[i] << 8) | f[i + 1]); };
  out->pm1 = w(10); out->pm25 = w(12); out->pm10 = w(14);
  out->gt03 = w(16); out->gt05 = w(18); out->gt10 = w(20);
  out->gt25 = w(22); out->gt50 = w(24); out->gt100 = w(26);
  return true;
}

/* ------------------------------------------------------------------- frame */

struct Sample {
  float pm1, pm25, pm4, pm10;            /* NaN = not measured               */
  float gt[6];                           /* 0.3 0.5 1.0 2.5 5.0 10.0         */
  float rh, temp_c, pressure_hpa, wind_speed_ms, wind_dir_deg;
  uint8_t health;
  uint32_t battery_mv, uptime_s;
};

inline int put_num(char *dst, size_t cap, float v) {
  if (!isfinite(v)) return snprintf(dst, cap, "null");
  return snprintf(dst, cap, "%.2f", (double)v);
}

/* Render a `setu.node.v1` frame. Returns the byte count, or -1 if `cap` is too
 * small. `ts` is an ISO-8601 UTC string from NTP. Not-measured values are JSON
 * null: the server treats null as "no reading" and 0 as "a reading of zero",
 * and a dead optical bench must never be allowed to look like clean air. */
inline int render_frame(char *out, size_t cap, const char *node, uint32_t seq,
                        const char *ts, const Sample &s) {
  char v[6][16], g[6][16], m[5][16];
  put_num(v[0], 16, s.pm1);  put_num(v[1], 16, s.pm25);
  put_num(v[2], 16, s.pm4);  put_num(v[3], 16, s.pm10);
  for (int i = 0; i < 6; i++) put_num(g[i], 16, s.gt[i]);
  put_num(m[0], 16, s.rh); put_num(m[1], 16, s.temp_c);
  put_num(m[2], 16, s.pressure_hpa); put_num(m[3], 16, s.wind_speed_ms);
  put_num(m[4], 16, s.wind_dir_deg);
  int n = snprintf(
      out, cap,
      "{\"schema\":\"setu.node.v1\",\"node\":\"%s\",\"seq\":%lu,\"ts\":\"%s\","
      "\"uptime_s\":%lu,\"battery_mv\":%lu,\"health\":%u,"
      "\"raw\":{\"pm1\":%s,\"pm25\":%s,\"pm4\":%s,\"pm10\":%s},"
      "\"counts\":{\"gt0.3\":%s,\"gt0.5\":%s,\"gt1.0\":%s,\"gt2.5\":%s,"
      "\"gt5.0\":%s,\"gt10.0\":%s},"
      "\"met\":{\"rh\":%s,\"temp_c\":%s,\"pressure_hpa\":%s,"
      "\"wind_speed_ms\":%s,\"wind_dir_deg\":%s}}",
      node, (unsigned long)seq, ts, (unsigned long)s.uptime_s,
      (unsigned long)s.battery_mv, (unsigned)s.health,
      v[0], v[1], v[2], v[3], g[0], g[1], g[2], g[3], g[4], g[5],
      m[0], m[1], m[2], m[3], m[4]);
  return (n < 0 || (size_t)n >= cap) ? -1 : n;
}

/* The SPS30 reports exact zeros on all four channels when the optical bench
 * is dead or the inlet is blocked. That is a health failure, not clean air. */
inline bool sps_plausible(float p1, float p25, float p4, float p10) {
  if (!isfinite(p1) || !isfinite(p25) || !isfinite(p4) || !isfinite(p10)) return false;
  return !(p1 == 0.0f && p25 == 0.0f && p4 == 0.0f && p10 == 0.0f);
}

}  /* namespace setu */

#endif
