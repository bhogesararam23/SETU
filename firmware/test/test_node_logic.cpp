// Host-side tests for firmware/setu_node/node_logic.h. Build and run:
//   g++ -std=c++17 -Wall -Wextra -o /tmp/node_logic_test test_node_logic.cpp
// With an argument, prints one rendered frame instead of testing, so the
// Python suite can validate it against the server's own schema.
#include <cassert>
#include <cstdio>
#include <cstring>
#include "../setu_node/node_logic.h"

using namespace setu;

static void test_crc_known_vector() {
  // Standard Modbus example: 01 03 00 00 00 02 -> CRC C4 0B (low byte first).
  const uint8_t req[6] = {0x01, 0x03, 0x00, 0x00, 0x00, 0x02};
  assert(modbus_crc16(req, 6) == 0x0BC4);
  uint8_t out[8];
  assert(modbus_read_request(1, 0, 2, out) == 8);
  assert(out[6] == 0xC4 && out[7] == 0x0B);
}

static void make_wind(uint8_t *b, uint16_t sp, uint16_t dir) {
  b[0] = 1; b[1] = 3; b[2] = 4;
  b[3] = sp >> 8; b[4] = sp & 0xFF; b[5] = dir >> 8; b[6] = dir & 0xFF;
  uint16_t c = modbus_crc16(b, 7);
  b[7] = c & 0xFF; b[8] = c >> 8;
}

static void test_wind() {
  uint8_t b[9]; float s, d;
  make_wind(b, 27, 2503);
  assert(parse_wind(b, 9, 1, &s, &d) && fabsf(s - 2.7f) < 1e-4 && fabsf(d - 250.3f) < 1e-3);
  b[4] ^= 0x01;                                  // corrupt a byte: CRC must fail
  assert(!parse_wind(b, 9, 1, &s, &d));
  make_wind(b, 27, 2503);
  assert(!parse_wind(b, 9, 2, &s, &d));          // wrong device
  assert(!parse_wind(b, 8, 1, &s, &d));          // short
  make_wind(b, 27, 4000);                        // 400 degrees is not a direction
  assert(!parse_wind(b, 9, 1, &s, &d));
  make_wind(b, 12, 3600);                        // 360.0 wraps to 0
  assert(parse_wind(b, 9, 1, &s, &d) && d == 0.0f);
}

static void test_pms() {
  uint8_t f[32] = {0x42, 0x4D, 0, 28};
  auto put = [&](int i, uint16_t v) { f[i] = v >> 8; f[i + 1] = v & 0xFF; };
  put(10, 8); put(12, 14); put(14, 31);
  put(16, 900); put(18, 300); put(20, 90); put(22, 12); put(24, 3); put(26, 1);
  uint16_t sum = 0;
  for (int i = 0; i < 30; i++) sum += f[i];
  put(30, sum);
  Pms p;
  assert(parse_pms5003(f, &p));
  assert(p.pm25 == 14 && p.pm10 == 31 && p.gt03 == 900 && p.gt100 == 1);
  f[12] ^= 0xFF;                                 // bad checksum
  assert(!parse_pms5003(f, &p));
  f[0] = 0;                                      // bad header
  assert(!parse_pms5003(f, &p));
}

static void test_growth() {
  assert(fabsf(hygroscopic_growth(0.0f) - 1.0f) < 1e-6);
  // (1 - 0.8)^-0.2 = 1.3797
  assert(fabsf(hygroscopic_growth(80.0f) - 1.3797f) < 1e-3);
  // clamped: saturation must not divide by zero
  assert(isfinite(hygroscopic_growth(100.0f)) && isfinite(hygroscopic_growth(140.0f)));
  assert(hygroscopic_growth(-5.0f) == 1.0f);
}

static void test_sps_plausibility() {
  assert(sps_plausible(8, 14, 20, 31));
  assert(!sps_plausible(0, 0, 0, 0));
  assert(!sps_plausible(NAN, 14, 20, 31));
}

static Sample sample() {
  Sample s{};
  s.pm1 = 8; s.pm25 = 14; s.pm4 = 20; s.pm10 = 31;
  float g[6] = {900, 300, 90, 12, 3, 1};
  for (int i = 0; i < 6; i++) s.gt[i] = g[i];
  s.rh = 61; s.temp_c = 29.5f; s.pressure_hpa = 1006; s.wind_speed_ms = 2.4f;
  s.wind_dir_deg = 250; s.health = 0x0F; s.battery_mv = 3900; s.uptime_s = 1234;
  return s;
}

static void test_render() {
  char buf[768];
  Sample s = sample();
  int n = render_frame(buf, sizeof buf, "rajkot-03", 41, "2026-10-10T11:58:00Z", s);
  assert(n > 0 && strstr(buf, "\"schema\":\"setu.node.v1\""));
  assert(strstr(buf, "\"gt2.5\":12.00") && strstr(buf, "\"health\":15"));
  // a missing wind must be null, never 0
  s.wind_speed_ms = NAN; s.wind_dir_deg = NAN; s.health &= ~HEALTH_WIND_OK;
  n = render_frame(buf, sizeof buf, "rajkot-03", 42, "2026-10-10T12:03:00Z", s);
  assert(strstr(buf, "\"wind_speed_ms\":null") && strstr(buf, "\"wind_dir_deg\":null"));
  char tiny[32];
  assert(render_frame(tiny, sizeof tiny, "n", 1, "t", s) == -1);   // no overrun
}

int main(int argc, char **argv) {
  if (argc > 1) {                                 // emit mode, for the Python test
    char buf[768];
    Sample s = sample();
    if (strcmp(argv[1], "dead") == 0) {
      s.pm1 = s.pm25 = s.pm4 = s.pm10 = 0; s.health &= ~HEALTH_SPS_OK;
    }
    if (strcmp(argv[1], "nowind") == 0) {
      s.wind_speed_ms = NAN; s.wind_dir_deg = NAN;
    }
    if (render_frame(buf, sizeof buf, "rajkot-03", 7, argc > 2 ? argv[2] : "2026-10-10T11:58:00Z", s) < 0) return 1;
    puts(buf);
    return 0;
  }
  test_crc_known_vector(); test_wind(); test_pms(); test_growth();
  test_sps_plausibility(); test_render();
  puts("node_logic: all tests passed");
  return 0;
}
