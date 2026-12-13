"""The firmware's pure logic, compiled and run on the host.

Skipped only where no C++ compiler exists. The second half is the one that
matters: it takes a frame the firmware renders and runs it through the
server's own validator, so a field renamed on one side fails here rather than
in the street.
"""

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from setu.field.schema import parse_frame

SRC = Path(__file__).resolve().parents[1] / "firmware" / "test" / "test_node_logic.cpp"
CXX = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")

pytestmark = pytest.mark.skipif(CXX is None, reason="no C++ compiler on this host")

NOW = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    out = tmp_path_factory.mktemp("fw") / "node_logic_test"
    subprocess.run([CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-o", str(out),
                    str(SRC)], check=True, capture_output=True, text=True)
    return out


def emit(binary, *args):
    out = subprocess.run([str(binary), *args], check=True, capture_output=True,
                         text=True).stdout
    return json.loads(out)


def test_the_firmware_self_tests_pass(binary):
    out = subprocess.run([str(binary)], capture_output=True, text=True)
    assert out.returncode == 0 and "all tests passed" in out.stdout


def test_a_rendered_frame_is_accepted_by_the_server_validator(binary):
    frame = parse_frame(emit(binary, "ok"), NOW)
    assert frame.node == "rajkot-03" and frame.seq == 7
    assert frame.raw["pm25"] == 14.0 and frame.counts["gt2.5"] == 12.0
    assert frame.met["wind_dir_deg"] == 250.0 and frame.flags == ()


def test_a_dead_bench_arrives_flagged_not_as_clean_air(binary):
    frame = parse_frame(emit(binary, "dead"), NOW)
    assert {"all_zero", "sps_down"} <= set(frame.flags)


def test_a_missing_wind_arrives_as_null_not_zero(binary):
    doc = emit(binary, "nowind")
    assert doc["met"]["wind_speed_ms"] is None
    frame = parse_frame(doc, NOW)
    assert frame.met["wind_speed_ms"] is None and frame.met["wind_dir_deg"] is None
