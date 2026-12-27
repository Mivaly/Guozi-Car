#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""car_hw_check.py 的单元测试：验证正常流程、故障检测与异常安全。"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import car_hw_check as h


SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "car_hw_check.py")
CFG = h.load_config(None)


class SelfTestBase(unittest.TestCase):
    def run_checks(self, faults=None, enable_motors=False, skip=()):
        cfg = h.load_config(None)
        backend = h.MockBackend(cfg, faults)
        results = h.run_all_checks(backend, cfg, enable_motors, skip)
        by_name = {r.name: r for r in results}
        return results, by_name, backend


class TestNormalFlow(SelfTestBase):
    def test_all_pass_with_motors(self):
        results, by_name, backend = self.run_checks(enable_motors=True)
        self.assertEqual(h.summarize(results)["FAIL"], 0, results)
        self.assertEqual(h.summarize(results)["ERROR"], 0, results)
        self.assertEqual(by_name["电机与驱动"].status, "PASS")
        self.assertEqual(by_name["急停开关"].status, "PASS")
        self.assertEqual(by_name["IMU 姿态传感器"].status, "PASS")
        self.assertGreaterEqual(backend.stop_calls, 1)

    def test_motors_skipped_by_default(self):
        results, by_name, backend = self.run_checks(enable_motors=False)
        self.assertEqual(by_name["电机与驱动"].status, "SKIP")
        self.assertEqual([c for c in backend.motor_commands if c[0] != "ALL"], [])
        self.assertEqual(backend.stop_calls, 1)

    def test_skip_option(self):
        results, by_name, _ = self.run_checks(skip=("CAN 总线",))
        self.assertEqual(by_name["CAN 总线"].status, "SKIP")
        self.assertIn("用户指定跳过", by_name["CAN 总线"].message)

    def test_summary_counts_match_results(self):
        results, _, _ = self.run_checks()
        counts = h.summarize(results)
        self.assertEqual(sum(counts.values()), len(results))


class TestFaultDetection(SelfTestBase):
    def test_battery_low_and_overvoltage(self):
        _, by_name, _ = self.run_checks({"battery": "8.2"})
        self.assertEqual(by_name["电池电压"].status, "FAIL")
        _, by_name, _ = self.run_checks({"battery": "16.0"})
        self.assertEqual(by_name["电池电压"].status, "FAIL")

    def test_battery_warn(self):
        _, by_name, _ = self.run_checks({"battery": "10.2"})
        self.assertEqual(by_name["电池电压"].status, "WARN")

    def test_rail_out_of_range(self):
        _, by_name, _ = self.run_checks({"rail_v5": "5.8"})
        self.assertEqual(by_name["稳压电源轨"].status, "FAIL")

    def test_i2c_missing_required(self):
        _, by_name, _ = self.run_checks({"i2c_missing": "0x68"})
        self.assertEqual(by_name["I2C 总线"].status, "FAIL")
        self.assertEqual(by_name["IMU 姿态传感器"].status, "FAIL")

    def test_i2c_missing_optional_is_warn(self):
        _, by_name, _ = self.run_checks({"i2c_missing": "0x3C"})
        self.assertEqual(by_name["I2C 总线"].status, "WARN")

    def test_imu_who_am_i_mismatch(self):
        _, by_name, _ = self.run_checks({"imu_who_am_i": "0x69"})
        self.assertEqual(by_name["IMU 姿态传感器"].status, "FAIL")

    def test_imu_accel_abnormal(self):
        _, by_name, _ = self.run_checks({"imu_accel": "0,0,0"})
        self.assertEqual(by_name["IMU 姿态传感器"].status, "FAIL")

    def test_uart_timeout_and_bad_reply(self):
        _, by_name, _ = self.run_checks({"uart": "timeout"})
        self.assertEqual(by_name["串口通信"].status, "FAIL")
        _, by_name, _ = self.run_checks({"uart": "bad_reply"})
        self.assertEqual(by_name["串口通信"].status, "FAIL")

    def test_can_timeout(self):
        _, by_name, _ = self.run_checks({"can": "timeout"})
        self.assertEqual(by_name["CAN 总线"].status, "FAIL")

    def test_ultrasonic_no_echo(self):
        _, by_name, _ = self.run_checks({"ultrasonic": "no_echo"})
        self.assertEqual(by_name["超声波测距"].status, "FAIL")

    def test_line_sensor_fault(self):
        _, by_name, _ = self.run_checks({"adc_3": "3.35"})
        self.assertEqual(by_name["循迹传感器"].status, "FAIL")

    def test_estop_blocks_motors(self):
        _, by_name, backend = self.run_checks({"estop": "pressed"}, enable_motors=True)
        self.assertEqual(by_name["急停开关"].status, "FAIL")
        self.assertEqual(by_name["电机与驱动"].status, "SKIP")
        self.assertEqual([c for c in backend.motor_commands if c[0] != "ALL"], [])

    def test_motor_stall_open_encoder_dead(self):
        for fault, keyword in (("stall", "过大"), ("open", "过低"), ("encoder_dead", "编码器")):
            with self.subTest(fault=fault):
                _, by_name, _ = self.run_checks({f"motor_left": fault}, enable_motors=True)
                self.assertEqual(by_name["电机与驱动"].status, "FAIL")
                self.assertIn(keyword, by_name["电机与驱动"].message)

    def test_steering_fault(self):
        _, by_name, _ = self.run_checks({"adc_9": "3.3"})
        self.assertEqual(by_name["转向舵机"].status, "FAIL")


class TestSafetyAndErrorHandling(SelfTestBase):
    def test_unexpected_exception_is_reported_not_crashed(self):
        cfg = h.load_config(None)
        backend = h.MockBackend(cfg)
        original = backend.read_adc

        def broken_read(channel):
            if channel == 0:
                raise RuntimeError("模拟底层驱动崩溃")
            return original(channel)

        backend.read_adc = broken_read
        results = h.run_all_checks(backend, cfg, enable_motors=True)
        by_name = {r.name: r for r in results}
        self.assertEqual(by_name["电池电压"].status, "ERROR")
        self.assertIn("RuntimeError", by_name["电池电压"].message)
        # 其他检查仍应继续执行
        self.assertEqual(by_name["超声波测距"].status, "PASS")
        self.assertEqual(backend.stop_calls, 1)

    def test_stop_failure_is_reported(self):
        cfg = h.load_config(None)
        backend = h.MockBackend(cfg)

        def broken_stop():
            raise h.HardwareError("PWM 无法关闭")

        backend.stop_all_motors = broken_stop
        results = h.run_all_checks(backend, cfg)
        self.assertEqual(results[-1].name, "电机关断(安全)")
        self.assertEqual(results[-1].status, "ERROR")

    def test_invalid_fault_key_raises(self):
        cfg = h.load_config(None)
        with self.assertRaises(ValueError):
            h.MockBackend(cfg, {"nonexistent": "1"})
        with self.assertRaises(ValueError):
            h.parse_faults(["no_equals_sign"])

    def test_partial_config_merge(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fp:
            json.dump({"board": "ADS-Car-Rev2", "battery": {"min_v": 10.0}}, fp)
            path = fp.name
        try:
            cfg = h.load_config(path)
            self.assertEqual(cfg["board"], "ADS-Car-Rev2")
            self.assertEqual(cfg["battery"]["min_v"], 10.0)
            self.assertIn("adc_scale", cfg["battery"])  # 未覆盖的字段保留
        finally:
            os.unlink(path)

    def test_bad_config_file(self):
        with self.assertRaises(ValueError):
            h.load_config("C:/__nonexistent__/no_such_config.json")

    def test_linux_backend_degrades_gracefully(self):
        cfg = h.load_config(None)
        backend = h.LinuxBackend(cfg)
        results = h.run_all_checks(backend, cfg, enable_motors=True)
        self.assertEqual(h.summarize(results)["ERROR"], 0, results)
        self.assertEqual(h.summarize(results)["FAIL"], 0, results)


class TestCLI(unittest.TestCase):
    def call(self, *args):
        return subprocess.run([sys.executable, SCRIPT, *args],
                              capture_output=True, text=True, encoding="utf-8")

    def test_mock_exit_zero(self):
        p = self.call("--mock")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("全部通过", p.stdout)

    def test_fault_exit_one(self):
        p = self.call("--mock", "--inject-fault", "battery=8.2")
        self.assertEqual(p.returncode, 1)
        self.assertIn("电池电压", p.stdout)

    def test_inject_requires_mock(self):
        p = self.call("--inject-fault", "battery=8.2")
        self.assertEqual(p.returncode, 2)
        self.assertIn("配置错误", p.stderr)

    def test_json_report(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fp:
            path = fp.name
        try:
            p = self.call("--mock", "--json-out", path)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            with open(path, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            self.assertEqual(data["backend"], "mock")
            self.assertEqual(data["summary"]["FAIL"], 0)
            self.assertGreater(len(data["results"]), 10)
        finally:
            os.unlink(path)

    def test_dump_config_and_list(self):
        p = self.call("--dump-config")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(json.loads(p.stdout), h.DEFAULT_CONFIG)
        p2 = self.call("--list")
        self.assertEqual(p2.returncode, 0)
        self.assertIn("电机与驱动", p2.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
