#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ADS 智能小车硬件自检程序。

分层检查：电源与电池 -> 主控状态 -> I2C 总线/IMU -> 串口/CAN 通信 ->
超声波与循迹传感器 -> 急停 -> 电机与驱动 -> 舵机 -> 存储。

设计要点：
1. 硬件抽象层（HardwareBackend）隔离真实硬件与模拟硬件，便于在无车环境下验证程序；
2. 电机检查默认跳过，必须显式传入 --enable-motors 才允许上电驱动；
3. 急停未释放时禁止一切电机动作；任何检查结束后都在 finally 中强制停电机；
4. 单个检查的异常不会中断整轮自检，未预期异常记为 ERROR 而不是崩溃；
5. 输出可读表格与 JSON 报告，退出码 0=通过、1=存在故障、2=参数/配置错误。

用法：
    python car_hw_check.py --mock                       # 无硬件模拟演示
    python car_hw_check.py --mock --inject-fault battery=8.2 --inject-fault motor_left=stall
    python car_hw_check.py --dump-config > car_config.json
    python car_hw_check.py --config car_config.json --enable-motors --json-out report.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


class Status(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    WARN = "WARN"
    SKIP = "SKIP"
    ERROR = "ERROR"


class HardwareError(Exception):
    """硬件通信异常或测量值异常。"""


class NotAvailable(HardwareError):
    """当前平台缺少该硬件接口或驱动（降级为 SKIP，不应误判为硬件损坏）。"""


@dataclass
class Result:
    name: str
    category: str
    status: str
    message: str
    value: Any = None
    expected: Any = None
    hint: str = ""
    duration_ms: float = 0.0


# ---------------------------------------------------------------------------
# 默认配置：按实际小车引脚与阈值修改，或用 --dump-config 生成后编辑
# ---------------------------------------------------------------------------
DEFAULT_CONFIG: Dict[str, Any] = {
    "board": "ADS-Car-Rev1",
    "battery": {
        "adc_channel": 0,
        "adc_scale": 3.0,       # 分压比：实际电压 = ADC 电压 * adc_scale
        "min_v": 9.6,
        "low_warn_v": 10.6,
        "max_v": 14.8,
    },
    "rails": {
        "v5": {"adc_channel": 1, "min_v": 4.75, "max_v": 5.25},
        "v33": {"adc_channel": 2, "min_v": 3.13, "max_v": 3.47},
    },
    "i2c": {
        "bus": 1,
        "required": {"imu": "0x68"},
        "optional": {"oled": "0x3C", "pwm_driver": "0x40"},
    },
    "imu": {
        "who_am_i_reg": 0x75,
        "who_am_i": 0x68,
        "accel_reg": 0x3B,
        "accel_scale_g": 16384.0,   # ±2g 量程下的 LSB/g
        "temp_reg": 0x41,
        "accel_g_min": 0.70,
        "accel_g_max": 1.30,
        "temp_min_c": -10.0,
        "temp_max_c": 85.0,
    },
    "uart": {
        "port": "/dev/ttyS0",
        "baud": 115200,
        "probe": "PING\\n",
        "expect": "PONG",
        "timeout_s": 0.5,
    },
    "can": {
        "enabled": True,
        "channel": "can0",
        "tx_id": 0x120,
        "rx_id": 0x121,
        "payload": "A5",
        "timeout_s": 0.3,
    },
    "ultrasonic": {
        "trig_pin": 23,
        "echo_pin": 24,
        "min_cm": 2.0,
        "max_cm": 400.0,
        "samples": 3,
        "timeout_s": 0.1,
    },
    "line_sensors": {
        "channels": [
            {"name": "L2", "adc_channel": 3, "min_v": 0.05, "max_v": 3.25},
            {"name": "L1", "adc_channel": 6, "min_v": 0.05, "max_v": 3.25},
            {"name": "R1", "adc_channel": 7, "min_v": 0.05, "max_v": 3.25},
            {"name": "R2", "adc_channel": 8, "min_v": 0.05, "max_v": 3.25},
        ]
    },
    "estop": {"pin": 25, "active_low": True},
    "motors": {
        "left": {
            "pwm_pin": 12,
            "dir_pin": 14,
            "encoder_id": "left",
            "current_adc": 4,
            "current_scale": 0.10,     # A/V
            "min_current_a": 0.05,
            "max_current_a": 2.50,
            "min_encoder_delta": 3,
            "duty": 0.35,
            "run_s": 0.4,
        },
        "right": {
            "pwm_pin": 13,
            "dir_pin": 15,
            "encoder_id": "right",
            "current_adc": 5,
            "current_scale": 0.10,
            "min_current_a": 0.05,
            "max_current_a": 2.50,
            "min_encoder_delta": 3,
            "duty": 0.35,
            "run_s": 0.4,
        },
    },
    "steering": {
        "enabled": True,
        "pwm_pin": 18,
        "feedback_adc": 9,
        "min_v": 0.35,
        "max_v": 2.90,
        "center_duty": 0.075,
    },
    "system": {
        "cpu_temp_max_c": 85.0,
        "disk_min_mb": 200.0,
    },
}


# ---------------------------------------------------------------------------
# 硬件抽象层
# ---------------------------------------------------------------------------
class HardwareBackend:
    """所有硬件读写接口；真实硬件与模拟器都实现该接口。"""

    name = "base"

    def read_adc(self, channel: int) -> float:
        raise NotAvailable("未实现 read_adc")

    def gpio_read(self, pin: int) -> int:
        raise NotAvailable("未实现 gpio_read")

    def gpio_write(self, pin: int, value: int) -> None:
        raise NotAvailable("未实现 gpio_write")

    def i2c_probe(self, addr: int) -> bool:
        raise NotAvailable("未实现 i2c_probe")

    def i2c_read_byte(self, addr: int, reg: int) -> int:
        raise NotAvailable("未实现 i2c_read_byte")

    def i2c_read_words(self, addr: int, reg: int, count: int) -> List[int]:
        raise NotAvailable("未实现 i2c_read_words")

    def uart_transfer(self, port: str, baud: int, payload: bytes, timeout_s: float) -> bytes:
        raise NotAvailable("未实现 uart_transfer")

    def can_transfer(self, channel: str, tx_id: int, rx_id: int, payload: bytes, timeout_s: float) -> bytes:
        raise NotAvailable("未实现 can_transfer")

    def set_motor(self, side: str, duty: float, direction: int) -> None:
        raise NotAvailable("未实现 set_motor")

    def stop_all_motors(self) -> None:
        raise NotAvailable("未实现 stop_all_motors")

    def read_encoder(self, side: str) -> int:
        raise NotAvailable("未实现 read_encoder")

    def read_motor_current(self, side: str, cfg: Dict[str, Any]) -> float:
        return self.read_adc(int(cfg["current_adc"])) * float(cfg["current_scale"])

    def set_servo(self, duty: float) -> None:
        raise NotAvailable("未实现 set_servo")

    def ultrasonic_measure(self, trig_pin: int, echo_pin: int, timeout_s: float) -> Optional[float]:
        raise NotAvailable("未实现 ultrasonic_measure")

    def cpu_temp_c(self) -> Optional[float]:
        return None

    def disk_free_mb(self) -> Optional[float]:
        try:
            st = os.statvfs(".")
            return st.f_bavail * st.f_frsize / (1024.0 * 1024.0)
        except (OSError, AttributeError):
            return None

    def uptime_s(self) -> Optional[float]:
        try:
            with open("/proc/uptime", "r", encoding="ascii") as fp:
                return float(fp.read().split()[0])
        except (OSError, ValueError, IndexError):
            return None


class MockBackend(HardwareBackend):
    """模拟硬件：用于验证自检逻辑本身，并支持故障注入。"""

    name = "mock"
    ADC_VREF = 3.3

    def __init__(self, cfg: Dict[str, Any], faults: Optional[Dict[str, str]] = None):
        self.cfg = cfg
        self.faults: Dict[str, str] = dict(faults or {})
        self.motor_commands: List[Tuple[str, float, int]] = []
        self.stop_calls = 0
        self.servo_commands: List[float] = []
        self.encoder: Dict[str, int] = {"left": 1000, "right": 1000}
        self.motor_running: Dict[str, bool] = {"left": False, "right": False}

        # 默认正常值
        self.adc_values: Dict[int, float] = {
            0: 12.4 / 3.0,  # 电池经 3:1 分压
            1: 5.02,
            2: 3.30,
            3: 1.20,
            6: 1.15,
            7: 1.18,
            8: 1.22,
            4: 4.5,         # 左电机电流 0.45A
            5: 4.7,         # 右电机电流 0.47A
            9: 1.60,        # 舵机中位反馈
        }
        # 注入的 ADC 故障恒定生效，不被执行器动作覆盖
        self.fault_adc: Dict[int, float] = {}
        self.i2c_addrs = {
            str(v).lower() for v in list(cfg["i2c"]["required"].values())
            + list(cfg["i2c"]["optional"].values())
        }
        self.who_am_i = int(cfg["imu"]["who_am_i"])
        self.accel_g = (0.02, -0.01, 0.99)
        self.imu_temp_c = 32.0
        self.uart_reply = cfg["uart"]["expect"].encode("ascii")
        self.can_payload: Optional[bytes] = bytes.fromhex(cfg["can"]["payload"])
        self.ultrasonic_cm: Optional[float] = 35.0
        self.estop_pressed = False
        self.motor_faults: Dict[str, str] = {}
        self._apply_faults()

    def _apply_faults(self) -> None:
        for key, raw in self.faults.items():
            try:
                if key == "battery":
                    self.adc_values[int(self.cfg["battery"]["adc_channel"])] = float(raw) / float(
                        self.cfg["battery"]["adc_scale"]
                    )
                elif key == "rail_v5":
                    self.adc_values[int(self.cfg["rails"]["v5"]["adc_channel"])] = float(raw)
                elif key == "rail_v33":
                    self.adc_values[int(self.cfg["rails"]["v33"]["adc_channel"])] = float(raw)
                elif key.startswith("adc_"):
                    ch = int(key.split("_", 1)[1])
                    self.adc_values[ch] = float(raw)
                    self.fault_adc[ch] = float(raw)
                elif key == "i2c_missing":
                    for addr in raw.split(","):
                        self.i2c_addrs.discard(addr.strip().lower())
                elif key == "imu_who_am_i":
                    self.who_am_i = int(raw, 0) if isinstance(raw, str) else int(raw)
                elif key == "imu_accel":
                    self.accel_g = tuple(float(x) for x in raw.split(","))
                    if len(self.accel_g) != 3:
                        raise ValueError("需要 ax,ay,az 三个分量")
                elif key == "imu_temp":
                    self.imu_temp_c = float(raw)
                elif key == "uart":
                    if raw == "timeout":
                        self.uart_reply = b""
                    elif raw == "bad_reply":
                        self.uart_reply = b"GARBAGE"
                    else:
                        self.uart_reply = raw.encode("ascii")
                elif key == "can":
                    if raw in ("timeout", "no_ack"):
                        self.can_payload = None
                    else:
                        self.can_payload = bytes.fromhex(raw)
                elif key == "ultrasonic":
                    self.ultrasonic_cm = None if raw == "no_echo" else float(raw)
                elif key == "estop":
                    self.estop_pressed = raw in ("pressed", "1", "true")
                elif key in ("motor_left", "motor_right"):
                    self.motor_faults[key.split("_", 1)[1]] = raw
                elif key == "cpu_temp":
                    self._mock_cpu_temp = float(raw)
                elif key == "disk_free_mb":
                    self._mock_disk_free_mb = float(raw)
                else:
                    raise KeyError(f"未知的故障注入项: {key}")
            except (ValueError, KeyError, IndexError) as exc:
                raise ValueError(f"故障注入参数无效 {key}={raw}: {exc}") from exc

    # 模拟模式下用属性避免污染真实 sysfs 读取
    _mock_cpu_temp: Optional[float] = None
    _mock_disk_free_mb: Optional[float] = None

    def read_adc(self, channel: int) -> float:
        if channel in self.fault_adc:
            return self.fault_adc[channel]
        if channel not in self.adc_values:
            raise HardwareError(f"ADC 通道 {channel} 未配置")
        return self.adc_values[channel]

    def gpio_read(self, pin: int) -> int:
        if pin == int(self.cfg["estop"]["pin"]):
            active_low = bool(self.cfg["estop"]["active_low"])
            if active_low:
                return 0 if self.estop_pressed else 1
            return 1 if self.estop_pressed else 0
        return 0

    def gpio_write(self, pin: int, value: int) -> None:
        return None

    def i2c_probe(self, addr: int) -> bool:
        return f"0x{addr:02x}" in self.i2c_addrs

    def i2c_read_byte(self, addr: int, reg: int) -> int:
        if not self.i2c_probe(addr):
            raise HardwareError(f"I2C 设备 0x{addr:02X} 无应答")
        imu_addr = int(str(self.cfg["i2c"]["required"]["imu"]), 0)
        if addr == imu_addr and reg == int(self.cfg["imu"]["who_am_i_reg"]):
            return self.who_am_i
        return 0

    def i2c_read_words(self, addr: int, reg: int, count: int) -> List[int]:
        if not self.i2c_probe(addr):
            raise HardwareError(f"I2C 设备 0x{addr:02X} 无应答")
        imu = self.cfg["imu"]
        imu_addr = int(str(self.cfg["i2c"]["required"]["imu"]), 0)
        if addr == imu_addr and reg == int(imu["accel_reg"]):
            scale = float(imu["accel_scale_g"])
            raw = [int(round(g * scale)) for g in self.accel_g]
            raw.append(int(round((self.imu_temp_c - 36.53) * 340.0)))
            return raw[:count]
        return [0] * count

    def uart_transfer(self, port: str, baud: int, payload: bytes, timeout_s: float) -> bytes:
        return self.uart_reply

    def can_transfer(self, channel: str, tx_id: int, rx_id: int, payload: bytes, timeout_s: float) -> bytes:
        if self.can_payload is None:
            raise HardwareError("CAN 帧超时，未收到应答")
        return self.can_payload

    def set_motor(self, side: str, duty: float, direction: int) -> None:
        self.motor_commands.append((side, duty, direction))
        self.motor_running[side] = duty > 0
        if duty <= 0:
            return
        fault = self.motor_faults.get(side, "ok")
        if fault == "stall":
            self.adc_values[int(self.cfg["motors"][side]["current_adc"])] = 4.0 / float(
                self.cfg["motors"][side]["current_scale"]
            )
        elif fault == "open":
            self.adc_values[int(self.cfg["motors"][side]["current_adc"])] = 0.0
        elif fault == "reverse":
            self.encoder[side] -= 8
            return
        elif fault == "encoder_dead":
            return
        if fault in ("ok", "stall"):
            self.encoder[side] += max(1, int(round(duty * 20)))

    def stop_all_motors(self) -> None:
        self.stop_calls += 1
        for side in self.cfg["motors"]:
            self.motor_running[side] = False
        self.motor_commands.append(("ALL", 0.0, 0))

    def read_encoder(self, side: str) -> int:
        return self.encoder[side]

    def set_servo(self, duty: float) -> None:
        self.servo_commands.append(duty)
        # 0.05 ~ 0.10 对应 0.4 ~ 2.9V 的简化线性模型
        self.adc_values[int(self.cfg["steering"]["feedback_adc"])] = 0.4 + (duty - 0.05) * 50.0

    def ultrasonic_measure(self, trig_pin: int, echo_pin: int, timeout_s: float) -> Optional[float]:
        return self.ultrasonic_cm

    def cpu_temp_c(self) -> Optional[float]:
        return self._mock_cpu_temp

    def disk_free_mb(self) -> Optional[float]:
        return self._mock_disk_free_mb


class LinuxBackend(HardwareBackend):
    """Linux 单板机（树莓派 / ADS 域控）真实硬件后端。

    依赖按接口延迟导入；未安装驱动库或 sysfs 节点不存在时抛 NotAvailable，
    自检器会将其记为 SKIP 并给出原因，而不是把缺驱动误报成硬件故障。
    """

    name = "linux"
    SYSFS_GPIO = "/sys/class/gpio"
    IIO_BASE = "/sys/bus/iio/devices"

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self._exported_gpios: set[int] = set()
        self._smbus: Any = None
        self._serial_mod: Any = None
        self._can_mod: Any = None
        self._pwm_paths: Dict[int, str] = {}

    def _read_text(self, path: str) -> str:
        try:
            with open(path, "r", encoding="ascii") as fp:
                return fp.read().strip()
        except OSError as exc:
            raise HardwareError(f"读取 {path} 失败: {exc}") from exc

    def _write_text(self, path: str, value: str) -> None:
        try:
            with open(path, "w", encoding="ascii") as fp:
                fp.write(value)
        except OSError as exc:
            raise HardwareError(f"写入 {path} 失败: {exc}") from exc

    def read_adc(self, channel: int) -> float:
        if not os.path.isdir(self.IIO_BASE):
            raise NotAvailable("未找到 IIO ADC 设备 (/sys/bus/iio/devices)")
        for dev in sorted(os.listdir(self.IIO_BASE)):
            raw_path = os.path.join(self.IIO_BASE, dev, f"in_voltage{channel}_raw")
            scale_path = os.path.join(self.IIO_BASE, dev, "in_voltage_scale")
            if os.path.isfile(raw_path) and os.path.isfile(scale_path):
                raw = int(self._read_text(raw_path))
                scale = float(self._read_text(scale_path))
                return raw * scale / 1000.0  # mV -> V
        raise NotAvailable(f"IIO 中未找到 ADC 通道 {channel}")

    def _ensure_gpio(self, pin: int) -> str:
        base = os.path.join(self.SYSFS_GPIO, f"gpio{pin}")
        if not os.path.isdir(base):
            export = os.path.join(self.SYSFS_GPIO, "export")
            if not os.path.isfile(export):
                raise NotAvailable("未找到 sysfs GPIO 接口 (/sys/class/gpio)")
            try:
                self._write_text(export, str(pin))
            except HardwareError as exc:
                raise NotAvailable(f"无法导出 GPIO{pin}: {exc}") from exc
        value = os.path.join(base, "value")
        if not os.path.isfile(value):
            raise NotAvailable(f"GPIO{pin} value 节点不可用")
        return value

    def gpio_read(self, pin: int) -> int:
        return int(self._read_text(self._ensure_gpio(pin)))

    def gpio_write(self, pin: int, value: int) -> None:
        path = self._ensure_gpio(pin)
        direction = os.path.join(os.path.dirname(path), "direction")
        if os.path.isfile(direction):
            self._write_text(direction, "out")
        self._write_text(path, str(1 if value else 0))

    def _get_smbus(self) -> Any:
        if self._smbus is not None:
            return self._smbus
        try:
            from smbus2 import SMBus  # type: ignore
        except ImportError as exc:
            raise NotAvailable("缺少 smbus2 库: pip install smbus2") from exc
        self._smbus = SMBus(int(self.cfg["i2c"]["bus"]))
        return self._smbus

    def i2c_probe(self, addr: int) -> bool:
        bus = self._get_smbus()
        try:
            bus.write_quick(addr)
            return True
        except OSError:
            return False

    def i2c_read_byte(self, addr: int, reg: int) -> int:
        bus = self._get_smbus()
        try:
            return int(bus.read_byte_data(addr, reg))
        except OSError as exc:
            raise HardwareError(f"I2C 读取 0x{addr:02X}@0x{reg:02X} 失败: {exc}") from exc

    def i2c_read_words(self, addr: int, reg: int, count: int) -> List[int]:
        bus = self._get_smbus()
        try:
            raw = bus.read_i2c_block_data(addr, reg, count * 2)
        except OSError as exc:
            raise HardwareError(f"I2C 块读取 0x{addr:02X} 失败: {exc}") from exc
        if len(raw) < count * 2:
            raise HardwareError("I2C 返回数据长度不足")
        return [(raw[i * 2] << 8) | raw[i * 2 + 1] for i in range(count)]

    def uart_transfer(self, port: str, baud: int, payload: bytes, timeout_s: float) -> bytes:
        if self._serial_mod is None:
            try:
                import serial  # type: ignore
            except ImportError as exc:
                raise NotAvailable("缺少 pyserial 库: pip install pyserial") from exc
            self._serial_mod = serial
        try:
            with self._serial_mod.Serial(port, baudrate=baud, timeout=timeout_s) as ser:
                ser.reset_input_buffer()
                ser.write(payload)
                return ser.read(128)
        except Exception as exc:
            raise HardwareError(f"串口 {port} 通信失败: {exc}") from exc

    def can_transfer(self, channel: str, tx_id: int, rx_id: int, payload: bytes, timeout_s: float) -> bytes:
        if self._can_mod is None:
            try:
                import can  # type: ignore
            except ImportError as exc:
                raise NotAvailable("缺少 python-can 库: pip install python-can") from exc
            self._can_mod = can
        try:
            bus = self._can_mod.interface.Bus(channel=channel, interface="socketcan")
            try:
                msg = self._can_mod.Message(arbitration_id=tx_id, data=payload, is_extended_id=False)
                bus.send(msg)
                reply = bus.recv(timeout_s)
                if reply is None:
                    raise HardwareError(f"CAN {channel} 等待 0x{rx_id:03X} 应答超时")
                return bytes(reply.data)
            finally:
                bus.shutdown()
        except HardwareError:
            raise
        except Exception as exc:
            raise HardwareError(f"CAN {channel} 通信失败: {exc}") from exc

    def _pwm_enable(self, pin: int, duty: float) -> None:
        path = self._pwm_paths.get(pin)
        if path is None:
            if not os.path.isdir("/sys/class/pwm"):
                raise NotAvailable("未找到 sysfs PWM 子系统 (/sys/class/pwm)")
            for chip in sorted(p for p in os.listdir("/sys/class/pwm") if p.startswith("pwmchip")):
                candidate = os.path.join("/sys/class/pwm", chip)
                for ch in range(8):
                    pwm_dir = os.path.join(candidate, f"pwm{ch}")
                    if os.path.isfile(os.path.join(pwm_dir, "enable")):
                        # 未配置映射时按 pin 哈希选择，正式使用请填写 cfg["pwm_map"]
                        pwm_map = self.cfg.get("pwm_map", {})
                        if pwm_map.get(str(pin)) == pwm_dir or (not pwm_map and ch == pin % 8):
                            self._pwm_paths[pin] = pwm_dir
                            path = pwm_dir
                            break
                if path:
                    break
        if path is None:
            raise NotAvailable(f"未找到 PWM{pin} 的 sysfs 映射，请在配置中添加 pwm_map")
        period = int(self._read_text(os.path.join(path, "period")))
        duty_ns = max(0, min(period, int(round(period * duty))))
        self._write_text(os.path.join(path, "duty_cycle"), str(duty_ns))
        self._write_text(os.path.join(path, "enable"), "1")

    def set_motor(self, side: str, duty: float, direction: int) -> None:
        m = self.cfg["motors"][side]
        self.gpio_write(int(m["dir_pin"]), 1 if direction >= 0 else 0)
        self._pwm_enable(int(m["pwm_pin"]), abs(duty))

    def stop_all_motors(self) -> None:
        errors = []
        for side, m in self.cfg["motors"].items():
            try:
                self._pwm_enable(int(m["pwm_pin"]), 0.0)
            except NotAvailable:
                # PWM 子系统根本不存在时本来就没有输出，无需误报停电机失败
                continue
            except HardwareError as exc:
                errors.append(f"{side}: {exc}")
        if errors:
            raise HardwareError("停电机失败 " + "; ".join(errors))

    def read_encoder(self, side: str) -> int:
        path = self.cfg["motors"][side].get("encoder_path")
        if not path or not os.path.isfile(path):
            raise NotAvailable(f"未配置 {side} 轮编码器读取节点 (encoder_path)")
        return int(self._read_text(path))

    def set_servo(self, duty: float) -> None:
        self._pwm_enable(int(self.cfg["steering"]["pwm_pin"]), duty)

    def ultrasonic_measure(self, trig_pin: int, echo_pin: int, timeout_s: float) -> Optional[float]:
        self.gpio_write(trig_pin, 0)
        time.sleep(0.002)
        self.gpio_write(trig_pin, 1)
        time.sleep(0.00001)
        self.gpio_write(trig_pin, 0)
        deadline = time.monotonic() + timeout_s
        while self.gpio_read(echo_pin) == 0:
            if time.monotonic() > deadline:
                return None
            time.sleep(0.0001)
        start = time.monotonic_ns()
        while self.gpio_read(echo_pin) == 1:
            if time.monotonic() > deadline:
                return None
            time.sleep(0.0001)
        elapsed_us = (time.monotonic_ns() - start) / 1000.0
        return elapsed_us * 0.0343 / 2.0  # 声速 343 m/s

    def cpu_temp_c(self) -> Optional[float]:
        for path in (
            "/sys/class/thermal/thermal_zone0/temp",
            "/sys/devices/virtual/thermal/thermal_zone0/temp",
        ):
            if os.path.isfile(path):
                try:
                    return float(self._read_text(path)) / 1000.0
                except (ValueError, HardwareError):
                    return None
        return None


# ---------------------------------------------------------------------------
# 单项自检函数
# ---------------------------------------------------------------------------
def _make_result(name: str, category: str, status: Status, message: str,
                 value: Any = None, expected: Any = None, hint: str = "") -> Result:
    return Result(name, category, status.value, message, value, expected, hint)


def check_battery(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    c = cfg["battery"]
    v = b.read_adc(int(c["adc_channel"])) * float(c["adc_scale"])
    if v > float(c["max_v"]):
        return _make_result("电池电压", "电源", Status.FAIL, "电池过压，可能损坏稳压器",
                            round(v, 2), f"{c['min_v']} ~ {c['max_v']} V",
                            "检查充电器/电池串联节数，立即断开充电")
    if v < float(c["min_v"]):
        return _make_result("电池电压", "电源", Status.FAIL, "电池欠压，无法保证电机与主控稳定",
                            round(v, 2), f"{c['min_v']} ~ {c['max_v']} V",
                            "更换或充电电池；低电压会导致 MCU 复位和电机抖动")
    if v < float(c["low_warn_v"]):
        return _make_result("电池电压", "电源", Status.WARN, "电池电量偏低",
                            round(v, 2), f">= {c['low_warn_v']} V", "建议尽快充电")
    return _make_result("电池电压", "电源", Status.PASS, "电压正常",
                        round(v, 2), f"{c['min_v']} ~ {c['max_v']} V")


def check_rails(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    details = []
    failed = []
    for rail_name, rc in cfg["rails"].items():
        v = b.read_adc(int(rc["adc_channel"]))
        lo, hi = float(rc["min_v"]), float(rc["max_v"])
        details.append(f"{rail_name}={v:.2f}V")
        if not (lo <= v <= hi):
            failed.append(f"{rail_name} 应为 {lo}~{hi}V，实测 {v:.2f}V")
    if failed:
        return _make_result("稳压电源轨", "电源", Status.FAIL, "; ".join(failed),
                            ", ".join(details), "5V/3V3 在容差内",
                            "检查 DC-DC/LDO 输出、接线与去耦电容，反接或短路会烧毁稳压器")
    return _make_result("稳压电源轨", "电源", Status.PASS, "各路电压正常", ", ".join(details))


def check_mcu(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    temp = b.cpu_temp_c()
    uptime = b.uptime_s()
    max_temp = float(cfg["system"]["cpu_temp_max_c"])
    if temp is not None and temp > max_temp:
        return _make_result("主控状态", "主控", Status.FAIL, "主控温度过高",
                            round(temp, 1), f"<= {max_temp} °C", "检查散热与风扇，避免降频或死机")
    parts = []
    if temp is not None:
        parts.append(f"温度 {temp:.1f}°C")
    if uptime is not None:
        parts.append(f"运行 {uptime:.0f}s")
    if not parts:
        return _make_result("主控状态", "主控", Status.SKIP, "当前平台不支持读取主控状态",
                            hint="可在 Linux 单板机上读取 /proc/uptime 与 thermal_zone")
    return _make_result("主控状态", "主控", Status.PASS, "主控运行正常", ", ".join(parts))


def check_i2c(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    ic = cfg["i2c"]
    missing_req, missing_opt, found = [], [], []
    for role, val in ic["required"].items():
        addr = int(str(val), 0)
        if b.i2c_probe(addr):
            found.append(f"{role}(0x{addr:02X})")
        else:
            missing_req.append(f"{role}(0x{addr:02X})")
    for role, val in ic["optional"].items():
        addr = int(str(val), 0)
        if b.i2c_probe(addr):
            found.append(f"{role}(0x{addr:02X})")
        else:
            missing_opt.append(f"{role}(0x{addr:02X})")
    if missing_req:
        return _make_result("I2C 总线", "通信", Status.FAIL,
                            f"必需设备无应答: {', '.join(missing_req)}",
                            ", ".join(found), "全部必需设备在线",
                            "检查 SDA/SCL 是否接反、上拉电阻(4.7kΩ)、供电与设备地址")
    if missing_opt:
        return _make_result("I2C 总线", "通信", Status.WARN,
                            f"可选设备未接入: {', '.join(missing_opt)}",
                            ", ".join(found), "必需设备在线", "若未使用这些模块可忽略")
    return _make_result("I2C 总线", "通信", Status.PASS, "I2C 设备全部在线", ", ".join(found))


def check_imu(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    imu = cfg["imu"]
    addr = int(str(cfg["i2c"]["required"]["imu"]), 0)
    who = b.i2c_read_byte(addr, int(imu["who_am_i_reg"]))
    if who != int(imu["who_am_i"]):
        return _make_result("IMU 姿态传感器", "传感器", Status.FAIL,
                            f"WHO_AM_I=0x{who:02X}，期望 0x{int(imu['who_am_i']):02X}",
                            f"0x{who:02X}", f"0x{int(imu['who_am_i']):02X}",
                            "芯片型号不符、I2C 地址错误或传感器损坏")
    words = b.i2c_read_words(addr, int(imu["accel_reg"]), 4)
    scale = float(imu["accel_scale_g"])
    ax, ay, az = [words[i] / scale for i in range(3)]
    g = math.sqrt(ax * ax + ay * ay + az * az)
    # MPU6050 温度公式：T = (raw / 340) + 36.53
    temps = (words[3] / 340.0) + 36.53
    if not (float(imu["accel_g_min"]) <= g <= float(imu["accel_g_max"])):
        return _make_result("IMU 姿态传感器", "传感器", Status.FAIL,
                            f"静止加速度模长 {g:.2f}g 异常（可能未静止或传感器故障）",
                            round(g, 3), f"{imu['accel_g_min']} ~ {imu['accel_g_max']} g",
                            "将小车平放静止后再测；若仍异常，检查 IMU 焊接与供电")
    if not (float(imu["temp_min_c"]) <= temps <= float(imu["temp_max_c"])):
        return _make_result("IMU 姿态传感器", "传感器", Status.WARN,
                            f"IMU 片内温度 {temps:.1f}°C 超出常规范围",
                            round(temps, 1), f"{imu['temp_min_c']} ~ {imu['temp_max_c']} °C")
    return _make_result("IMU 姿态传感器", "传感器", Status.PASS, "身份与加速度读数正常",
                        f"|a|={g:.2f}g, T={temps:.1f}°C")


def check_uart(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    uc = cfg["uart"]
    reply = b.uart_transfer(uc["port"], int(uc["baud"]), uc["probe"].encode("ascii"), float(uc["timeout_s"]))
    text = reply.decode("ascii", errors="replace").strip()
    if uc["expect"] not in text:
        return _make_result("串口通信", "通信", Status.FAIL,
                            f"未收到预期应答（收到 {text or '空'!r}）",
                            text, uc["expect"],
                            "检查 TX/RX 是否交叉接、波特率是否一致、GND 是否共地")
    return _make_result("串口通信", "通信", Status.PASS, "收发正常", text, uc["expect"])


def check_can(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    cc = cfg["can"]
    if not cc.get("enabled", False):
        return _make_result("CAN 总线", "通信", Status.SKIP, "配置中已禁用 CAN 检查")
    reply = b.can_transfer(cc["channel"], int(cc["tx_id"]), int(cc["rx_id"]),
                           bytes.fromhex(cc["payload"]), float(cc["timeout_s"]))
    expected = bytes.fromhex(cc["payload"])
    if reply != expected:
        return _make_result("CAN 总线", "通信", Status.FAIL,
                            f"回环数据不符: 收到 {reply.hex() or '空'}",
                            reply.hex(), expected.hex(),
                            "检查 CANH/CANL 是否接反、终端电阻 120Ω、波特率与 can0 是否 up")
    return _make_result("CAN 总线", "通信", Status.PASS, "帧收发一致", reply.hex())


def check_ultrasonic(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    uc = cfg["ultrasonic"]
    readings = []
    for _ in range(int(uc["samples"])):
        d = b.ultrasonic_measure(int(uc["trig_pin"]), int(uc["echo_pin"]), float(uc["timeout_s"]))
        if d is None:
            return _make_result("超声波测距", "传感器", Status.FAIL, "无 Echo 回波（超时）",
                                None, f"{uc['min_cm']} ~ {uc['max_cm']} cm",
                                "检查 Trig/Echo 接线、VCC 是否 5V、前方是否有吸音材质；切勿悬空测距")
        readings.append(round(d, 1))
        time.sleep(0.03)
    valid = [d for d in readings if float(uc["min_cm"]) <= d <= float(uc["max_cm"])]
    if len(valid) < max(1, int(uc["samples"]) - 1):
        return _make_result("超声波测距", "传感器", Status.FAIL, f"读数异常或抖动过大: {readings}",
                            readings, f"{uc['min_cm']} ~ {uc['max_cm']} cm", "检查探头与 Echo 分压电路")
    return _make_result("超声波测距", "传感器", Status.PASS, "多次测距一致", readings)


def check_line_sensors(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    rows = []
    bad = []
    for ch in cfg["line_sensors"]["channels"]:
        v = b.read_adc(int(ch["adc_channel"]))
        ok = float(ch["min_v"]) <= v <= float(ch["max_v"])
        rows.append(f"{ch['name']}={v:.2f}V")
        if not ok:
            bad.append(f"{ch['name']}({v:.2f}V 超出 {ch['min_v']}~{ch['max_v']}V)")
    if bad:
        return _make_result("循迹传感器", "传感器", Status.FAIL, "通道读数异常: " + "; ".join(bad),
                            ", ".join(rows), "各通道在有效电压范围",
                            "检查红外探头接线与阈值电位器；全 0V 或全 3.3V 常为断线/短路")
    return _make_result("循迹传感器", "传感器", Status.PASS, "各通道读数正常", ", ".join(rows))


def check_estop(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    ec = cfg["estop"]
    level = b.gpio_read(int(ec["pin"]))
    pressed = (level == 0) if ec.get("active_low", True) else (level == 1)
    if pressed:
        return _make_result("急停开关", "安全", Status.FAIL, "急停处于按下状态，已禁止电机测试",
                            "pressed", "released", "松开急停按钮后重新自检")
    return _make_result("急停开关", "安全", Status.PASS, "急停已释放", "released")


def check_motors(b: HardwareBackend, cfg: Dict[str, Any], enable_motors: bool = False) -> Result:
    if not enable_motors:
        return _make_result("电机与驱动", "执行器", Status.SKIP,
                            "未开启电机实测（防止上电意外移动）",
                            hint="确认小车架空、周围无人后加 --enable-motors")
    problems = []
    observed = []
    for side, m in cfg["motors"].items():
        before = b.read_encoder(side)
        try:
            b.set_motor(side, float(m["duty"]), 1)
            time.sleep(float(m["run_s"]))
            current = b.read_motor_current(side, m)
            delta = b.read_encoder(side) - before
        finally:
            b.set_motor(side, 0.0, 0)
        observed.append(f"{side}: Δ编码器={delta}, I={current:.2f}A")
        if current > float(m["max_current_a"]):
            problems.append(f"{side} 电流 {current:.2f}A 过大（堵转或短路）")
        elif current < float(m["min_current_a"]):
            problems.append(f"{side} 电流 {current:.2f}A 过低（电机断线或驱动未使能）")
        if delta < int(m["min_encoder_delta"]):
            problems.append(f"{side} 编码器无脉冲（{delta} < {m['min_encoder_delta']}，可能卡死或编码器断线）")
    if problems:
        return _make_result("电机与驱动", "执行器", Status.FAIL, "; ".join(problems),
                            "; ".join(observed), "电流在阈值内且编码器有脉冲",
                            "立即断电机电源，检查 H 桥驱动、电机线、编码器供电与机械卡滞")
    return _make_result("电机与驱动", "执行器", Status.PASS, "左右电机转动与电流正常",
                        "; ".join(observed))


def check_steering(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    sc = cfg["steering"]
    if not sc.get("enabled", True):
        return _make_result("转向舵机", "执行器", Status.SKIP, "配置中已禁用舵机检查")
    try:
        b.set_servo(float(sc["center_duty"]))
        time.sleep(0.05)
        v = b.read_adc(int(sc["feedback_adc"]))
    finally:
        b.set_servo(float(sc["center_duty"]))
    if not (float(sc["min_v"]) <= v <= float(sc["max_v"])):
        return _make_result("转向舵机", "执行器", Status.FAIL, f"舵机反馈电压异常 {v:.2f}V",
                            round(v, 2), f"{sc['min_v']} ~ {sc['max_v']} V",
                            "检查舵机电源线、PWM 信号线与反馈电位器")
    return _make_result("转向舵机", "执行器", Status.PASS, "中位反馈正常", round(v, 2))


def check_storage(b: HardwareBackend, cfg: Dict[str, Any]) -> Result:
    free = b.disk_free_mb()
    if free is None:
        return _make_result("存储空间", "系统", Status.SKIP, "当前平台不支持磁盘容量检查")
    minimum = float(cfg["system"]["disk_min_mb"])
    if free < minimum:
        return _make_result("存储空间", "系统", Status.WARN, f"剩余空间不足: {free:.0f} MB",
                            round(free, 1), f">= {minimum} MB", "清理日志与旧数据包，避免写满导致崩溃")
    return _make_result("存储空间", "系统", Status.PASS, "剩余空间充足", f"{free:.0f} MB")


@dataclass
class CheckSpec:
    name: str
    category: str
    required: bool
    fn: Callable[..., Result]


CHECKS: List[CheckSpec] = [
    CheckSpec("电池电压", "电源", True, check_battery),
    CheckSpec("稳压电源轨", "电源", True, check_rails),
    CheckSpec("主控状态", "主控", False, check_mcu),
    CheckSpec("I2C 总线", "通信", True, check_i2c),
    CheckSpec("IMU 姿态传感器", "传感器", True, check_imu),
    CheckSpec("串口通信", "通信", True, check_uart),
    CheckSpec("CAN 总线", "通信", False, check_can),
    CheckSpec("超声波测距", "传感器", True, check_ultrasonic),
    CheckSpec("循迹传感器", "传感器", False, check_line_sensors),
    CheckSpec("急停开关", "安全", True, check_estop),
    CheckSpec("电机与驱动", "执行器", True, check_motors),
    CheckSpec("转向舵机", "执行器", False, check_steering),
    CheckSpec("存储空间", "系统", False, check_storage),
]


# ---------------------------------------------------------------------------
# 自检执行器
# ---------------------------------------------------------------------------
def run_all_checks(backend: HardwareBackend, cfg: Dict[str, Any],
                   enable_motors: bool = False, skip: Sequence[str] = ()) -> List[Result]:
    """对外入口：顺序执行所有检查，急停状态会传递给电机检查。"""
    skip_set = set(skip)
    results: List[Result] = []
    try:
        for spec in CHECKS:
            if spec.name in skip_set:
                results.append(_make_result(spec.name, spec.category, Status.SKIP, "用户指定跳过"))
                continue
            t0 = time.perf_counter()
            try:
                if spec.name == "电机与驱动":
                    estop = next((r for r in results if r.name == "急停开关"), None)
                    if estop and estop.status != Status.PASS.value:
                        res = _make_result(spec.name, spec.category, Status.SKIP,
                                           "急停未通过，禁止电机测试", hint="先排除急停故障")
                    else:
                        res = check_motors(backend, cfg, enable_motors)
                else:
                    res = spec.fn(backend, cfg)
            except NotAvailable as exc:
                status = Status.WARN if spec.required else Status.SKIP
                res = _make_result(spec.name, spec.category, status,
                                   f"接口不可用: {exc}", hint="检查平台驱动与引脚映射")
            except HardwareError as exc:
                res = _make_result(spec.name, spec.category, Status.FAIL,
                                   f"硬件异常: {exc}", hint="检查接线、供电与驱动配置")
            except Exception as exc:
                res = _make_result(spec.name, spec.category, Status.ERROR,
                                   f"自检程序异常 [{type(exc).__name__}]: {exc}",
                                   hint=traceback.format_exc(limit=3).strip())
            res.duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            results.append(res)
    finally:
        try:
            backend.stop_all_motors()
        except NotAvailable:
            pass
        except Exception as exc:
            results.append(_make_result("电机关断(安全)", "安全", Status.ERROR,
                                        f"停电机失败: {exc}", hint="立即切断电机电源！"))
    return results


def summarize(results: Sequence[Result]) -> Dict[str, int]:
    counts = {s.value: 0 for s in Status}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    return counts


def format_report(results: Sequence[Result], board: str, counts: Dict[str, int],
                  backend_name: str) -> str:
    lines = [f"=== ADS 小车硬件自检报告 | 板型: {board} | 后端: {backend_name} ===",
             f"{'项目':<18}{'类别':<8}{'结果':<7}{'详情'}",
             "-" * 78]
    for r in results:
        detail = r.message
        if r.value is not None:
            detail += f"  [{r.value}]"
        lines.append(f"{r.name:<18}{r.category:<8}{r.status:<7}{detail}")
        if r.hint and r.status in (Status.FAIL.value, Status.WARN.value, Status.ERROR.value):
            lines.append(f"{'':<33}-> 建议: {r.hint.splitlines()[0]}")
    lines.append("-" * 78)
    lines.append("汇总: " + "  ".join(f"{k}={v}" for k, v in counts.items() if v))
    overall = "不通过，存在硬件故障或程序异常" if counts["FAIL"] or counts["ERROR"] else \
              ("通过（含告警，请关注）" if counts["WARN"] else "全部通过")
    lines.append("结论: " + overall)
    return "\n".join(lines)


def parse_faults(items: Sequence[str]) -> Dict[str, str]:
    faults: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"故障注入格式应为 KEY=VALUE，收到: {item}")
        key, value = item.split("=", 1)
        faults[key.strip()] = value.strip()
    return faults


def load_config(path: Optional[str]) -> Dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # 深拷贝
    if path:
        try:
            with open(path, "r", encoding="utf-8") as fp:
                user_cfg = json.load(fp)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"读取配置失败 {path}: {exc}") from exc
        if not isinstance(user_cfg, dict):
            raise ValueError("配置文件顶层必须是 JSON 对象")
        for key, val in user_cfg.items():
            if isinstance(val, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(val)
            else:
                cfg[key] = val
    return cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ADS 智能小车硬件自检程序",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="JSON 配置文件路径（会与默认配置合并）")
    p.add_argument("--dump-config", action="store_true", help="打印默认配置到标准输出并退出")
    p.add_argument("--mock", action="store_true", help="使用模拟硬件运行（无小车时验证程序）")
    p.add_argument("--enable-motors", action="store_true", help="允许实际驱动电机进行自检（危险）")
    p.add_argument("--inject-fault", action="append", default=[], metavar="KEY=VALUE",
                   help="仅 --mock 模式：注入故障，可重复。例: battery=8.2, motor_left=stall, i2c_missing=0x68")
    p.add_argument("--skip", action="append", default=[], metavar="NAME", help="跳过指定检查项")
    p.add_argument("--json-out", help="将自检报告写入 JSON 文件")
    p.add_argument("--list", action="store_true", help="列出所有检查项并退出")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dump_config:
        print(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2))
        return 0
    if args.list:
        for spec in CHECKS:
            print(f"{spec.name:<18} {spec.category:<6} {'必需' if spec.required else '可选'}")
        return 0
    try:
        cfg = load_config(args.config)
        faults = parse_faults(args.inject_fault)
        if faults and not args.mock:
            raise ValueError("--inject-fault 只能在 --mock 模式下使用")
        backend: HardwareBackend = MockBackend(cfg, faults) if args.mock else LinuxBackend(cfg)
    except (ValueError, KeyError) as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        return 2

    results = run_all_checks(backend, cfg, args.enable_motors, args.skip)
    counts = summarize(results)
    print(format_report(results, cfg.get("board", "unknown"), counts, backend.name))

    if args.json_out:
        payload = {
            "board": cfg.get("board"),
            "backend": backend.name,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "summary": counts,
            "results": [asdict(r) for r in results],
        }
        try:
            with open(args.json_out, "w", encoding="utf-8") as fp:
                json.dump(payload, fp, ensure_ascii=False, indent=2)
        except OSError as exc:
            print(f"写入报告失败: {exc}", file=sys.stderr)
            return 2

    return 1 if (counts["FAIL"] or counts["ERROR"]) else 0


if __name__ == "__main__":
    sys.exit(main())
