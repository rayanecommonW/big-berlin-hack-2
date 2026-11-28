"""Direct pure-Python Feetech STS3215 servo bus driver + in-process Digital Twin simulator.

Communicates directly with the USB-serial adapter at 1,000,000 baud using the standard
Feetech SCS/STS half-duplex packet protocol (0xFF 0xFF ID LEN INST PARAMS... CHK).
Zero proprietary binaries or external daemon dependencies.
"""

from __future__ import annotations

import asyncio
import fcntl
import logging
import math
import os
import select
import struct
import termios
import threading
import time
from dataclasses import dataclass

from .config import DEFAULT_CALIBRATION, ServoCalibration

log = logging.getLogger("vektor.servo_bus")

TICKS = 4096
TICK_RAD = (2.0 * math.pi) / TICKS

ARM_IDS = (1, 2, 3, 4, 5, 6, 7)
GRIPPER_ID = 8
ALL_IDS = ARM_IDS + (GRIPPER_ID,)

# Feetech STS3215 instructions
INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03
INST_SYNC_WRITE = 0x83

# Feetech STS3215 registers
REG_OFFSET = 0x1F
REG_TORQUE_ENABLE = 0x28
REG_ACC = 0x29
REG_GOAL_POSITION = 0x2A
REG_GOAL_SPEED = 0x2E
REG_TORQUE_LIMIT = 0x30
REG_PRESENT_POSITION = 0x38
REG_PRESENT_SPEED = 0x3A
REG_PRESENT_LOAD = 0x3C
REG_PRESENT_VOLTAGE = 0x3E
REG_PRESENT_TEMPERATURE = 0x3F
REG_STATUS = 0x41
REG_MOVING = 0x42
REG_PRESENT_CURRENT = 0x45

# Compact telemetry read block: 0x28..0x46 (31 bytes covers torque, goal, pos, speed, load, volt, temp, status, moving, current)
READ_START = 0x28
READ_LEN = 0x47 - READ_START  # 31 bytes

# macOS IOSSIOSPEED ioctl for non-standard 1 Mbps baudrate
_IOSSIOSPEED = 0x80045402


def fold_position(raw: int) -> int:
    if raw & 0x8000:
        return (TICKS - (raw & (TICKS - 1))) & (TICKS - 1)
    return raw & (TICKS - 1)


def _signed(raw: int, sign_bit: int) -> int:
    mag = raw & ((1 << sign_bit) - 1)
    return -mag if raw & (1 << sign_bit) else mag


def _u16(buf: bytes, offset: int) -> int:
    return struct.unpack_from("<H", buf, offset)[0] if len(buf) >= offset + 2 else 0


@dataclass
class ServoReading:
    servo_id: int
    tick: int = 2048
    goal_tick: int = 2048
    torque: bool = False
    speed: int = 0
    load: int = 0
    current: int = 0
    volt: float = 7.6
    temp: int = 26
    status: int = 0
    moving: bool = False
    stamp: float = 0.0


def tick_to_angle(cal: ServoCalibration, tick: float) -> float:
    mid_tick = 0.5 * (cal.range_min + cal.range_max)
    mid_angle = 0.5 * (cal.lower_rad + cal.upper_rad)
    return mid_angle + cal.sign * (tick - mid_tick) * TICK_RAD


def angle_to_tick(cal: ServoCalibration, angle_rad: float, margin_ticks: int = 12) -> int:
    mid_tick = 0.5 * (cal.range_min + cal.range_max)
    mid_angle = 0.5 * (cal.lower_rad + cal.upper_rad)
    raw = mid_tick + cal.sign * (angle_rad - mid_angle) / TICK_RAD
    lo = cal.range_min + margin_ticks
    hi = cal.range_max - margin_ticks
    return int(round(max(lo, min(hi, raw))))


def tick_to_norm(cal: ServoCalibration, tick: float) -> float:
    span = max(1, cal.range_max - cal.range_min)
    return max(0.0, min(1.0, (tick - cal.range_min) / span))


def norm_to_tick(cal: ServoCalibration, norm: float) -> int:
    span = cal.range_max - cal.range_min
    clamped = max(0.0, min(1.0, norm))
    return int(round(cal.range_min + clamped * span))


def angle_limits(cal: ServoCalibration) -> tuple[float, float]:
    a = tick_to_angle(cal, cal.range_min)
    b = tick_to_angle(cal, cal.range_max)
    lo, hi = (a, b) if a <= b else (b, a)
    return max(lo, cal.lower_rad), min(hi, cal.upper_rad)


def _build_packet(servo_id: int, inst: int, params: bytes = b"") -> bytes:
    length = 2 + len(params)
    chk = (~(servo_id + length + inst + sum(params))) & 0xFF
    return bytes((0xFF, 0xFF, servo_id, length, inst)) + params + bytes((chk,))


class ServoBus:
    """Common interface for direct hardware and Digital Twin simulator."""

    mode: str = "none"

    def __init__(self, calibration: dict[int, ServoCalibration] | None = None) -> None:
        self.calibration = calibration or dict(DEFAULT_CALIBRATION)
        self.readings: dict[int, ServoReading] = {}
        self.last_update: float = 0.0
        self.port_name: str = ""
        self.connect_generation: int = 0

    @property
    def state_age(self) -> float:
        return time.monotonic() - self.last_update if self.last_update else float("inf")

    @property
    def connected(self) -> bool:
        return self.state_age < 0.6 and all(i in self.readings for i in ALL_IDS)

    async def start(self) -> None:
        raise NotImplementedError

    async def stop(self) -> None:
        raise NotImplementedError

    async def sync_write(self, address: int, values: dict[int, bytes]) -> None:
        raise NotImplementedError

    async def write_goals(self, ticks: dict[int, int], *, clamp_to_cal: bool = True) -> None:
        safe: dict[int, bytes] = {}
        for sid, t in ticks.items():
            iv = max(0, min(TICKS - 1, int(t)))
            if clamp_to_cal:
                cal = self.calibration.get(sid)
                if cal is not None:
                    iv = max(cal.range_min + 8, min(cal.range_max - 8, iv))
            safe[sid] = (iv & 0xFFFF).to_bytes(2, "little")
        await self.sync_write(REG_GOAL_POSITION, safe)

    async def write_speed(self, speeds: dict[int, int]) -> None:
        await self.sync_write(
            REG_GOAL_SPEED,
            {sid: int(max(0, min(4000, spd))).to_bytes(2, "little") for sid, spd in speeds.items()},
        )

    async def write_acc(self, accs: dict[int, int]) -> None:
        await self.sync_write(
            REG_ACC,
            {sid: bytes((max(0, min(254, int(a))),)) for sid, a in accs.items()},
        )

    async def write_torque_limit(self, limits: dict[int, int]) -> None:
        await self.sync_write(
            REG_TORQUE_LIMIT,
            {sid: int(max(0, min(1000, lim))).to_bytes(2, "little") for sid, lim in limits.items()},
        )

    async def set_torque(self, ids: tuple[int, ...] | list[int], enable: bool) -> None:
        val = b"\x01" if enable else b"\x00"
        await self.sync_write(REG_TORQUE_ENABLE, {sid: val for sid in ids})


class STS3215SerialBus(ServoBus):
    """High-speed direct 1 Mbps serial driver for the 8 Feetech STS3215 servos."""

    mode = "real"

    def __init__(
        self,
        port: str,
        baud: int = 1_000_000,
        calibration: dict[int, ServoCalibration] | None = None,
    ) -> None:
        super().__init__(calibration)
        self.port_name = port
        self._baud = baud
        self._fd: int | None = None
        self._io_lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._thread: threading.Thread | None = None

    def _open_port(self) -> int:
        fd = os.open(self.port_name, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            attrs = termios.tcgetattr(fd)
            attrs[0] = 0  # iflag
            attrs[1] = 0  # oflag
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
            attrs[3] = 0  # lflag
            attrs[4] = termios.B115200
            attrs[5] = termios.B115200
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            fcntl.ioctl(fd, _IOSSIOSPEED, struct.pack("I", self._baud))
            termios.tcflush(fd, termios.TCIOFLUSH)
            return fd
        except Exception:
            os.close(fd)
            raise

    def _write_raw(self, pkt: bytes) -> None:
        if self._fd is None:
            raise ConnectionError("Serial port not open")
        view = memoryview(pkt)
        sent = 0
        while sent < len(pkt):
            n = os.write(self._fd, view[sent:])
            sent += n

    def _read_packet(self, expected_id: int, timeout: float = 0.015) -> bytes | None:
        if self._fd is None:
            return None
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rem = max(0.0, deadline - time.monotonic())
            r, _, _ = select.select([self._fd], [], [], rem)
            if not r:
                continue
            try:
                chunk = os.read(self._fd, 128)
            except BlockingIOError:
                continue
            if not chunk:
                continue
            buf.extend(chunk)
            # Align header 0xFF 0xFF
            while len(buf) >= 2 and not (buf[0] == 0xFF and buf[1] == 0xFF):
                del buf[0]
            if len(buf) >= 4:
                pkt_len = 4 + buf[3]
                if len(buf) >= pkt_len:
                    pkt = bytes(buf[:pkt_len])
                    chk = (~sum(pkt[2:-1])) & 0xFF
                    if chk == pkt[-1] and pkt[2] == expected_id:
                        return pkt
                    del buf[0]
        return None

    def _read_servo(self, sid: int) -> ServoReading | None:
        if self._fd is None:
            return None
        termios.tcflush(self._fd, termios.TCIFLUSH)
        self._write_raw(_build_packet(sid, INST_READ, bytes((READ_START, READ_LEN))))
        resp = self._read_packet(sid, timeout=0.014)
        if resp is None or len(resp) < 6 + READ_LEN:
            return None
        d = resp[5 : 5 + READ_LEN]

        def off(reg: int) -> int:
            return reg - READ_START

        return ServoReading(
            servo_id=sid,
            tick=fold_position(_u16(d, off(REG_PRESENT_POSITION))),
            goal_tick=fold_position(_u16(d, off(REG_GOAL_POSITION))),
            torque=d[off(REG_TORQUE_ENABLE)] != 0,
            speed=_signed(_u16(d, off(REG_PRESENT_SPEED)), 15),
            load=_signed(_u16(d, off(REG_PRESENT_LOAD)), 10),
            current=abs(_signed(_u16(d, off(REG_PRESENT_CURRENT)), 15)),
            volt=round(d[off(REG_PRESENT_VOLTAGE)] / 10.0, 1),
            temp=int(d[off(REG_PRESENT_TEMPERATURE)]),
            status=int(d[off(REG_STATUS)]),
            moving=d[off(REG_MOVING)] != 0,
            stamp=time.monotonic(),
        )

    def _poll_loop(self) -> None:
        log.info("Starting STS3215 serial poller on %s @ %d baud", self.port_name, self._baud)
        while not self._stop_flag.is_set():
            try:
                if self._fd is None:
                    self._fd = self._open_port()
                    self.connect_generation += 1
                    log.info("Opened serial bus %s (gen=%d)", self.port_name, self.connect_generation)
                snap: dict[int, ServoReading] = {}
                with self._io_lock:
                    for sid in ALL_IDS:
                        rd = self._read_servo(sid)
                        if rd is not None:
                            snap[sid] = rd
                        elif sid in self.readings:
                            snap[sid] = self.readings[sid]
                if len(snap) == len(ALL_IDS):
                    self.readings = snap
                    self.last_update = time.monotonic()
                time.sleep(0.004)
            except Exception as exc:
                log.warning("Serial bus poll error (%s): %s", self.port_name, exc)
                with self._io_lock:
                    if self._fd is not None:
                        try:
                            os.close(self._fd)
                        except OSError:
                            pass
                        self._fd = None
                time.sleep(0.5)

    async def start(self) -> None:
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._poll_loop, name="sts3215-poll", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 3.0
        while not self.connected and time.monotonic() < deadline:
            await asyncio.sleep(0.05)

    async def stop(self) -> None:
        self._stop_flag.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._io_lock:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None

    def _sync_write_blocking(self, address: int, values: dict[int, bytes]) -> None:
        if not values:
            return
        sizes = {len(v) for v in values.values()}
        if len(sizes) != 1:
            raise ValueError("All sync_write payloads must have identical byte length")
        item_len = next(iter(sizes))
        params = bytearray((address, item_len))
        for sid, payload in values.items():
            params.append(sid & 0xFF)
            params.extend(payload)
        pkt = _build_packet(0xFE, INST_SYNC_WRITE, bytes(params))
        with self._io_lock:
            if self._fd is None:
                raise ConnectionError("Serial port not open")
            self._write_raw(pkt)

    async def sync_write(self, address: int, values: dict[int, bytes]) -> None:
        await asyncio.to_thread(self._sync_write_blocking, address, values)


class SimServoBus(ServoBus):
    """Smooth 100 Hz simulated 8-servo bus for Digital Twin & offline testing."""

    mode = "sim"
    MAX_SPEED = 3200.0

    def __init__(self, calibration: dict[int, ServoCalibration] | None = None) -> None:
        super().__init__(calibration)
        self.port_name = "DIGITAL_TWIN"
        self._pos: dict[int, float] = {}
        self._vel: dict[int, float] = {}
        self._speed_limit: dict[int, float] = {}
        self._acc: dict[int, float] = {}
        self._task: asyncio.Task | None = None

        # Start at a clean upright outward-facing scan pose
        init_deg = {1: 0.0, 2: -18.0, 3: -25.0, 4: 35.0, 5: 0.0, 6: 48.0, 7: 0.0}
        for sid in ALL_IDS:
            cal = self.calibration[sid]
            start_tick = (
                norm_to_tick(cal, 0.35)
                if sid == GRIPPER_ID
                else angle_to_tick(cal, math.radians(init_deg[sid]))
            )
            self.readings[sid] = ServoReading(
                servo_id=sid,
                tick=start_tick,
                goal_tick=start_tick,
                torque=True,
                volt=7.6,
                temp=27,
                stamp=time.monotonic(),
            )
            self._pos[sid] = float(start_tick)
            self._vel[sid] = 0.0
            self._speed_limit[sid] = self.MAX_SPEED
            self._acc[sid] = 0.0

    async def start(self) -> None:
        self.last_update = time.monotonic()
        self._task = asyncio.create_task(self._sim_loop(), name="sim-bus")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _sim_loop(self) -> None:
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.01)
            now = time.monotonic()
            dt = min(0.05, now - last)
            last = now
            for sid, m in self.readings.items():
                if m.torque:
                    err = m.goal_tick - self._pos[sid]
                    vmax = self._speed_limit[sid]
                    v_des = max(-vmax, min(vmax, err * 24.0))
                    acc = self._acc[sid]
                    if acc > 0:
                        dv = acc * 100.0 * dt
                        v_des = max(self._vel[sid] - dv, min(self._vel[sid] + dv, v_des))
                    self._vel[sid] = v_des
                    self._pos[sid] += v_des * dt
                else:
                    self._vel[sid] = 0.0
                m.tick = int(round(self._pos[sid])) % TICKS
                m.speed = int(self._vel[sid])
                m.moving = abs(self._vel[sid]) > 5
                m.load = int(min(300, abs(self._vel[sid]) * 0.04))
                m.current = int(min(400, abs(self._vel[sid]) * 0.02 + (8 if m.torque else 0)))
                m.stamp = now
            self.last_update = now

    async def sync_write(self, address: int, values: dict[int, bytes]) -> None:
        for sid, payload in values.items():
            m = self.readings.get(sid)
            if m is None:
                continue
            if address == REG_GOAL_POSITION:
                m.goal_tick = int.from_bytes(payload[:2], "little") % TICKS
            elif address == REG_TORQUE_ENABLE:
                m.torque = payload[0] != 0
                if m.torque:
                    m.goal_tick = m.tick
            elif address == REG_GOAL_SPEED:
                spd = int.from_bytes(payload[:2], "little")
                self._speed_limit[sid] = float(spd) if spd > 0 else self.MAX_SPEED
            elif address == REG_ACC:
                self._acc[sid] = float(payload[0])
