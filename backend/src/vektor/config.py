"""Runtime configuration for Vektor."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(REPO_ROOT / ".env", override=False)


@dataclass(frozen=True)
class ServoCalibration:
    servo_id: int
    name: str
    range_min: int
    range_max: int
    lower_rad: float
    upper_rad: float
    sign: float = 1.0


# Calibrated tick bounds for the 8-servo (7-DoF + gripper) arm.
# Hardware EEPROM homing_offset centers each arm joint at tick 2048.
DEFAULT_CALIBRATION: dict[int, ServoCalibration] = {
    1: ServoCalibration(1, "rev_motor_01", 1082, 3014, -1.5509, 1.5509, 1.0),
    2: ServoCalibration(2, "rev_motor_02", 980, 3116, -1.6122, 1.6122, 1.0),
    3: ServoCalibration(3, "rev_motor_03", 884, 3212, -1.7610, 1.7610, 1.0),
    4: ServoCalibration(4, "rev_motor_04", 891, 3205, -1.7533, 1.7533, 1.0),
    5: ServoCalibration(5, "rev_motor_05", 153, 3943, -2.6200, 3.2520, 1.0),
    6: ServoCalibration(6, "rev_motor_06", 1018, 3078, -1.3775, 1.7641, 1.0),
    7: ServoCalibration(7, "rev_motor_07", 113, 3983, -3.2014, 2.7336, 1.0),
    8: ServoCalibration(8, "rev_motor_08", 1254, 2842, 0.0, 2.2028, 1.0),
}


def auto_detect_serial_port() -> str | None:
    env_port = os.getenv("VEKTOR_SERIAL_PORT", "").strip()
    if env_port:
        return env_port
    candidates = sorted(glob.glob("/dev/cu.usbmodem*"))
    return candidates[0] if candidates else None


@dataclass
class VektorConfig:
    host: str = field(default_factory=lambda: os.getenv("VEKTOR_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("VEKTOR_PORT", "8780")))
    sim: bool = field(default_factory=lambda: os.getenv("VEKTOR_SIM", "0") in ("1", "true", "yes"))
    serial_port: str | None = field(default_factory=auto_detect_serial_port)
    serial_baud: int = 1_000_000

    # Camera
    camera_index: int = field(default_factory=lambda: int(os.getenv("VEKTOR_CAMERA_INDEX", "0")))
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30

    # Paths
    repo_root: Path = REPO_ROOT
    urdf_path: Path = REPO_ROOT / "assets" / "arm" / "vektor_arm.urdf"
    assets_dir: Path = REPO_ROOT / "assets"
    frontend_dist: Path = REPO_ROOT / "frontend" / "dist"
    yunet_model: Path = REPO_ROOT / "models" / "vision" / "face_detection_yunet_2023mar.onnx"
    distil_dir: Path = REPO_ROOT / "distil"
    rest_pose_path: Path = REPO_ROOT / "config" / "rest_pose.json"
    recordings_dir: Path = field(default_factory=lambda: Path(os.getenv("VEKTOR_RECORDINGS_DIR", str(REPO_ROOT / "recordings" / "runs"))))
    whisper_model_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "VEKTOR_WHISPER_DIR",
                str(
                    REPO_ROOT / "models" / "whisper-large-v3-turbo"
                    if (REPO_ROOT / "models" / "whisper-large-v3-turbo").exists()
                    else Path.home() / "Documents" / "elrobot-agent" / "models" / "whisper-large-v3-turbo"
                ),
            )
        )
    )
    silero_vad_path: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "VEKTOR_VAD_PATH",
                str(
                    REPO_ROOT / "models" / "silero-vad" / "silero_vad.onnx"
                    if (REPO_ROOT / "models" / "silero-vad" / "silero_vad.onnx").exists()
                    else Path.home() / "Documents" / "elrobot-agent" / "models" / "silero-vad" / "silero_vad.onnx"
                ),
            )
        )
    )
    kokoro_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "VEKTOR_KOKORO_DIR",
                str(
                    REPO_ROOT / "models" / "kokoro"
                    if (REPO_ROOT / "models" / "kokoro").exists()
                    else Path.home() / "Documents" / "elrobot-agent" / "models" / "kokoro"
                ),
            )
        )
    )
    tts_voice: str = field(default_factory=lambda: os.getenv("VEKTOR_TTS_VOICE", "am_puck"))
    tts_speed: float = field(default_factory=lambda: float(os.getenv("VEKTOR_TTS_SPEED", "1.12")))

    # Motion safety limits
    control_hz: float = 50.0
    max_joint_speed: float = 1.25
    max_joint_accel: float = 4.8
    limit_margin_rad: float = 0.08
    arm_torque_limit: int = 800
    gripper_torque_limit: int = 500
    servo_acc: int = 120
    gripper_speed: int = 1600
    gripper_open_at_max: bool = True
    holding_min_open: float = 0.07
    grasp_squeeze_ticks: int = 35
    table_z: float = 0.0
    floor_clearance: float = 0.02

    # Local Distil Labs SLM (llama-server OpenAI-compatible API, 100% offline)
    slm_base_url: str = field(default_factory=lambda: os.getenv("VEKTOR_SLM_URL", "http://127.0.0.1:8081/v1"))
    slm_model_name: str = field(default_factory=lambda: os.getenv("VEKTOR_SLM_MODEL", "vektor-policy-0.8b"))
    slm_base_compare_url: str = field(default_factory=lambda: os.getenv("VEKTOR_BASE_SLM_URL", "http://127.0.0.1:8082/v1"))
    slm_base_model_name: str = field(default_factory=lambda: os.getenv("VEKTOR_BASE_SLM_MODEL", "Qwen3.5-0.8B-base"))
    decision_hz: float = 10.0

    # ClickHouse local observability
    clickhouse_url: str = field(default_factory=lambda: os.getenv("VEKTOR_CLICKHOUSE_URL", "http://127.0.0.1:8123"))
    clickhouse_db: str = field(default_factory=lambda: os.getenv("VEKTOR_CLICKHOUSE_DB", "vektor"))
    clickhouse_user: str = field(default_factory=lambda: os.getenv("VEKTOR_CLICKHOUSE_USER", "vektor"))
    clickhouse_password: str = field(default_factory=lambda: os.getenv("VEKTOR_CLICKHOUSE_PASSWORD", "vektor_local_dev"))
