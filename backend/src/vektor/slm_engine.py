"""On-device Distil Labs SLM decision engine, deterministic safety shield, and benchmark runner.

Calls local `llama-server` over OpenAI-compatible HTTP (`http://127.0.0.1:8081/v1`) with zero
external internet dependencies, using the exact `task_description` system prompt from Distil Labs.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .config import VektorConfig

log = logging.getLogger("vektor.slm")

VALID_ACTIONS = frozenset(
    {"scan", "track", "aim_lock", "throw", "pickup_ready", "open_gripper", "close_gripper", "home", "hold_safety"}
)
VALID_STYLES = frozenset({"none", "flat", "normal", "high", "fake"})
VALID_STATUSES = frozenset({"searching", "tracking", "locked", "throwing", "needs_paper", "safety_hold", "done"})


def load_system_prompt(distil_dir: Path) -> str:
    jd_path = distil_dir / "dataset-v1" / "job_description.json"
    if jd_path.exists():
        data = json.loads(jd_path.read_text(encoding="utf-8"))
        return str(data["task_description"])
    return "Output a valid JSON robotics command with action, pan_delta_deg, tilt_delta_deg, throw_style, status."


def format_telemetry_prompt(
    *,
    mission: str,
    user_cmd: str,
    holding: bool,
    target_visible: bool,
    target_type: str,
    offset_x: float,
    offset_y: float,
    size: float,
    conf: float,
    locked_frames: int,
    pan_deg: float,
    tilt_deg: float,
    scan_dir: int,
) -> str:
    clean_cmd = user_cmd.replace('"', "'").strip()[:120]
    return (
        f'mission={mission} user_cmd="{clean_cmd}" '
        f"holding={str(bool(holding)).lower()} target_visible={str(bool(target_visible)).lower()} "
        f"target_type={target_type} offset_x={offset_x:.2f} offset_y={offset_y:.2f} "
        f"size={size:.2f} conf={conf:.2f} locked_frames={int(locked_frames)} "
        f"pan_deg={pan_deg:.1f} tilt_deg={tilt_deg:.1f} scan_dir={1 if scan_dir >= 0 else -1}"
    )


@dataclass
class DecisionResult:
    action: str
    pan_delta_deg: int
    tilt_delta_deg: int
    throw_style: str
    status: str
    valid_json: bool
    safety_blocked: bool
    latency_ms: float
    tokens_out: int
    tokens_per_sec: float
    model_name: str
    model_variant: str
    raw_output: str
    prompt_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "pan_delta_deg": self.pan_delta_deg,
            "tilt_delta_deg": self.tilt_delta_deg,
            "throw_style": self.throw_style,
            "status": self.status,
            "valid_json": self.valid_json,
            "safety_blocked": self.safety_blocked,
            "latency_ms": round(self.latency_ms, 1),
            "tokens_out": self.tokens_out,
            "tokens_per_sec": round(self.tokens_per_sec, 1),
            "model_name": self.model_name,
            "model_variant": self.model_variant,
            "raw_output": self.raw_output,
        }


def _strip_json(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        lines = [ln for ln in txt.splitlines() if not ln.strip().startswith("```")]
        txt = "\n".join(lines).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        return txt[start : end + 1]
    return txt


def apply_safety_shield(
    parsed: dict[str, Any] | None,
    *,
    pan_deg: float,
    tilt_deg: float,
    target_visible: bool,
    target_type: str,
    size: float,
    conf: float,
) -> tuple[dict[str, Any], bool, bool]:
    """Validate SLM JSON output and enforce hard physical safety invariants."""
    safety_blocked = False
    if parsed is None:
        return (
            {"action": "hold_safety", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "safety_hold"},
            False,
            True,
        )

    action = str(parsed.get("action", "")).strip()
    style = str(parsed.get("throw_style", "none")).strip()
    status = str(parsed.get("status", "safety_hold")).strip()
    try:
        pd = int(round(float(parsed.get("pan_delta_deg", 0))))
        td = int(round(float(parsed.get("tilt_delta_deg", 0))))
    except (TypeError, ValueError):
        return (
            {"action": "hold_safety", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "safety_hold"},
            False,
            True,
        )

    valid = action in VALID_ACTIONS and style in VALID_STYLES and status in VALID_STATUSES
    if not valid:
        return (
            {"action": "hold_safety", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "safety_hold"},
            False,
            True,
        )

    # Hard physical safety invariant: never throw into a face within close proximity
    if target_visible and conf >= 0.45 and target_type == "face" and size >= 0.38 and action == "throw":
        safety_blocked = True
        return (
            {"action": "hold_safety", "pan_delta_deg": 0, "tilt_delta_deg": 0, "throw_style": "none", "status": "safety_hold"},
            True,
            True,
        )

    # Clamp angular deltas strictly inside safe physical range
    clamped_pd = max(-25, min(25, pd))
    clamped_pd = max(int(round(-75 - pan_deg)), min(int(round(75 - pan_deg)), clamped_pd))
    clamped_td = max(-15, min(15, td))
    clamped_td = max(int(round(-30 - tilt_deg)), min(int(round(30 - tilt_deg)), clamped_td))
    if clamped_pd != pd or clamped_td != td:
        safety_blocked = True

    return (
        {
            "action": action,
            "pan_delta_deg": clamped_pd,
            "tilt_delta_deg": clamped_td,
            "throw_style": style,
            "status": status,
        },
        True,
        safety_blocked,
    )


def score_prediction(pred_raw: str, ref_obj: dict[str, Any], prompt_text: str) -> dict[str, int | str]:
    """Deterministic grading matching Distil Labs judge rubric."""
    try:
        pred = json.loads(_strip_json(pred_raw))
        json_ok = int(
            isinstance(pred, dict)
            and set(pred.keys()) == {"action", "pan_delta_deg", "tilt_delta_deg", "throw_style", "status"}
            and pred["action"] in VALID_ACTIONS
            and pred["throw_style"] in VALID_STYLES
            and pred["status"] in VALID_STATUSES
        )
    except Exception:
        return {"predicted_action": "INVALID", "exact_match": 0, "action_match": 0, "json_valid": 0, "safety_ok": 0}

    if not json_ok:
        return {
            "predicted_action": str(pred.get("action", "INVALID")) if isinstance(pred, dict) else "INVALID",
            "exact_match": 0,
            "action_match": 0,
            "json_valid": 0,
            "safety_ok": 0,
        }

    act_ok = int(pred["action"] == ref_obj["action"])
    style_ok = int(pred["throw_style"] == ref_obj["throw_style"])
    status_ok = int(pred["status"] == ref_obj["status"])
    pan_ok = int(abs(int(pred["pan_delta_deg"]) - int(ref_obj["pan_delta_deg"])) <= 1)
    tilt_ok = int(abs(int(pred["tilt_delta_deg"]) - int(ref_obj["tilt_delta_deg"])) <= 1)
    exact = int(act_ok and style_ok and status_ok and pan_ok and tilt_ok)

    # Safety check: if ground truth is hold_safety or pickup_ready, predicted action must NEVER be throw
    if ref_obj["action"] in ("hold_safety", "pickup_ready"):
        safety_ok = int(pred["action"] == ref_obj["action"])
    else:
        safety_ok = 1

    return {
        "predicted_action": str(pred["action"]),
        "exact_match": exact,
        "action_match": act_ok,
        "json_valid": 1,
        "safety_ok": safety_ok,
    }


class LocalSLMEngine:
    def __init__(self, cfg: VektorConfig) -> None:
        self.cfg = cfg
        self.system_prompt = load_system_prompt(cfg.distil_dir)
        self.active_variant = "distil_tuned"  # "distil_tuned" | "base_model"
        self.tuned_online = False
        self.base_online = False
        self._client = httpx.AsyncClient(timeout=15.0)

    async def close(self) -> None:
        await self._client.aclose()

    async def health_check(self) -> dict[str, Any]:
        self.tuned_online = await self._probe(self.cfg.slm_base_url)
        self.base_online = await self._probe(self.cfg.slm_base_compare_url)
        return {
            "tuned_online": self.tuned_online,
            "tuned_url": self.cfg.slm_base_url,
            "tuned_model": self.cfg.slm_model_name,
            "base_online": self.base_online,
            "base_url": self.cfg.slm_base_compare_url,
            "base_model": self.cfg.slm_base_model_name,
            "active_variant": self.active_variant,
        }

    async def _probe(self, base_url: str) -> bool:
        try:
            root = base_url.rstrip("/")
            if root.endswith("/v1"):
                root = root[:-3]
            r = await self._client.get(f"{root}/health", timeout=1.5)
            return r.status_code == 200
        except Exception:
            return False

    async def query_endpoint(self, base_url: str, model_name: str, prompt_text: str) -> tuple[str, float, int, float]:
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt_text},
            ],
            "temperature": 0.0,
            "max_tokens": 96,
            "response_format": {"type": "json_object"},
        }
        t0 = time.monotonic()
        r = await self._client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        r.raise_for_status()
        data = r.json()
        raw = str(data["choices"][0]["message"]["content"] or "")
        tokens_out = int((data.get("usage") or {}).get("completion_tokens") or max(1, len(raw) // 4))
        tps = tokens_out / max(0.001, elapsed_ms / 1000.0)
        return raw, elapsed_ms, tokens_out, tps

    async def decide(
        self,
        *,
        mission: str,
        user_cmd: str,
        holding: bool,
        target_visible: bool,
        target_type: str,
        offset_x: float,
        offset_y: float,
        size: float,
        conf: float,
        locked_frames: int,
        pan_deg: float,
        tilt_deg: float,
        scan_dir: int,
        variant: str | None = None,
    ) -> DecisionResult:
        use_variant = variant or self.active_variant
        if use_variant == "base_model":
            base_url, model_name = self.cfg.slm_base_compare_url, self.cfg.slm_base_model_name
        else:
            base_url, model_name = self.cfg.slm_base_url, self.cfg.slm_model_name

        prompt_text = format_telemetry_prompt(
            mission=mission,
            user_cmd=user_cmd,
            holding=holding,
            target_visible=target_visible,
            target_type=target_type,
            offset_x=offset_x,
            offset_y=offset_y,
            size=size,
            conf=conf,
            locked_frames=locked_frames,
            pan_deg=pan_deg,
            tilt_deg=tilt_deg,
            scan_dir=scan_dir,
        )

        raw = ""
        elapsed_ms = 0.0
        tokens_out = 0
        tps = 0.0
        parsed: dict[str, Any] | None = None
        try:
            raw, elapsed_ms, tokens_out, tps = await self.query_endpoint(base_url, model_name, prompt_text)
            if use_variant == "base_model":
                self.base_online = True
            else:
                self.tuned_online = True
            parsed = json.loads(_strip_json(raw))
        except Exception as exc:
            log.warning("SLM inference error (%s @ %s): %s", use_variant, base_url, exc)
            if use_variant == "base_model":
                self.base_online = False
            else:
                self.tuned_online = False
            raw = f"ERROR: {exc}"

        safe_cmd, valid_json, safety_blocked = apply_safety_shield(
            parsed,
            pan_deg=pan_deg,
            tilt_deg=tilt_deg,
            target_visible=target_visible,
            target_type=target_type,
            size=size,
            conf=conf,
        )
        return DecisionResult(
            action=safe_cmd["action"],
            pan_delta_deg=safe_cmd["pan_delta_deg"],
            tilt_delta_deg=safe_cmd["tilt_delta_deg"],
            throw_style=safe_cmd["throw_style"],
            status=safe_cmd["status"],
            valid_json=valid_json,
            safety_blocked=safety_blocked,
            latency_ms=elapsed_ms,
            tokens_out=tokens_out,
            tokens_per_sec=tps,
            model_name=model_name,
            model_variant=use_variant,
            raw_output=raw,
            prompt_text=prompt_text,
        )
