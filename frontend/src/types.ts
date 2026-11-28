export interface JointState {
  id: number;
  name: string;
  q: number;
  q_deg: number;
  q_goal: number;
  lower: number;
  upper: number;
  tick: number;
  load: number;
  temp: number;
  volt: number;
  torque: boolean;
  error: number;
}

export interface VisionDetection {
  type: string;
  box: number[];
  offset_x: number;
  offset_y: number;
  size: number;
  conf: number;
  depth_m?: number | null;
  world_pos_3d?: [number, number, number] | null;
}

export interface VisionTelemetry {
  visible: boolean;
  target_type: string;
  offset_x: number;
  offset_y: number;
  size: number;
  conf: number;
  flipped_180?: boolean;
  pinhole_depth_m?: number | null;
  world_pos_3d?: [number, number, number] | null;
  fps: number;
  inference_ms: number;
  source: string;
  detections: VisionDetection[];
}

export interface Target3D {
  pos: [number, number, number];
  depth_m?: number | null;
  target_type?: string;
  conf?: number;
  method?: string;
  baseline_m?: number;
  parallax_deg?: number;
  gap_m?: number;
  pov1_cam?: [number, number, number];
  pov2_cam?: [number, number, number];
  timestamp?: number;
}

export interface WorldFace {
  id: string;
  target_type: string;
  pos: [number, number, number];
  conf: number;
  depth_m?: number | null;
  method?: string;
  live: boolean;
  primary: boolean;
  age_s: number;
  timestamp: number;
  pov1_cam?: [number, number, number];
  pov2_cam?: [number, number, number];
}

export interface Paper3D {
  pos: [number, number, number];
  conf?: number;
  state: 'on_table' | 'in_gripper' | 'thrown';
  found_by_vision?: boolean;
  live?: boolean;
  timestamp?: number;
}

export interface PredictedMove {
  action: string;
  pan_delta_deg: number;
  tilt_delta_deg: number;
  throw_style: string;
  status: string;
  latency_ms: number;
  model_name: string;
  model_variant: string;
  next_tcp: [number, number, number];
  next_aim_end: [number, number, number];
  timestamp?: number;
}

export interface AutonomousStatus {
  running: boolean;
  mission: string;
  locked_frames: number;
  scan_dir: number;
  slm_variant: 'distil_tuned' | 'base_model';
  tuned_online: boolean;
  base_online: boolean;
  clickhouse_online: boolean;
  recording?: boolean;
  recording_id?: string | null;
  voice_ready?: boolean;
  voice_warmed?: boolean;
  voice_speaking?: boolean;
  voice_muted?: boolean;
  voice_locked?: boolean;
  tts_voice?: string;
}

export interface HistoryShot {
  name: string;
  label: string;
  url: string;
}

export interface HistoryRun {
  id: string;
  started_at: string;
  ended_at: string | null;
  duration_s: number;
  mission: string;
  user_cmd: string;
  source: string;
  grab_first: boolean;
  rear_mode: boolean;
  holding: boolean;
  grip_width_mm: number;
  throw_style: string | null;
  pan_deg: number;
  release_speed_mps: number;
  estimated_range_m: number;
  frame_count: number;
  fps: number;
  has_video: boolean;
  video_bytes: number;
  video_url: string | null;
  screenshots: HistoryShot[];
  status: 'recording' | 'complete' | 'stopped' | 'error';
}

export interface VoiceStatus {
  ready: boolean;
  warmed: boolean;
  warming: boolean;
  model: string;
  vad_online: boolean;
  tts_online: boolean;
  warm_ms: number | null;
  last_heard: string;
  last_intent: string;
  error: string | null;
}

export interface VoiceUtteranceResponse {
  ok: boolean;
  text: string;
  rejected?: string | null;
  intent?: string;
  summary?: string;
  reply?: string;
  infer_ms?: number;
  decode_ms?: number;
  error?: string;
}

export interface RobotSnapshot {
  type: 'state';
  t: number;
  mode: string;
  port: string;
  connected: boolean;
  torque: boolean;
  busy: boolean;
  activity: string;
  rear_mode?: boolean;
  facing_rear?: boolean;
  folded_rest?: boolean;
  rest_pose_deg?: number[];
  pan_deg: number;
  tilt_deg: number;
  joints: JointState[];
  gripper: {
    open: number;
    width_mm: number;
    holding: boolean;
  };
  ee: {
    pos: [number, number, number];
    quat: [number, number, number, number];
    approach: [number, number, number];
  } | null;
  target_3d?: Target3D | null;
  world_faces?: WorldFace[];
  paper_3d?: Paper3D | null;
  predicted_move?: PredictedMove | null;
  health: {
    max_temp_c: number;
    min_volt: number;
    max_load: number;
  };
  vision?: VisionTelemetry;
  autonomous?: AutonomousStatus;
}

export interface DecisionLog {
  t: number;
  mission?: string;
  action: string;
  pan_delta_deg: number;
  tilt_delta_deg: number;
  throw_style: string;
  status: string;
  valid_json: boolean;
  safety_blocked: boolean;
  latency_ms: number;
  tokens_out: number;
  tokens_per_sec: number;
  model_name: string;
  model_variant: string;
  raw_output: string;
  pan_deg?: number;
  tilt_deg?: number;
}

export interface SystemEvent {
  id: number;
  t: number;
  kind: string;
  level?: string;
  text?: string;
  [key: string]: unknown;
}

export interface ClickHouseSummary {
  connected: boolean;
  window_minutes: number;
  inference_by_variant?: Array<{
    model_variant: string;
    model_name: string;
    calls: number;
    p50_ms: number;
    p95_ms: number;
    avg_tps: number;
    valid_json_pct: number;
    safety_blocks: number;
  }>;
  action_distribution?: Array<{
    action: string;
    cnt: number;
    avg_ms: number;
  }>;
  latency_series?: Array<{
    bucket: string;
    avg_ms: number;
    calls: number;
  }>;
  joint_health?: {
    samples?: number;
    peak_temp_c?: number;
    min_volt?: number;
    peak_load?: number;
  };
  recent_throws?: Array<{
    ts: string;
    target_type: string;
    pan_deg: number;
    throw_style: string;
    speed_mps: number;
    elev_deg: number;
    range_m: number;
    dry_run: number;
    model_name: string;
  }>;
  eval_comparison?: Array<{
    model_variant: string;
    model_name: string;
    n_rows: number;
    exact_pct: number;
    action_pct: number;
    json_pct: number;
    safety_pct: number;
    p50_ms: number;
  }>;
}
