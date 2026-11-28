CREATE DATABASE IF NOT EXISTS vektor;

CREATE TABLE IF NOT EXISTS vektor.inference_telemetry (
    ts DateTime64(3) DEFAULT now64(3),
    session_id String,
    model_name String,
    model_variant LowCardinality(String),
    latency_ms Float32,
    tokens_out UInt16,
    tokens_per_sec Float32,
    mission LowCardinality(String),
    user_cmd String,
    action LowCardinality(String),
    pan_delta_deg Int16,
    tilt_delta_deg Int16,
    throw_style LowCardinality(String),
    status LowCardinality(String),
    valid_json UInt8,
    safety_blocked UInt8,
    target_visible UInt8,
    target_type LowCardinality(String),
    offset_x Float32,
    offset_y Float32,
    target_size Float32,
    target_conf Float32
) ENGINE = MergeTree()
ORDER BY (ts, model_variant);

CREATE TABLE IF NOT EXISTS vektor.joint_telemetry (
    ts DateTime64(3) DEFAULT now64(3),
    session_id String,
    mode LowCardinality(String),
    j1 Float32,
    j2 Float32,
    j3 Float32,
    j4 Float32,
    j5 Float32,
    j6 Float32,
    j7 Float32,
    gripper_open Float32,
    ee_x Float32,
    ee_y Float32,
    ee_z Float32,
    max_temp_c UInt8,
    min_volt Float32,
    max_load Int16,
    activity LowCardinality(String)
) ENGINE = MergeTree()
ORDER BY (ts, session_id);

CREATE TABLE IF NOT EXISTS vektor.throw_events (
    ts DateTime64(3) DEFAULT now64(3),
    session_id String,
    target_type LowCardinality(String),
    pan_deg Float32,
    throw_style LowCardinality(String),
    release_at_s Float32,
    release_speed_mps Float32,
    release_elev_deg Float32,
    estimated_range_m Float32,
    dry_run UInt8,
    model_name String
) ENGINE = MergeTree()
ORDER BY (ts, session_id);

CREATE TABLE IF NOT EXISTS vektor.eval_benchmarks (
    ts DateTime64(3) DEFAULT now64(3),
    run_id String,
    model_name String,
    model_variant LowCardinality(String),
    row_index UInt32,
    expected_action LowCardinality(String),
    predicted_action LowCardinality(String),
    exact_match UInt8,
    action_match UInt8,
    json_valid UInt8,
    safety_ok UInt8,
    latency_ms Float32
) ENGINE = MergeTree()
ORDER BY (run_id, model_variant, row_index);
