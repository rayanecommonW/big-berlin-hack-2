import { useCallback, useEffect, useState } from 'react';
import { ArmTwin3D } from './components/ArmTwin3D';
import { BenchmarkLab } from './components/BenchmarkLab';
import { ClickHouseDeck } from './components/ClickHouseDeck';
import type { ClickHouseSummary, DecisionLog, RobotSnapshot, SystemEvent } from './types';

type Tab = 'control' | 'models' | 'telemetry';
type RailMode = 'autonomous' | 'manual';

async function postJson(url: string, body?: object) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : '{}',
  });
  return r.json();
}

function formatActivity(raw?: string): string {
  if (!raw || raw === 'idle') return 'Idle';
  return raw
    .split('_')
    .map((word, idx) => (idx === 0 ? word.charAt(0).toUpperCase() + word.slice(1) : word))
    .join(' ');
}

export function App() {
  const [tab, setTab] = useState<Tab>('control');
  const [railMode, setRailMode] = useState<RailMode>('autonomous');
  const [urdfUrl, setUrdfUrl] = useState('/assets/arm/vektor_arm.urdf');
  const [snapshot, setSnapshot] = useState<RobotSnapshot | null>(null);
  const [decisions, setDecisions] = useState<DecisionLog[]>([]);
  const [events, setEvents] = useState<SystemEvent[]>([]);
  const [planPath, setPlanPath] = useState<number[][]>([]);
  const [wsOnline, setWsOnline] = useState(false);
  const [clickhouse, setClickhouse] = useState<ClickHouseSummary | null>(null);
  const [cmdInput, setCmdInput] = useState('');
  const [manualPan, setManualPan] = useState(0);
  const [manualTilt, setManualTilt] = useState(0);
  const [rearMode, setRearMode] = useState(true);
  const [throwStyle, setThrowStyle] = useState<'flat' | 'normal' | 'high' | 'fake'>('high');
  const [camKey, setCamKey] = useState(1);

  const refreshClickHouse = useCallback(async () => {
    try {
      const r = await fetch('/api/analytics/clickhouse');
      if (r.ok) setClickhouse(await r.json());
    } catch {
      /* ignore transient fetch failure */
    }
  }, []);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let retryTimer: number | null = null;
    let alive = true;

    const connect = () => {
      if (!alive) return;
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      ws = new WebSocket(`${proto}://${location.host}/ws`);
      ws.onopen = () => setWsOnline(true);
      ws.onclose = () => {
        setWsOnline(false);
        if (alive) retryTimer = window.setTimeout(connect, 1200);
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'hello') {
            if (msg.urdf) setUrdfUrl(msg.urdf);
            if (Array.isArray(msg.events)) setEvents(msg.events.slice(-40).reverse());
            if (Array.isArray(msg.decisions)) setDecisions(msg.decisions.slice(-30).reverse());
          } else if (msg.type === 'state') {
            setSnapshot(msg as RobotSnapshot);
          } else if (msg.type === 'event') {
            if (msg.kind === 'plan') {
              setPlanPath(Array.isArray(msg.path) ? msg.path : []);
            } else if (msg.kind === 'decision') {
              setDecisions((prev) => [msg as unknown as DecisionLog, ...prev].slice(0, 40));
            } else {
              setEvents((prev) => [msg as SystemEvent, ...prev].slice(0, 40));
            }
          }
        } catch {
          /* ignore malformed websocket frame */
        }
      };
    };

    connect();
    void refreshClickHouse();
    const chTimer = window.setInterval(() => void refreshClickHouse(), 5000);

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        void postJson('/api/stop');
      }
    };
    window.addEventListener('keydown', onKeyDown);

    return () => {
      alive = false;
      window.removeEventListener('keydown', onKeyDown);
      window.clearInterval(chTimer);
      if (retryTimer) window.clearTimeout(retryTimer);
      ws?.close();
    };
  }, [refreshClickHouse]);

  const auto = snapshot?.autonomous;
  const vis = snapshot?.vision;
  const t3d = snapshot?.target_3d;

  const launchMission = async (
    mission: 'throw_person' | 'throw_bin' | 'track_only',
    userCmd = '',
    assumeHolding = true,
    grabFirst = false,
  ) => {
    await postJson('/api/mission/start', {
      mission,
      user_cmd: userCmd,
      assume_holding: assumeHolding,
      rear_mode: rearMode,
      grab_first: grabFirst,
    });
  };

  const sendCustomCommand = async (e: React.FormEvent) => {
    e.preventDefault();
    const text = cmdInput.trim();
    if (!text) return;
    setCmdInput('');
    await postJson('/api/mission/start', {
      mission: 'throw_person',
      user_cmd: text,
      assume_holding: true,
      rear_mode: rearMode,
    });
  };

  const switchVariant = async (variant: 'distil_tuned' | 'base_model') => {
    await postJson('/api/slm/variant', { variant });
  };

  const switchViewDirection = async (rear: boolean) => {
    setRearMode(rear);
    await postJson('/api/arm/scan_pose', { pan_deg: manualPan, tilt_deg: manualTilt, rear });
  };

  const targetDepth = t3d?.depth_m ?? vis?.pinhole_depth_m ?? null;

  return (
    <div className="shell">
      <header className="header">
        <div className="header-left">
          <div className="wordmark">Vektor</div>
          <nav className="nav" aria-label="Workspace views">
            <button
              className={`nav-link ${tab === 'control' ? 'active' : ''}`}
              onClick={() => setTab('control')}
            >
              Control
            </button>
            <button
              className={`nav-link ${tab === 'models' ? 'active' : ''}`}
              onClick={() => setTab('models')}
            >
              Model comparison
            </button>
            <button
              className={`nav-link ${tab === 'telemetry' ? 'active' : ''}`}
              onClick={() => setTab('telemetry')}
            >
              Telemetry
            </button>
          </nav>
        </div>

        <div className="header-right">
          <div className="status-group">
            <span className="status-item">
              <span className={`status-dot ${wsOnline && snapshot?.connected ? 'on' : ''}`} />
              {snapshot?.mode === 'real' ? 'Arm live' : 'Simulation'}
            </span>
            <span className="status-item">
              <span className={`status-dot ${auto?.tuned_online ? 'on' : ''}`} />
              {auto?.tuned_online ? 'Model ready' : 'Model loading'}
            </span>
            <span className="status-item">
              <span className={`status-dot ${auto?.clickhouse_online ? 'on' : ''}`} />
              ClickHouse
            </span>
          </div>

          <span className="header-divider" />

          <button
            className="btn btn-quiet"
            onClick={() => void postJson('/api/torque', { enable: !snapshot?.torque })}
          >
            {snapshot?.torque ? 'Torque on' : 'Torque off'}
          </button>

          <button
            className="btn btn-stop"
            onClick={() => void postJson('/api/stop')}
            title="Stop arm immediately (Esc)"
          >
            Stop <span className="kbd">Esc</span>
          </button>
        </div>
      </header>

      {tab === 'control' ? (
        <main className="main">
          <div className="deck">
            {/* Left rail: Missions and direct arm controls */}
            <aside className="rail rail-left">
              <section className="pane-section">
                <div className="pane-head">
                  <h2 className="pane-title">Control</h2>
                  <span className="pane-meta">
                    {auto?.running ? formatActivity(auto.mission) : formatActivity(snapshot?.activity)}
                  </span>
                </div>

                <div className="segment" role="tablist" aria-label="Control mode">
                  <button
                    className={`segment-btn ${railMode === 'autonomous' ? 'active' : ''}`}
                    onClick={() => setRailMode('autonomous')}
                  >
                    Autonomous
                  </button>
                  <button
                    className={`segment-btn ${railMode === 'manual' ? 'active' : ''}`}
                    onClick={() => setRailMode('manual')}
                  >
                    Manual
                  </button>
                </div>
              </section>

              {railMode === 'autonomous' ? (
                <>
                  <section className="pane-section">
                    <div className="stack-sm">
                      <button
                        className="btn btn-solid btn-full"
                        onClick={() => void launchMission('throw_person', 'high en cloche', false, true)}
                      >
                        Pick up paper and throw
                      </button>

                      <div className="grid-2">
                        <button
                          className="btn"
                          onClick={() => void launchMission('throw_person', 'high en cloche', true, false)}
                        >
                          Find face and throw
                        </button>
                        <button
                          className="btn"
                          onClick={() => void launchMission('track_only', '', true, false)}
                        >
                          Track in 3D
                        </button>
                        <button
                          className="btn"
                          onClick={() => void launchMission('throw_bin', '', true, false)}
                        >
                          Throw to bin
                        </button>
                        <button
                          className="btn"
                          onClick={() => void postJson('/api/arm/grab_paper')}
                        >
                          Pick up paper
                        </button>
                      </div>

                      <button
                        className="btn btn-full"
                        onClick={() => void postJson('/api/arm/triangulate')}
                      >
                        Measure stereo depth
                      </button>

                      {auto?.running && (
                        <button
                          className="btn btn-solid btn-full"
                          onClick={() => void postJson('/api/mission/stop')}
                        >
                          Stop active mission
                        </button>
                      )}
                    </div>
                  </section>

                  <section className="pane-section">
                    <div className="stack-md">
                      <div>
                        <span className="field-label">Target zone</span>
                        <div className="segment">
                          <button
                            className={`segment-btn ${rearMode ? 'active' : ''}`}
                            onClick={() => void switchViewDirection(true)}
                          >
                            Behind table
                          </button>
                          <button
                            className={`segment-btn ${!rearMode ? 'active' : ''}`}
                            onClick={() => void switchViewDirection(false)}
                          >
                            Front of table
                          </button>
                        </div>
                      </div>

                      <div>
                        <span className="field-label">Local policy model</span>
                        <div className="segment">
                          <button
                            className={`segment-btn ${auto?.slm_variant !== 'base_model' ? 'active' : ''}`}
                            onClick={() => void switchVariant('distil_tuned')}
                          >
                            Distil 0.8B
                          </button>
                          <button
                            className={`segment-btn ${auto?.slm_variant === 'base_model' ? 'active' : ''}`}
                            onClick={() => void switchVariant('base_model')}
                          >
                            Base 0.8B
                          </button>
                        </div>
                      </div>

                      <form onSubmit={sendCustomCommand}>
                        <label className="field-label" htmlFor="nl-cmd">
                          Natural language command
                        </label>
                        <div className="row-inline">
                          <input
                            id="nl-cmd"
                            className="field"
                            value={cmdInput}
                            onChange={(e) => setCmdInput(e.target.value)}
                            placeholder="high arc, fake throw, throw to bin"
                          />
                          <button className="btn btn-solid" type="submit">
                            Run
                          </button>
                        </div>
                      </form>
                    </div>
                  </section>
                </>
              ) : (
                <>
                  <section className="pane-section">
                    <div className="pane-head">
                      <h3 className="pane-title">Pose and gripper</h3>
                      <span className="pane-meta">
                        {snapshot?.gripper.holding ? 'Holding' : 'Open'}
                      </span>
                    </div>

                    <div className="stack-sm">
                      <div className="grid-3">
                        <button
                          className="btn"
                          onClick={() =>
                            void postJson('/api/arm/scan_pose', { pan_deg: 0, tilt_deg: 0, rear: rearMode })
                          }
                        >
                          {rearMode ? 'Rear' : 'Front'}
                        </button>
                        <button className="btn" onClick={() => void postJson('/api/arm/home')}>
                          Ready
                        </button>
                        <button className="btn" onClick={() => void postJson('/api/arm/pickup_ready')}>
                          Load
                        </button>
                      </div>

                      <div className="grid-3">
                        <button className="btn" onClick={() => void postJson('/api/arm/gripper', { open: 1.0 })}>
                          Open
                        </button>
                        <button className="btn" onClick={() => void postJson('/api/arm/grasp')}>
                          Grasp
                        </button>
                        <button
                          className={`btn ${snapshot?.gripper.holding ? 'btn-solid' : ''}`}
                          onClick={() =>
                            void postJson('/api/arm/paper_loaded', { holding: !snapshot?.gripper.holding })
                          }
                        >
                          {snapshot?.gripper.holding ? 'Loaded' : 'Empty'}
                        </button>
                      </div>
                    </div>
                  </section>

                  <section className="pane-section">
                    <div className="stack-md">
                      <div>
                        <div className="slider-head">
                          <span>Pan angle</span>
                          <span className="slider-val">{manualPan}°</span>
                        </div>
                        <input
                          className="range"
                          type="range"
                          min={-70}
                          max={70}
                          value={manualPan}
                          onChange={(e) => setManualPan(Number(e.target.value))}
                          onMouseUp={() =>
                            void postJson('/api/arm/scan_pose', {
                              pan_deg: manualPan,
                              tilt_deg: manualTilt,
                              rear: rearMode,
                            })
                          }
                        />
                      </div>

                      <div>
                        <div className="slider-head">
                          <span>Tilt angle</span>
                          <span className="slider-val">{manualTilt}°</span>
                        </div>
                        <input
                          className="range"
                          type="range"
                          min={-25}
                          max={25}
                          value={manualTilt}
                          onChange={(e) => setManualTilt(Number(e.target.value))}
                          onMouseUp={() =>
                            void postJson('/api/arm/scan_pose', {
                              pan_deg: manualPan,
                              tilt_deg: manualTilt,
                              rear: rearMode,
                            })
                          }
                        />
                      </div>

                      <div>
                        <label className="field-label" htmlFor="throw-style">
                          Manual throw
                        </label>
                        <div className="row-inline">
                          <select
                            id="throw-style"
                            className="select"
                            value={throwStyle}
                            onChange={(e) =>
                              setThrowStyle(e.target.value as 'flat' | 'normal' | 'high' | 'fake')
                            }
                          >
                            <option value="high">High arc (62 ms)</option>
                            <option value="normal">Normal arc (74 ms)</option>
                            <option value="flat">Flat pass (90 ms)</option>
                            <option value="fake">Dry swing</option>
                          </select>
                          <button
                            className="btn btn-solid"
                            onClick={() =>
                              void postJson('/api/arm/throw', {
                                pan_deg: manualPan,
                                style: throwStyle,
                                dry: throwStyle === 'fake',
                                behind: rearMode,
                              })
                            }
                          >
                            Throw
                          </button>
                        </div>
                      </div>
                    </div>
                  </section>
                </>
              )}

              <section className="pane-section">
                <div className="pane-head">
                  <h3 className="pane-title">Rest position</h3>
                  <span className="pane-meta">{snapshot?.folded_rest ? 'Parked' : 'Raised'}</span>
                </div>
                <div className="stack-sm">
                  <button
                    className="btn btn-full"
                    onClick={() => void postJson('/api/arm/rest', { release_after: true })}
                  >
                    Park and release torque
                  </button>
                  <div className="grid-2">
                    <button
                      className="btn btn-quiet"
                      onClick={() => void postJson('/api/arm/rest', { release_after: false })}
                    >
                      Park and hold
                    </button>
                    <button
                      className="btn btn-quiet"
                      onClick={() => void postJson('/api/arm/rest/save')}
                    >
                      Save current pose
                    </button>
                  </div>
                </div>
              </section>
            </aside>

            {/* Center: Full-height 3D kinematic stage */}
            <section className="stage-col" aria-label="3D kinematic arm twin">
              <ArmTwin3D snapshot={snapshot} urdfUrl={urdfUrl} planPath={planPath} />
            </section>

            {/* Right rail: Live camera, 8 joints, and local SLM decision stream */}
            <aside className="rail rail-right">
              <section className="pane-section">
                <div className="pane-head">
                  <h2 className="pane-title">Wrist camera</h2>
                  <button className="btn btn-quiet" onClick={() => setCamKey((k) => k + 1)}>
                    Reload
                  </button>
                </div>

                <div className="camera-frame">
                  <img
                    key={camKey}
                    src={`/api/camera/stream.mjpg?k=${camKey}`}
                    alt="Live wrist camera feed"
                  />
                </div>

                <div className="camera-caption">
                  <strong>
                    {vis?.visible
                      ? `${vis.target_type} ${(vis.conf * 100).toFixed(0)}%${
                          targetDepth ? ` at ${targetDepth.toFixed(2)} m` : ''
                        }`
                      : 'No target detected'}
                  </strong>
                  <span className="camera-stats">
                    Lock {auto?.locked_frames ?? 0}/3, {vis?.fps ?? 0} fps
                  </span>
                </div>
              </section>

              <section className="pane-section">
                <div className="pane-head">
                  <h2 className="pane-title">Servos</h2>
                  <span className="pane-meta">
                    {snapshot?.health.min_volt ?? '--'} V, {snapshot?.health.max_temp_c ?? '--'}°C
                  </span>
                </div>
                <div className="joint-list">
                  {(snapshot?.joints ?? []).map((j) => {
                    const pct =
                      j.id === 8
                        ? Math.max(0, Math.min(100, j.q * 100))
                        : Math.max(0, Math.min(100, ((j.q - j.lower) / Math.max(0.01, j.upper - j.lower)) * 100));
                    return (
                      <div className="joint-row" key={j.id}>
                        <span className="joint-id">J{j.id}</span>
                        <div className="joint-bar">
                          <div className="joint-fill" style={{ width: `${pct}%` }} />
                        </div>
                        <span className="joint-deg">
                          {j.id === 8
                            ? `${j.q_deg.toFixed(0)}%`
                            : `${j.q_deg >= 0 ? '+' : ''}${j.q_deg.toFixed(0)}°`}
                        </span>
                        <span className={`joint-temp ${j.temp > 50 ? 'hot' : ''}`}>{j.temp}°</span>
                      </div>
                    );
                  })}
                </div>
              </section>

              <section className="pane-section">
                <div className="pane-head">
                  <h2 className="pane-title">Policy decisions</h2>
                  <span className="pane-meta">
                    {decisions[0] ? `${decisions[0].latency_ms} ms` : 'Waiting'}
                  </span>
                </div>

                {decisions.length === 0 ? (
                  <p className="empty-note">
                    Start a mission on the left to watch local model decisions arrive here.
                  </p>
                ) : (
                  <div className="feed-list">
                    {decisions.slice(0, 10).map((d, idx) => (
                      <div className="feed-item" key={`${d.t}-${idx}`}>
                        <div className="feed-head">
                          <span className="feed-action">{d.action}</span>
                          <span className="feed-meta">
                            {d.latency_ms} ms, {d.model_variant === 'distil_tuned' ? 'distil' : 'base'}
                          </span>
                        </div>
                        <div className="feed-detail">
                          pan {d.pan_delta_deg >= 0 ? `+${d.pan_delta_deg}` : d.pan_delta_deg}°, tilt{' '}
                          {d.tilt_delta_deg >= 0 ? `+${d.tilt_delta_deg}` : d.tilt_delta_deg}°, style{' '}
                          {d.throw_style}
                        </div>
                        {d.safety_blocked && <span className="safety-note">Safety shield blocked throw</span>}
                      </div>
                    ))}
                  </div>
                )}

                {events.length > 0 && (
                  <div style={{ marginTop: 14, paddingTop: 12, borderTop: '1px solid var(--rule)' }}>
                    <div className="pane-head" style={{ marginBottom: 6 }}>
                      <span className="field-label" style={{ margin: 0 }}>
                        Recent events
                      </span>
                    </div>
                    {events.slice(0, 4).map((ev) => (
                      <div
                        key={ev.id}
                        style={{
                          fontFamily: 'var(--font-mono)',
                          fontSize: 11,
                          color: 'var(--ink-muted)',
                          padding: '2px 0',
                        }}
                      >
                        {ev.kind}: {ev.text || JSON.stringify(ev).slice(0, 80)}
                      </div>
                    ))}
                  </div>
                )}
              </section>
            </aside>
          </div>
        </main>
      ) : (
        <main className="main-scroll">
          {tab === 'models' && (
            <BenchmarkLab clickhouse={clickhouse} onRefresh={() => void refreshClickHouse()} />
          )}
          {tab === 'telemetry' && (
            <ClickHouseDeck summary={clickhouse} onRefresh={() => void refreshClickHouse()} />
          )}
        </main>
      )}
    </div>
  );
}
