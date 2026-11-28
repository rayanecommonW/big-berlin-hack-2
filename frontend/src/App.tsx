import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Camera,
  Cpu,
  Crosshair,
  Database,
  Eye,
  Hand,
  Home,
  OctagonAlert,
  Play,
  Power,
  Radar,
  Scan,
  Send,
  Shield,
  Sliders,
  Square,
  Target,
} from 'lucide-react';
import { ArmTwin3D } from './components/ArmTwin3D';
import { BenchmarkLab } from './components/BenchmarkLab';
import { ClickHouseDeck } from './components/ClickHouseDeck';
import type { ClickHouseSummary, DecisionLog, RobotSnapshot, SystemEvent } from './types';

type Tab = 'deck' | 'distil' | 'clickhouse';

async function postJson(url: string, body?: object) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : '{}',
  });
  return r.json();
}

export function App() {
  const [tab, setTab] = useState<Tab>('deck');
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
  const [throwStyle, setThrowStyle] = useState<'flat' | 'normal' | 'high' | 'fake'>('normal');
  const [camKey, setCamKey] = useState(1);

  const refreshClickHouse = useCallback(async () => {
    try {
      const r = await fetch('/api/analytics/clickhouse');
      if (r.ok) setClickhouse(await r.json());
    } catch {
      /* ignore */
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
          /* ignore malformed frame */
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

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-mark">VK</div>
          <div className="brand-title">
            <strong>VEKTOR</strong>
            <span>OFFLINE EDGE-DISTILLED 7-DoF AUTONOMOUS THROWER</span>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Workspace Views">
          <button className={`nav-tab ${tab === 'deck' ? 'active' : ''}`} onClick={() => setTab('deck')}>
            <Radar size={14} /> Command Deck
          </button>
          <button className={`nav-tab ${tab === 'distil' ? 'active' : ''}`} onClick={() => setTab('distil')}>
            <Cpu size={14} /> Distil Labs Lab
          </button>
          <button className={`nav-tab ${tab === 'clickhouse' ? 'active' : ''}`} onClick={() => setTab('clickhouse')}>
            <Database size={14} /> ClickHouse &amp; Security
          </button>
        </nav>

        <div className="topbar-right">
          <span className={`pill ${wsOnline && snapshot?.connected ? 'ok' : 'warn'}`}>
            <span className="dot" />
            {snapshot?.mode === 'real' ? 'ARM LIVE' : 'DIGITAL TWIN'}
          </span>
          <span className={`pill ${auto?.tuned_online ? 'cyan' : 'warn'}`}>
            <span className="dot" />
            {auto?.tuned_online ? 'SLM OFFLINE READY' : 'SLM LOADING'}
          </span>
          <span className={`pill ${auto?.clickhouse_online ? 'ok' : 'warn'}`}>
            <span className="dot" />
            CH
          </span>
          <button
            className="btn"
            style={{ padding: '6px 10px' }}
            onClick={() => void postJson('/api/torque', { enable: !snapshot?.torque })}
            title="Toggle servo torque"
          >
            <Power size={13} color={snapshot?.torque ? 'var(--accent-mint)' : 'var(--text-muted)'} />
            {snapshot?.torque ? 'Torque ON' : 'Torque OFF'}
          </button>
          <button className="estop-btn" onClick={() => void postJson('/api/stop')} title="Emergency Stop (Esc)">
            <OctagonAlert size={14} /> E-STOP
          </button>
        </div>
      </header>

      <main className="workspace">
        {tab === 'deck' && (
          <div className="deck-grid">
            {/* LEFT COLUMN: Mission Control + Gripper + Joint Health */}
            <div className="col-stack">
              <section className="card">
                <div className="card-head">
                  <div className="card-title">
                    <Target size={14} color="var(--accent-coral)" /> Autonomous Demo Missions
                  </div>
                  <span className={`pill ${auto?.running ? 'coral' : ''}`}>
                    {auto?.running ? auto.mission.toUpperCase() : 'STANDBY'}
                  </span>
                </div>
                <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {/* Target Direction Switcher: Behind Table (-Y) vs Across Table (+Y) */}
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                    <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>Target Zone:</span>
                    <div style={{ display: 'flex', gap: 4 }}>
                      <button
                        className={`btn ${rearMode ? 'btn-primary' : ''}`}
                        style={{ padding: '4px 8px', fontSize: 11 }}
                        onClick={() => void switchViewDirection(true)}
                      >
                        Behind Table (-Y)
                      </button>
                      <button
                        className={`btn ${!rearMode ? 'btn-cyan' : ''}`}
                        style={{ padding: '4px 8px', fontSize: 11 }}
                        onClick={() => void switchViewDirection(false)}
                      >
                        Front (+Y)
                      </button>
                    </div>
                  </div>

                  <div className="btn-grid-2">
                    <button
                      className="btn btn-coral"
                      onClick={() => void launchMission('throw_person', '', true, false)}
                    >
                      <Play size={13} /> Find Face &amp; Throw
                    </button>
                    <button
                      className="btn btn-primary"
                      onClick={() => void launchMission('throw_person', '', false, true)}
                    >
                      <Hand size={13} /> Grab Paper &amp; Throw
                    </button>
                    <button
                      className="btn btn-cyan"
                      onClick={() => void launchMission('track_only', '', true, false)}
                    >
                      <Radar size={13} /> Track &amp; Project 3D
                    </button>
                    <button
                      className="btn"
                      onClick={() => void launchMission('throw_bin', '', true, false)}
                    >
                      <Crosshair size={13} /> Aim &amp; Throw Bin
                    </button>
                  </div>

                  <div className="btn-grid-2">
                    <button
                      className="btn"
                      onClick={() => void postJson('/api/arm/triangulate')}
                      title="Shift wrist camera between 2 viewpoints to triangulate 3D face depth"
                    >
                      <Eye size={13} color="var(--accent-cyan)" /> 2-POV Stereo Depth
                    </button>
                    <button
                      className="btn"
                      onClick={() => void postJson('/api/arm/grab_paper')}
                      title="Scan desk for paper, grasp it, and return to rear view"
                    >
                      <Scan size={13} color="var(--accent-mint)" /> Grab Table Paper
                    </button>
                  </div>

                  {auto?.running && (
                    <button
                      className="btn"
                      style={{ borderColor: 'var(--accent-danger)', color: 'var(--accent-danger)' }}
                      onClick={() => void postJson('/api/mission/stop')}
                    >
                      <Square size={12} /> Halt Active Mission
                    </button>
                  )}

                  <form className="input-row" onSubmit={sendCustomCommand}>
                    <input
                      className="text-input"
                      value={cmdInput}
                      onChange={(e) => setCmdInput(e.target.value)}
                      placeholder="NL override: 'fake throw', 'throw to bin', 'look left'..."
                    />
                    <button className="btn btn-cyan" type="submit" title="Send command to local Distil Labs SLM">
                      <Send size={13} />
                    </button>
                  </form>

                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: 2 }}>
                    <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>Active Local Model:</span>
                    <div style={{ display: 'flex', gap: 4 }}>
                      <button
                        className={`btn ${auto?.slm_variant !== 'base_model' ? 'btn-primary' : ''}`}
                        style={{ padding: '4px 8px', fontSize: 11 }}
                        onClick={() => void switchVariant('distil_tuned')}
                      >
                        Distil Tuned
                      </button>
                      <button
                        className={`btn ${auto?.slm_variant === 'base_model' ? 'btn-coral' : ''}`}
                        style={{ padding: '4px 8px', fontSize: 11 }}
                        onClick={() => void switchVariant('base_model')}
                      >
                        Base Untrained
                      </button>
                    </div>
                  </div>
                </div>
              </section>

              <section className="card">
                <div className="card-head">
                  <div className="card-title">
                    <Sliders size={14} color="var(--accent-cyan)" /> Direct Arm &amp; Paper Controls
                  </div>
                  <span className={`pill ${snapshot?.gripper.holding ? 'ok' : ''}`}>
                    {snapshot?.gripper.holding ? 'PAPER LOADED' : 'JAWS EMPTY'}
                  </span>
                </div>
                <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  <div className="btn-grid-3">
                    <button
                      className="btn"
                      onClick={() => void postJson('/api/arm/scan_pose', { pan_deg: 0, tilt_deg: 0, rear: rearMode })}
                    >
                      <Radar size={12} /> {rearMode ? 'Rear Scan' : 'Front Scan'}
                    </button>
                    <button className="btn" onClick={() => void postJson('/api/arm/home')}>
                      <Home size={12} /> Ready Pose
                    </button>
                    <button className="btn" onClick={() => void postJson('/api/arm/pickup_ready')}>
                      <Hand size={12} /> Load Paper
                    </button>
                  </div>
                  <div className="btn-grid-3">
                    <button
                      className="btn btn-cyan"
                      onClick={() => void postJson('/api/arm/rest', { release_after: false })}
                      title="Gently fold arm into saved rest pose (holds softly)"
                    >
                      Park Rest
                    </button>
                    <button
                      className="btn"
                      onClick={() => void postJson('/api/arm/rest', { release_after: true })}
                      title="Gently fold arm to rest pose and release servo torque"
                    >
                      Park &amp; Relax
                    </button>
                    <button
                      className="btn"
                      onClick={() => void postJson('/api/arm/rest/save')}
                      title="Remember current arm pose as the safe physical rest position"
                    >
                      Save Rest
                    </button>
                  </div>
                  <div className="btn-grid-3">
                    <button className="btn" onClick={() => void postJson('/api/arm/gripper', { open: 1.0 })}>
                      Open Jaws
                    </button>
                    <button className="btn" onClick={() => void postJson('/api/arm/grasp')}>
                      Close / Grasp
                    </button>
                    <button
                      className={`btn ${snapshot?.gripper.holding ? 'btn-primary' : ''}`}
                      onClick={() => void postJson('/api/arm/paper_loaded', { holding: !snapshot?.gripper.holding })}
                    >
                      {snapshot?.gripper.holding ? 'Paper: YES' : 'Mark Loaded'}
                    </button>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginTop: 2 }}>
                    <label style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                      Pan ({manualPan}°)
                      <input
                        type="range"
                        min={-70}
                        max={70}
                        value={manualPan}
                        style={{ width: '100%' }}
                        onChange={(e) => setManualPan(Number(e.target.value))}
                        onMouseUp={() =>
                          void postJson('/api/arm/scan_pose', { pan_deg: manualPan, tilt_deg: manualTilt, rear: rearMode })
                        }
                      />
                    </label>
                    <label style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                      Tilt ({manualTilt}°)
                      <input
                        type="range"
                        min={-25}
                        max={25}
                        value={manualTilt}
                        style={{ width: '100%' }}
                        onChange={(e) => setManualTilt(Number(e.target.value))}
                        onMouseUp={() =>
                          void postJson('/api/arm/scan_pose', { pan_deg: manualPan, tilt_deg: manualTilt, rear: rearMode })
                        }
                      />
                    </label>
                  </div>

                  <div className="input-row">
                    <select
                      className="select-input"
                      value={throwStyle}
                      onChange={(e) => setThrowStyle(e.target.value as 'flat' | 'normal' | 'high' | 'fake')}
                    >
                      <option value="flat">Flat Pass (close)</option>
                      <option value="normal">Normal Arc (mid)</option>
                      <option value="high">High Lob (far)</option>
                      <option value="fake">Dry Practice Swing</option>
                    </select>
                    <button
                      className="btn btn-coral"
                      style={{ whiteSpace: 'nowrap' }}
                      onClick={() =>
                        void postJson('/api/arm/throw', {
                          pan_deg: manualPan,
                          style: throwStyle,
                          dry: throwStyle === 'fake',
                          behind: rearMode,
                        })
                      }
                    >
                      Throw {rearMode ? 'Rear' : 'Front'}
                    </button>
                  </div>
                </div>
              </section>

              <section className="card" style={{ flex: 1 }}>
                <div className="card-head">
                  <div className="card-title">
                    <Shield size={14} color="var(--accent-mint)" /> 8-Servo Bus Health
                  </div>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-secondary)' }}>
                    {snapshot?.health.min_volt ?? '—'}V &bull; {snapshot?.health.max_temp_c ?? '—'}°C
                  </span>
                </div>
                <div className="card-body">
                  <div className="joint-list">
                    {(snapshot?.joints ?? []).map((j) => {
                      const pct =
                        j.id === 8
                          ? Math.max(0, Math.min(100, j.q * 100))
                          : Math.max(0, Math.min(100, ((j.q - j.lower) / Math.max(0.01, j.upper - j.lower)) * 100));
                      return (
                        <div className="joint-row" key={j.id}>
                          <span style={{ color: 'var(--text-secondary)' }}>J{j.id}</span>
                          <div className="bar-track">
                            <div className="bar-fill" style={{ width: `${pct}%` }} />
                          </div>
                          <span style={{ textAlign: 'right' }}>
                            {j.id === 8 ? `${j.q_deg.toFixed(0)}%` : `${j.q_deg >= 0 ? '+' : ''}${j.q_deg.toFixed(0)}°`}
                          </span>
                          <span style={{ textAlign: 'right', color: j.temp > 50 ? 'var(--accent-danger)' : 'var(--text-muted)' }}>
                            {j.temp}°C
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </section>
            </div>

            {/* CENTER COLUMN: 3D Digital Twin with Live 3D Face + Stereo Rays + Ballistic Arc */}
            <section className="card">
              <div className="card-head">
                <div className="card-title">
                  <Activity size={14} color="var(--accent-mint)" /> 3D Kinematic Twin &amp; Multi-POV Target Space
                </div>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-secondary)' }}>
                  ACTIVITY: {(snapshot?.activity ?? 'idle').toUpperCase()}
                </span>
              </div>
              <div style={{ flex: 1, minHeight: 0 }}>
                <ArmTwin3D snapshot={snapshot} urdfUrl={urdfUrl} planPath={planPath} />
              </div>
            </section>

            {/* RIGHT COLUMN: Live Wrist Camera + Distil Labs Decision Stream */}
            <div className="col-stack">
              <section className="card">
                <div className="card-head">
                  <div className="card-title">
                    <Camera size={14} color="var(--accent-cyan)" /> Gripper Vision (Offline YuNet)
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    {vis?.flipped_180 && (
                      <span className="pill cyan" style={{ padding: '2px 7px', fontSize: 10 }}>
                        180° UPRIGHT
                      </span>
                    )}
                    <button
                      className="btn"
                      style={{ padding: '3px 8px', fontSize: 10 }}
                      onClick={() => setCamKey((k) => k + 1)}
                    >
                      Reload
                    </button>
                  </div>
                </div>
                <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  <div className="camera-frame-box">
                    <img key={camKey} src={`/api/camera/stream.mjpg?k=${camKey}`} alt="Live wrist camera stream" />
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: 11 }}>
                    <span style={{ color: vis?.visible ? 'var(--accent-mint)' : 'var(--text-muted)' }}>
                      {vis?.visible
                        ? `${vis.target_type.toUpperCase()} (${(vis.conf * 100).toFixed(0)}%) ${
                            t3d?.depth_m ? `• ${t3d.depth_m.toFixed(2)}m` : vis.pinhole_depth_m ? `• ~${vis.pinhole_depth_m.toFixed(2)}m` : ''
                          }`
                        : 'NO TARGET IN VIEW'}
                    </span>
                    <span style={{ color: 'var(--text-secondary)' }}>
                      LOCK {auto?.locked_frames ?? 0}/3 &bull; {vis?.fps ?? 0} FPS
                    </span>
                  </div>
                </div>
              </section>

              <section className="card" style={{ flex: 1 }}>
                <div className="card-head">
                  <div className="card-title">
                    <Cpu size={14} color="var(--accent-mint)" /> Local SLM Policy Stream
                  </div>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--accent-cyan)' }}>
                    {decisions[0] ? `${decisions[0].latency_ms}ms` : 'IDLE'}
                  </span>
                </div>
                <div className="card-body">
                  <div className="decision-feed">
                    {decisions.length === 0 ? (
                      <div className="mono-box">
                        Start any autonomous mission to stream real-time JSON commands from the on-device Distil Labs model.
                      </div>
                    ) : (
                      decisions.slice(0, 14).map((d, idx) => (
                        <div className="decision-item" key={`${d.t}-${idx}`}>
                          <div className="decision-top">
                            <span className={`action-tag ${d.action}`}>{d.action}</span>
                            <span style={{ color: 'var(--text-secondary)' }}>
                              {d.latency_ms}ms &bull; {d.model_variant === 'distil_tuned' ? 'DISTIL' : 'BASE'}
                            </span>
                          </div>
                          <div style={{ color: 'var(--text-primary)' }}>
                            dPan={d.pan_delta_deg >= 0 ? `+${d.pan_delta_deg}` : d.pan_delta_deg}° dTilt=
                            {d.tilt_delta_deg >= 0 ? `+${d.tilt_delta_deg}` : d.tilt_delta_deg}° style={d.throw_style}{' '}
                            status={d.status}
                          </div>
                          {d.safety_blocked && (
                            <div style={{ color: 'var(--accent-danger)', marginTop: 2 }}>SAFETY SHIELD INTERVENED</div>
                          )}
                        </div>
                      ))
                    )}
                  </div>
                  {events.length > 0 && (
                    <div style={{ marginTop: 10 }}>
                      <div className="kpi-label" style={{ marginBottom: 4 }}>
                        System Events
                      </div>
                      {events.slice(0, 4).map((ev) => (
                        <div
                          key={ev.id}
                          style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: 'var(--text-muted)', padding: '2px 0' }}
                        >
                          [{ev.kind}] {ev.text || JSON.stringify(ev).slice(0, 90)}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </section>
            </div>
          </div>
        )}

        {tab === 'distil' && <BenchmarkLab clickhouse={clickhouse} onRefresh={() => void refreshClickHouse()} />}
        {tab === 'clickhouse' && <ClickHouseDeck summary={clickhouse} onRefresh={() => void refreshClickHouse()} />}
      </main>
    </div>
  );
}
