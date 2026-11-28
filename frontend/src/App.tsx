import { useCallback, useEffect, useState } from 'react';
import { ArmTwin3D } from './components/ArmTwin3D';
import { BenchmarkLab } from './components/BenchmarkLab';
import { ClickHouseDeck } from './components/ClickHouseDeck';
import { HistoryVault } from './components/HistoryVault';
import type { ClickHouseSummary, DecisionLog, HistoryRun, RobotSnapshot, SystemEvent } from './types';
import { voiceClient, type VoiceClientState } from './voice/voiceClient';

type Tab = 'studio' | 'history' | 'benchmarks' | 'clickhouse';

async function postJson(url: string, body?: object) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : '{}',
  });
  return r.json();
}

export function App() {
  const [tab, setTab] = useState<Tab>('studio');
  const [drawerOpen, setDrawerOpen] = useState(() => window.innerWidth > 980);
  const [camExpanded, setCamExpanded] = useState(false);
  const [urdfUrl, setUrdfUrl] = useState('/assets/arm/vektor_arm.urdf');
  const [snapshot, setSnapshot] = useState<RobotSnapshot | null>(null);
  const [decisions, setDecisions] = useState<DecisionLog[]>([]);
  const [events, setEvents] = useState<SystemEvent[]>([]);
  const [planPath, setPlanPath] = useState<number[][]>([]);
  const [wsOnline, setWsOnline] = useState(false);
  const [clickhouse, setClickhouse] = useState<ClickHouseSummary | null>(null);
  const [historyRuns, setHistoryRuns] = useState<HistoryRun[]>([]);
  const [voiceState, setVoiceState] = useState<VoiceClientState>({
    listening: false,
    capturing: false,
    transcribing: false,
    locked: false,
    level: 0,
    heard: '',
    actionSummary: '',
    inferMs: null,
    error: null,
  });
  const [cmdInput, setCmdInput] = useState('');
  const [robotSpeech, setRobotSpeech] = useState('');
  const [ttsVoice, setTtsVoice] = useState('am_puck');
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

  const refreshHistory = useCallback(async () => {
    try {
      const r = await fetch('/api/history');
      if (r.ok) {
        const d = await r.json();
        if (Array.isArray(d.runs)) setHistoryRuns(d.runs as HistoryRun[]);
      }
    } catch {
      /* ignore transient fetch failure */
    }
  }, []);

  useEffect(() => voiceClient.subscribe(setVoiceState), []);

  useEffect(() => {
    const serverLocked = Boolean(snapshot?.autonomous?.voice_locked);
    voiceClient.setLocked(serverLocked);
  }, [snapshot?.autonomous?.voice_locked]);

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
            if (Array.isArray(msg.events)) setEvents(msg.events.slice(-30).reverse());
            if (Array.isArray(msg.decisions)) setDecisions(msg.decisions.slice(-30).reverse());
          } else if (msg.type === 'state') {
            setSnapshot(msg as RobotSnapshot);
          } else if (msg.type === 'event') {
            if (msg.kind === 'plan') {
              setPlanPath(Array.isArray(msg.path) ? msg.path : []);
            } else if (msg.kind === 'decision') {
              setDecisions((prev) => [msg as unknown as DecisionLog, ...prev].slice(0, 30));
            } else {
              if (msg.kind === 'history_updated' || msg.kind === 'mission_start' || msg.kind === 'mission_end') {
                void refreshHistory();
              }
              if (msg.kind === 'speech' && typeof msg.text === 'string') {
                const durMs = Math.max(1200, Math.round((Number(msg.duration_s) || 1.2) * 1000) + 550);
                voiceClient.deafen(durMs);
                setRobotSpeech(msg.text);
                window.setTimeout(() => {
                  setRobotSpeech((cur) => (cur === msg.text ? '' : cur));
                }, Math.max(2600, durMs + 800));
              }
              setEvents((prev) => [msg as SystemEvent, ...prev].slice(0, 30));
            }
          }
        } catch {
          /* ignore malformed websocket frame */
        }
      };
    };

    connect();
    void refreshClickHouse();
    void refreshHistory();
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
  }, [refreshClickHouse, refreshHistory]);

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

  const switchViewDirection = async (rear: boolean) => {
    setRearMode(rear);
    await postJson('/api/arm/scan_pose', { pan_deg: manualPan, tilt_deg: manualTilt, rear });
  };

  const targetDepth = t3d?.depth_m ?? vis?.pinhole_depth_m ?? null;
  const showVisTarget = Boolean(vis?.visible && (vis?.conf ?? 0) >= 0.5);

  return (
    <div className="frame">
      <header className="bar">
        <div className="mark">
          <span className="mark-dot" />
          Vektor
        </div>

        <nav className="tabs" aria-label="Views">
          <button className={`tab ${tab === 'studio' ? 'active' : ''}`} onClick={() => setTab('studio')}>
            Studio
          </button>
          <button className={`tab ${tab === 'history' ? 'active' : ''}`} onClick={() => setTab('history')}>
            History
            {auto?.recording ? (
              <span className="tab-count">REC</span>
            ) : historyRuns.length > 0 ? (
              <span className="tab-count">{historyRuns.length}</span>
            ) : null}
          </button>
          <button
            className={`tab ${tab === 'benchmarks' ? 'active' : ''}`}
            onClick={() => setTab('benchmarks')}
          >
            Benchmarks
          </button>
          <button
            className={`tab ${tab === 'clickhouse' ? 'active' : ''}`}
            onClick={() => setTab('clickhouse')}
          >
            ClickHouse &amp; Security
          </button>
        </nav>

        <div className="bar-right">
          {auto?.recording && (
            <span className="rec-badge" title="Recording video and screenshots to History">
              <span className="rec-dot" />
              REC
            </span>
          )}
          <span className="live-pill">
            <span className={`live-dot ${wsOnline && snapshot?.connected ? 'on' : ''}`} />
            {snapshot?.mode === 'real' ? '100% local arm' : 'Simulation'}
          </span>
          <button
            className="btn btn-black btn-sm btn-pill"
            onClick={() => void postJson('/api/stop')}
            title="Stop arm immediately (Esc)"
          >
            Stop (Esc)
          </button>
        </div>
      </header>

      {tab === 'studio' ? (
        <main className="studio">
          <section className="stage" aria-label="3D robot stage">
            <ArmTwin3D snapshot={snapshot} urdfUrl={urdfUrl} planPath={planPath} />

            {/* Pull-out left command drawer with visible handle */}
            <aside className={`side-drawer ${drawerOpen ? '' : 'closed'}`} aria-label="Commands panel">
              <button
                className="drawer-handle"
                onClick={() => setDrawerOpen((o) => !o)}
                title={drawerOpen ? 'Slide panel away' : 'Pull out commands panel'}
                aria-label={drawerOpen ? 'Close commands panel' : 'Open commands panel'}
              >
                {drawerOpen ? '‹' : '›'}
              </button>

              <div className="drawer-scroll">
                <div className="drawer-section">
                  <div className="drawer-heading">
                    <span>Commands</span>
                    <span className="drawer-hint">{auto?.running ? auto.mission : 'ready'}</span>
                  </div>

                  <button
                    className="btn btn-black btn-full"
                    onClick={() => void launchMission('throw_person', 'high en cloche', false, true)}
                  >
                    Pick up paper and throw
                  </button>

                  <div className="grid-2">
                    <button
                      className="btn btn-soft btn-sm"
                      onClick={() => void launchMission('throw_person', 'high en cloche', true, false)}
                    >
                      Find face &amp; throw
                    </button>
                    <button
                      className="btn btn-soft btn-sm"
                      onClick={() => void launchMission('track_only', '', true, false)}
                    >
                      Track face in 3D
                    </button>
                    <button
                      className="btn btn-soft btn-sm"
                      onClick={() => void launchMission('throw_bin', '', true, false)}
                    >
                      Throw to bin
                    </button>
                    <button
                      className="btn btn-soft btn-sm"
                      onClick={() => void postJson('/api/arm/grab_paper')}
                    >
                      Pick up paper
                    </button>
                  </div>

                  <button
                    className="btn btn-soft btn-sm btn-full"
                    onClick={() => void postJson('/api/arm/triangulate')}
                  >
                    Measure 2-POV stereo depth
                  </button>

                  {auto?.running && (
                    <button
                      className="btn btn-black btn-sm btn-full"
                      onClick={() => void postJson('/api/mission/stop')}
                    >
                      Stop active mission
                    </button>
                  )}
                </div>

                <div className="drawer-section">
                  <div className="drawer-heading">
                    <span>Direction &amp; local brain</span>
                  </div>

                  <div className="seg">
                    <button
                      className={`seg-btn ${rearMode ? 'active' : ''}`}
                      onClick={() => void switchViewDirection(true)}
                    >
                      Behind table
                    </button>
                    <button
                      className={`seg-btn ${!rearMode ? 'active' : ''}`}
                      onClick={() => void switchViewDirection(false)}
                    >
                      Front
                    </button>
                  </div>

                  <div className="seg">
                    <button
                      className={`seg-btn ${auto?.slm_variant !== 'base_model' ? 'active' : ''}`}
                      onClick={() => void postJson('/api/slm/variant', { variant: 'distil_tuned' })}
                    >
                      Distil 0.8B
                    </button>
                    <button
                      className={`seg-btn ${auto?.slm_variant === 'base_model' ? 'active' : ''}`}
                      onClick={() => void postJson('/api/slm/variant', { variant: 'base_model' })}
                    >
                      Base 0.8B
                    </button>
                  </div>

                  <div className="drawer-heading" style={{ marginTop: 4 }}>
                    <span>Local Kokoro voice</span>
                    <button
                      className="btn-link"
                      onClick={() => void postJson('/api/voice/config', { muted: !auto?.voice_muted })}
                    >
                      {auto?.voice_muted ? 'Muted (unmute)' : 'Sound on'}
                    </button>
                  </div>
                  <div className="row-gap">
                    <select
                      className="select-box"
                      value={auto?.tts_voice || ttsVoice}
                      onChange={(e) => {
                        const v = e.target.value;
                        setTtsVoice(v);
                        void postJson('/api/voice/config', {
                          voice: v,
                          sample_text: "Alright, bet, I'm gonna throw it, man. Kobe!",
                        });
                      }}
                    >
                      <option value="am_puck">Puck (playful)</option>
                      <option value="am_fenrir">Fenrir (bold)</option>
                      <option value="am_michael">Michael (smooth)</option>
                      <option value="af_heart">Heart (warm)</option>
                    </select>
                    <button
                      className="btn btn-soft btn-sm"
                      onClick={() =>
                        void postJson('/api/voice/config', {
                          voice: auto?.tts_voice || ttsVoice,
                          muted: false,
                          sample_text: 'Get ready to catch. Kobe!',
                        })
                      }
                    >
                      Test
                    </button>
                  </div>
                </div>

                <div className="drawer-section">
                  <div className="drawer-heading">
                    <span>Manual arm &amp; rest</span>
                    <span className="drawer-hint">
                      {snapshot?.gripper.holding ? 'holding' : 'jaws open'}
                    </span>
                  </div>

                  <div className="grid-3">
                    <button
                      className="btn btn-soft btn-sm"
                      onClick={() =>
                        void postJson('/api/arm/scan_pose', { pan_deg: 0, tilt_deg: 0, rear: rearMode })
                      }
                    >
                      Scan
                    </button>
                    <button className="btn btn-soft btn-sm" onClick={() => void postJson('/api/arm/home')}>
                      Ready
                    </button>
                    <button
                      className="btn btn-soft btn-sm"
                      onClick={() => void postJson('/api/arm/pickup_ready')}
                    >
                      Load
                    </button>
                  </div>

                  <div className="grid-3">
                    <button
                      className="btn btn-soft btn-sm"
                      onClick={() => void postJson('/api/arm/gripper', { open: 1.0 })}
                    >
                      Open
                    </button>
                    <button className="btn btn-soft btn-sm" onClick={() => void postJson('/api/arm/grasp')}>
                      Grasp
                    </button>
                    <button
                      className={`btn btn-sm ${snapshot?.torque ? 'btn-black' : 'btn-soft'}`}
                      onClick={() => void postJson('/api/torque', { enable: !snapshot?.torque })}
                    >
                      {snapshot?.torque ? 'Torque on' : 'Torque off'}
                    </button>
                  </div>

                  <div className="grid-2">
                    <button
                      className="btn btn-soft btn-sm"
                      onClick={() =>
                        void postJson('/api/arm/rest', { release_after: true }).then(() =>
                          voiceClient.setLocked(false),
                        )
                      }
                    >
                      {voiceState.locked ? 'Park & reset voice' : 'Park & relax'}
                    </button>
                    <button
                      className="btn btn-soft btn-sm"
                      onClick={() => void postJson('/api/arm/rest/save')}
                    >
                      Save rest
                    </button>
                  </div>

                  <div>
                    <div className="feed-top">
                      <span>Pan</span>
                      <span>{manualPan}°</span>
                    </div>
                    <input
                      className="slider"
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
                    <div className="feed-top">
                      <span>Tilt</span>
                      <span>{manualTilt}°</span>
                    </div>
                    <input
                      className="slider"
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

                  <div className="row-gap">
                    <select
                      className="select-box"
                      value={throwStyle}
                      onChange={(e) =>
                        setThrowStyle(e.target.value as 'flat' | 'normal' | 'high' | 'fake')
                      }
                    >
                      <option value="high">High arc (225 ms)</option>
                      <option value="normal">Normal arc (255 ms)</option>
                      <option value="flat">Flat pass (280 ms)</option>
                      <option value="fake">Dry swing</option>
                    </select>
                    <button
                      className="btn btn-black btn-sm"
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

                <div className="drawer-section">
                  <div className="drawer-heading">
                    <span>8 Motors</span>
                    <span className="drawer-hint">
                      {snapshot?.health.min_volt ?? '--'}V, {snapshot?.health.max_temp_c ?? '--'}°C
                    </span>
                  </div>
                  <div className="joint-list">
                    {(snapshot?.joints ?? []).map((j) => {
                      const pct =
                        j.id === 8
                          ? Math.max(0, Math.min(100, j.q * 100))
                          : Math.max(
                              0,
                              Math.min(100, ((j.q - j.lower) / Math.max(0.01, j.upper - j.lower)) * 100),
                            );
                      return (
                        <div className="joint-row" key={j.id}>
                          <span>J{j.id}</span>
                          <div className="joint-track">
                            <div className="joint-fill" style={{ width: `${pct}%` }} />
                          </div>
                          <span style={{ textAlign: 'right' }}>
                            {j.id === 8
                              ? `${j.q_deg.toFixed(0)}%`
                              : `${j.q_deg >= 0 ? '+' : ''}${j.q_deg.toFixed(0)}°`}
                          </span>
                          <span style={{ textAlign: 'right', color: 'var(--muted)' }}>{j.temp}°</span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="drawer-section">
                  <div className="drawer-heading">
                    <span>Local AI choices</span>
                    <span className="drawer-hint">
                      {decisions[0] ? `${decisions[0].latency_ms} ms` : 'idle'}
                    </span>
                  </div>
                  {decisions.length === 0 ? (
                    <p className="quiet-copy" style={{ fontSize: 12.5 }}>
                      Hit a button above to watch the offline 0.8B brain think step by step.
                    </p>
                  ) : (
                    decisions.slice(0, 6).map((d, idx) => (
                      <div className="feed-item" key={`${d.t}-${idx}`}>
                        <div className="feed-top">
                          <span>{d.action}</span>
                          <span>{d.latency_ms} ms</span>
                        </div>
                        <div className="feed-sub">
                          pan {d.pan_delta_deg >= 0 ? `+${d.pan_delta_deg}` : d.pan_delta_deg}°, tilt{' '}
                          {d.tilt_delta_deg >= 0 ? `+${d.tilt_delta_deg}` : d.tilt_delta_deg}°, {d.throw_style}
                        </div>
                        {d.safety_blocked && <span className="shield-tag">Blocked by safety shield</span>}
                      </div>
                    ))
                  )}
                  {events.length > 0 && (
                    <div className="feed-sub" style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5 }}>
                      {events[0].kind}: {events[0].text || JSON.stringify(events[0]).slice(0, 64)}
                    </div>
                  )}
                </div>
              </div>
            </aside>

            {/* Floating Monochrome Wrist Camera */}
            <aside className={`cam-inset ${camExpanded ? 'expanded' : ''}`}>
              <div
                className="cam-view"
                onClick={() => setCamExpanded((e) => !e)}
                title={camExpanded ? 'Shrink camera' : 'Expand camera'}
              >
                <img key={camKey} src={`/api/camera/stream.mjpg?k=${camKey}`} alt="Wrist camera" />
              </div>
              <div className="cam-foot">
                <strong>
                  {showVisTarget && vis
                    ? `${vis.target_type} ${(vis.conf * 100).toFixed(0)}%${
                        targetDepth ? ` ${targetDepth.toFixed(2)}m` : ''
                      }`
                    : 'Scanning (>50% only)'}
                </strong>
                <span className="cam-right">
                  <span>{vis?.fps ?? 0} fps</span>
                  <button
                    className="btn-link"
                    onClick={() => void postJson('/api/history/snapshot').then(() => refreshHistory())}
                    title="Save screenshot to History"
                  >
                    Snap
                  </button>
                  <button className="btn-link" onClick={() => setCamKey((k) => k + 1)}>
                    Reload
                  </button>
                </span>
              </div>
            </aside>

            {/* Live local Whisper + Kokoro voice banner */}
            {(robotSpeech || voiceState.listening || voiceState.heard || voiceState.error) && (
              <div className="voice-toast" role="status">
                {robotSpeech ? (
                  <span>
                    Vektor: &ldquo;{robotSpeech}&rdquo;
                  </span>
                ) : voiceState.error ? (
                  <span>Mic: {voiceState.error}</span>
                ) : voiceState.transcribing ? (
                  <span>Whisper thinking locally...</span>
                ) : voiceState.capturing ? (
                  <span>Hearing you... keep talking</span>
                ) : voiceState.heard ? (
                  <>
                    <span>&ldquo;{voiceState.heard}&rdquo;</span>
                    {voiceState.actionSummary && (
                      <span className="voice-toast-muted">
                        -&gt; {voiceState.actionSummary}
                        {voiceState.inferMs ? ` (${Math.round(voiceState.inferMs)} ms)` : ''}
                      </span>
                    )}
                  </>
                ) : (
                  <span>
                    Listening locally (Whisper) <span className="voice-toast-muted">say &ldquo;hey throw it at me&rdquo;</span>
                  </span>
                )}
              </div>
            )}
          </section>

          {/* Bottom quick bar */}
          <footer className="dock">
            <div className="dock-left">
              {auto?.running ? (
                <button
                  className="btn btn-black btn-pill"
                  onClick={() => void postJson('/api/mission/stop')}
                >
                  Stop mission
                </button>
              ) : (
                <button
                  className="btn btn-black btn-pill"
                  onClick={() => void launchMission('throw_person', 'high en cloche', false, true)}
                >
                  Pick up and throw
                </button>
              )}

              <button
                className={`btn btn-pill voice-btn ${voiceState.listening ? 'btn-black' : 'btn-soft'}`}
                onClick={() => void voiceClient.toggle()}
                disabled={voiceState.locked}
                title={
                  voiceState.locked
                    ? 'Voice locked after throw — click Park to reset and listen again'
                    : "Listen locally with Whisper — say 'grab it and throw it' or 'shoot at me'"
                }
              >
                {voiceState.locked ? (
                  'Voice locked (click Park)'
                ) : voiceState.listening ? (
                  <>
                    <span className="voice-bars" aria-hidden="true">
                      <span style={{ height: `${Math.max(3, Math.round(4 + voiceState.level * 10))}px` }} />
                      <span style={{ height: `${Math.max(3, Math.round(6 + voiceState.level * 8))}px` }} />
                      <span style={{ height: `${Math.max(3, Math.round(3 + voiceState.level * 11))}px` }} />
                    </span>
                    {voiceState.transcribing ? 'Thinking...' : voiceState.capturing ? 'Hearing...' : 'Listening'}
                  </>
                ) : (
                  'Listen (Voice)'
                )}
              </button>

              <button
                className="btn btn-soft btn-pill"
                onClick={() =>
                  void postJson('/api/arm/rest', { release_after: true }).then(() => voiceClient.setLocked(false))
                }
              >
                {voiceState.locked ? 'Park & reset voice' : 'Park'}
              </button>
            </div>

            <form className="dock-cmd" onSubmit={sendCustomCommand}>
              <input
                className="input-pill"
                value={cmdInput}
                onChange={(e) => setCmdInput(e.target.value)}
                placeholder="Or type a command: high arc, fake throw, throw to bin"
              />
              <button className="btn btn-soft btn-sm btn-pill" type="submit">
                Send
              </button>
            </form>

            <div className="dock-right">
              <button className="btn btn-soft btn-sm btn-pill" onClick={() => setDrawerOpen((o) => !o)}>
                {drawerOpen ? 'Hide commands' : 'Commands'}
              </button>
            </div>
          </footer>
        </main>
      ) : (
        <main className="page">
          {tab === 'history' && (
            <HistoryVault
              runs={historyRuns}
              recording={Boolean(auto?.recording)}
              onRefresh={() => void refreshHistory()}
              onSnapNow={async () => {
                await postJson('/api/history/snapshot');
                await refreshHistory();
              }}
              onDelete={async (id) => {
                await fetch(`/api/history/${encodeURIComponent(id)}`, { method: 'DELETE' });
                await refreshHistory();
              }}
            />
          )}
          {tab === 'benchmarks' && (
            <BenchmarkLab clickhouse={clickhouse} onRefresh={() => void refreshClickHouse()} />
          )}
          {tab === 'clickhouse' && (
            <ClickHouseDeck summary={clickhouse} onRefresh={() => void refreshClickHouse()} />
          )}
        </main>
      )}
    </div>
  );
}
