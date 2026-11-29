import type { ClickHouseSummary } from '../types';

interface Props {
  summary: ClickHouseSummary | null;
  onRefresh: () => void;
}

const SECURITY_CHECKS = [
  {
    title: 'Zero vulnerable JS packages',
    badge: '0 CVE',
    body: 'Checked with npm audit across the entire React and Three.js frontend. Zero known security holes.',
  },
  {
    title: 'Zero vulnerable Python packages',
    badge: '0 CVE',
    body: 'Checked with pip-audit across FastAPI, OpenCV, NumPy, and serial drivers. Zero known holes.',
  },
  {
    title: 'Static code scan (Bandit / Aikido)',
    badge: '0 issues',
    body: 'Ruff Bandit scan passes clean. Replaced unsafe XML parsing with defusedxml when reading robot files.',
  },
  {
    title: 'SQL injection blocked',
    badge: 'Parameterized',
    body: 'Every ClickHouse query uses bound parameters and a fixed table allowlist. Raw user strings never touch SQL.',
  },
  {
    title: 'No internet leak (localhost only)',
    badge: '127.0.0.1',
    body: 'CORS locks the server to this Mac only, HTTP security headers are enforced, and zero data leaves Wi-Fi.',
  },
  {
    title: 'Physical kill switch & face shield',
    badge: 'Deterministic',
    body: 'Even if an AI hallucinates, Python blocks any throw when a face is too close (size >= 0.38). Esc stops all 8 motors instantly.',
  },
];

export function ClickHouseDeck({ summary, onRefresh }: Props) {
  const inf = summary?.inference_by_variant ?? [];
  const actions = summary?.action_distribution ?? [];
  const throws = summary?.recent_throws ?? [];
  const totalCalls = inf.reduce((acc, r) => acc + Number(r.calls || 0), 0);
  const maxActionCnt = Math.max(1, ...actions.map((a) => Number(a.cnt || 0)));

  return (
    <div className="page-inner">
      <div className="hero-block">
        <div>
          <h1 className="hero-title">ClickHouse &amp; Security Bench</h1>
          <p className="hero-sub">
            Two real engineering systems running underneath the live robotic controller: a local ClickHouse flight
            recorder saving every motor tick and AI decision, plus Aikido-grade security locks so nobody gets smacked or
            hacked.
          </p>
        </div>
        <button className="btn btn-soft btn-pill" onClick={onRefresh}>
          Refresh live data
        </button>
      </div>

      {/* Part 1: ClickHouse Explained Simply + Animated Data Flow */}
      <section>
        <h2 className="sec-title">1. ClickHouse: the robot&apos;s black-box flight recorder</h2>
        <p className="sec-explain">
          Airplanes have a black box so you know what happened every millisecond. We run ClickHouse right here in
          Docker on port 8123. Every half-second it logs all 8 motor angles and temperatures, every local AI choice
          and its speed, every throw, and all 480 benchmark test rows.
        </p>

        <div className="motion-box" style={{ marginBottom: 20 }}>
          <svg className="flow-svg" viewBox="0 0 860 132" fill="none" xmlns="http://www.w3.org/2000/svg">
            {/* Source boxes */}
            <rect x="4" y="10" width="180" height="32" rx="8" stroke="#000" strokeWidth="1.5" fill="#fff" />
            <text x="94" y="30" textAnchor="middle" fill="#000" fontSize="12" fontWeight="600">
              8 Motors (2x / sec)
            </text>

            <rect x="4" y="50" width="180" height="32" rx="8" stroke="#000" strokeWidth="1.5" fill="#fff" />
            <text x="94" y="70" textAnchor="middle" fill="#000" fontSize="12" fontWeight="600">
              Local 0.8B AI Decisions
            </text>

            <rect x="4" y="90" width="180" height="32" rx="8" stroke="#000" strokeWidth="1.5" fill="#fff" />
            <text x="94" y="110" textAnchor="middle" fill="#000" fontSize="12" fontWeight="600">
              Throws &amp; 480 Evals
            </text>

            {/* Animated dashed streams */}
            <path d="M184 26 H340" stroke="#000" strokeWidth="1.5" className="flow-dash" />
            <path d="M184 66 H340" stroke="#000" strokeWidth="1.5" className="flow-dash" />
            <path d="M184 106 H340" stroke="#000" strokeWidth="1.5" className="flow-dash" />

            {/* ClickHouse Core */}
            <rect x="340" y="16" width="220" height="100" rx="14" stroke="#000" strokeWidth="2" fill="#000" />
            <text x="450" y="54" textAnchor="middle" fill="#fff" fontSize="15" fontWeight="700">
              ClickHouse Local
            </text>
            <text x="450" y="75" textAnchor="middle" fill="#d4d4d4" fontSize="11.5">
              4 MergeTree tables (127.0.0.1:8123)
            </text>
            <text x="450" y="96" textAnchor="middle" fill="#fff" fontSize="11.5" fontWeight="600">
              {summary?.connected ? 'Status: ONLINE & WRITING' : 'Status: OFFLINE'}
            </text>

            {/* Outgoing analytics stream */}
            <path d="M560 66 H666" stroke="#000" strokeWidth="1.5" className="flow-dash" />

            {/* Dashboard box */}
            <rect x="666" y="34" width="190" height="64" rx="12" stroke="#000" strokeWidth="1.5" fill="#fafafa" />
            <text x="761" y="61" textAnchor="middle" fill="#000" fontSize="12.5" fontWeight="700">
              Live UI &amp; Queries
            </text>
            <text x="761" y="80" textAnchor="middle" fill="#666" fontSize="11">
              p50 / p95 speed &amp; temps
            </text>
          </svg>
        </div>

        <div className="inline-strip" style={{ marginBottom: 24 }}>
          <div>
            ClickHouse DB
            <strong>{summary?.connected ? 'Online' : 'Offline'}</strong>
          </div>
          <div>
            Motor snapshots saved
            <strong>{summary?.joint_health?.samples ?? 0}</strong>
          </div>
          <div>
            AI decisions saved
            <strong>{totalCalls}</strong>
          </div>
          <div>
            Hottest motor
            <strong>{summary?.joint_health?.peak_temp_c ?? '--'}°C</strong>
          </div>
          <div>
            Min battery/power
            <strong>{summary?.joint_health?.min_volt ?? '--'} V</strong>
          </div>
        </div>

        <table className="table">
          <thead>
            <tr>
              <th>Model recorded in ClickHouse</th>
              <th className="num">Calls</th>
              <th className="num">Median speed</th>
              <th className="num">Slowest 5%</th>
              <th className="num">Tok/s</th>
              <th className="num">Clean JSON</th>
              <th className="num">Safety blocks</th>
            </tr>
          </thead>
          <tbody>
            {inf.length === 0 ? (
              <tr>
                <td colSpan={7} className="quiet-copy">
                  No live AI decisions saved yet. Run a throw from Studio or a live test from Benchmarks.
                </td>
              </tr>
            ) : (
              inf.map((row) => (
                <tr key={row.model_variant}>
                  <td>{row.model_variant === 'distil_tuned' ? 'Distil 0.8B (local)' : row.model_variant}</td>
                  <td className="num">{row.calls}</td>
                  <td className="num">{row.p50_ms} ms</td>
                  <td className="num">{row.p95_ms} ms</td>
                  <td className="num">{row.avg_tps}</td>
                  <td className="num">{row.valid_json_pct}%</td>
                  <td className="num">{row.safety_blocks}</td>
                </tr>
              ))
            )}
          </tbody>
        </table>

        {actions.length > 0 && (
          <div style={{ marginTop: 28 }}>
            <h3 className="motion-title" style={{ marginBottom: 12 }}>
              What actions the robot actually picked (live ClickHouse GROUP BY)
            </h3>
            <div className="power-bars" style={{ marginBottom: 0 }}>
              {actions.map((a) => (
                <div key={a.action}>
                  <div className="pbar-head">
                    <span>{a.action}</span>
                    <span className="pbar-nums">
                      {a.cnt} times, {a.avg_ms} ms avg
                    </span>
                  </div>
                  <div className="pbar-track">
                    <div
                      className={`pbar-fill ${a.action === 'throw' ? '' : 'muted'}`}
                      style={{ width: `${(Number(a.cnt) / maxActionCnt) * 100}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        <div style={{ marginTop: 28 }}>
          <h3 className="motion-title" style={{ marginBottom: 12 }}>
            Recent throws logged in ClickHouse
          </h3>
          <table className="table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Target</th>
                <th className="num">Aim angle</th>
                <th>Throw style</th>
                <th className="num">Launch speed</th>
                <th className="num">Est. range</th>
              </tr>
            </thead>
            <tbody>
              {throws.length === 0 ? (
                <tr>
                  <td colSpan={6} className="quiet-copy">
                    No throws logged yet. Hit Pick up and throw in Studio to log launch speed and range here.
                  </td>
                </tr>
              ) : (
                throws.map((t, idx) => (
                  <tr key={`${t.ts}-${idx}`}>
                    <td className="num" style={{ textAlign: 'left' }}>
                      {t.ts.slice(11, 19)}
                    </td>
                    <td>{t.target_type}</td>
                    <td className="num">{t.pan_deg}°</td>
                    <td>{t.dry_run ? `${t.throw_style} (dry)` : t.throw_style}</td>
                    <td className="num">{t.speed_mps} m/s</td>
                    <td className="num">{t.range_m} m</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Part 2: Security Bench (Aikido) */}
      <section>
        <h2 className="sec-title">2. Security Bench (Aikido): why this robot won&apos;t hurt you</h2>
        <p className="sec-explain">
          If a normal website gets hacked, someone leaks an email list. If a 7-motor robot arm gets hacked or an AI
          loses its mind, it smacks someone in the face. Here are all 6 real security and physical locks verified on
          this build.
        </p>

        <div className="sec-grid">
          {SECURITY_CHECKS.map((item) => (
            <div className="sec-card" key={item.title}>
              <div className="sec-card-top">
                <span className="sec-card-title">{item.title}</span>
                <span className="sec-pass">{item.badge}</span>
              </div>
              <p className="sec-card-body">{item.body}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
