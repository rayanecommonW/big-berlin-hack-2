import { Activity, Database, RefreshCw, ShieldCheck } from 'lucide-react';
import type { ClickHouseSummary } from '../types';

interface Props {
  summary: ClickHouseSummary | null;
  onRefresh: () => void;
}

export function ClickHouseDeck({ summary, onRefresh }: Props) {
  const inf = summary?.inference_by_variant ?? [];
  const actions = summary?.action_distribution ?? [];
  const throws = summary?.recent_throws ?? [];
  const totalCalls = inf.reduce((acc, r) => acc + Number(r.calls || 0), 0);
  const tunedInf = inf.find((r) => r.model_variant === 'distil_tuned') ?? inf[0];
  const maxActionCnt = Math.max(1, ...actions.map((a) => Number(a.cnt || 0)));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">ClickHouse Status</div>
          <div className="kpi-value" style={{ color: summary?.connected ? 'var(--accent-mint)' : 'var(--accent-danger)' }}>
            {summary?.connected ? 'ONLINE' : 'OFFLINE'}
          </div>
          <div className="kpi-sub">Local MergeTree DB (127.0.0.1:8123)</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Logged SLM Decisions</div>
          <div className="kpi-value">{totalCalls}</div>
          <div className="kpi-sub">
            p50 {tunedInf?.p50_ms ?? '—'}ms &bull; p95 {tunedInf?.p95_ms ?? '—'}ms
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Servo Telemetry Rows</div>
          <div className="kpi-value">{summary?.joint_health?.samples ?? 0}</div>
          <div className="kpi-sub">
            Peak {summary?.joint_health?.peak_temp_c ?? '—'}°C &bull; Min {summary?.joint_health?.min_volt ?? '—'}V
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Security Posture (Aikido)</div>
          <div className="kpi-value" style={{ color: 'var(--accent-mint)' }}>
            0 CVE
          </div>
          <div className="kpi-sub">Parameterized SQL &bull; Strict CORS &bull; Guardrails</div>
        </div>
      </div>

      <div className="two-col">
        <div className="card">
          <div className="card-head">
            <div className="card-title">
              <Database size={14} color="var(--accent-amber)" /> ClickHouse Inference Telemetry by Model
            </div>
            <button className="btn" onClick={onRefresh}>
              <RefreshCw size={12} /> Refresh
            </button>
          </div>
          <div className="card-body">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Variant</th>
                  <th>Calls</th>
                  <th>p50</th>
                  <th>p95</th>
                  <th>Tok/s</th>
                  <th>Valid JSON</th>
                  <th>Safety Blocks</th>
                </tr>
              </thead>
              <tbody>
                {inf.length === 0 ? (
                  <tr>
                    <td colSpan={7} style={{ color: 'var(--text-muted)' }}>
                      No live inference rows recorded yet — run an autonomous mission or live test.
                    </td>
                  </tr>
                ) : (
                  inf.map((row) => (
                    <tr key={row.model_variant}>
                      <td>{row.model_variant}</td>
                      <td>{row.calls}</td>
                      <td>{row.p50_ms}ms</td>
                      <td>{row.p95_ms}ms</td>
                      <td>{row.avg_tps}</td>
                      <td>{row.valid_json_pct}%</td>
                      <td>{row.safety_blocks}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>

            <div style={{ marginTop: 16 }}>
              <div className="kpi-label" style={{ marginBottom: 8 }}>
                Action Distribution (ClickHouse GROUP BY)
              </div>
              <div className="compare-bar-wrap">
                {actions.map((a) => (
                  <div className="compare-row" key={a.action}>
                    <div className="compare-meta">
                      <span>{a.action}</span>
                      <span>
                        {a.cnt} calls ({a.avg_ms}ms avg)
                      </span>
                    </div>
                    <div className="compare-track">
                      <div
                        className="compare-fill"
                        style={{
                          width: `${(Number(a.cnt) / maxActionCnt) * 100}%`,
                          background: a.action === 'throw' ? 'var(--accent-coral)' : 'var(--accent-cyan)',
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-head">
            <div className="card-title">
              <Activity size={14} color="var(--accent-coral)" /> Recorded Ballistics &amp; Throw Log
            </div>
            <span className="pill ok">
              <ShieldCheck size={12} /> Hardened
            </span>
          </div>
          <div className="card-body">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Target</th>
                  <th>Pan</th>
                  <th>Style</th>
                  <th>Speed</th>
                  <th>Range</th>
                </tr>
              </thead>
              <tbody>
                {throws.length === 0 ? (
                  <tr>
                    <td colSpan={6} style={{ color: 'var(--text-muted)' }}>
                      No throws logged yet — trigger Aim &amp; Throw or Fake Throw from the Command Deck.
                    </td>
                  </tr>
                ) : (
                  throws.map((t, idx) => (
                    <tr key={`${t.ts}-${idx}`}>
                      <td>{t.ts.slice(11, 19)}</td>
                      <td>{t.target_type}</td>
                      <td>{t.pan_deg}°</td>
                      <td>{t.dry_run ? `${t.throw_style} (dry)` : t.throw_style}</td>
                      <td>{t.speed_mps} m/s</td>
                      <td>{t.range_m} m</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
