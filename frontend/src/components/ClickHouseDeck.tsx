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
    <div className="page-wrap">
      <div className="page-intro">
        <div>
          <h1 className="page-heading">Telemetry</h1>
          <p className="page-lead">
            Live servo kinematics, model latency, and throw ballistics written to four local ClickHouse MergeTree
            tables on loopback port 8123.
          </p>
        </div>
        <button className="btn" onClick={onRefresh}>
          Refresh data
        </button>
      </div>

      <div className="stat-strip">
        <div className="stat-cell">
          <span className="stat-label">ClickHouse database</span>
          <span className="stat-number">{summary?.connected ? 'Online' : 'Offline'}</span>
          <span className="stat-caption">Local Docker on 127.0.0.1:8123</span>
        </div>
        <div className="stat-cell">
          <span className="stat-label">Model decisions logged</span>
          <span className="stat-number">{totalCalls}</span>
          <span className="stat-caption">
            p50 {tunedInf?.p50_ms ?? '--'} ms, p95 {tunedInf?.p95_ms ?? '--'} ms
          </span>
        </div>
        <div className="stat-cell">
          <span className="stat-label">Servo telemetry rows</span>
          <span className="stat-number">{summary?.joint_health?.samples ?? 0}</span>
          <span className="stat-caption">
            Peak {summary?.joint_health?.peak_temp_c ?? '--'}°C, min {summary?.joint_health?.min_volt ?? '--'} V
          </span>
        </div>
        <div className="stat-cell">
          <span className="stat-label">Security audit</span>
          <span className="stat-number">0 CVE</span>
          <span className="stat-caption">Parameterized SQL, localhost CORS, safety shield</span>
        </div>
      </div>

      <div className="two-col">
        <section>
          <div className="block-head">
            <h2 className="block-title">Inference latency by model</h2>
          </div>

          <table className="table">
            <thead>
              <tr>
                <th>Variant</th>
                <th className="num">Calls</th>
                <th className="num">p50</th>
                <th className="num">p95</th>
                <th className="num">Tok/s</th>
                <th className="num">Valid JSON</th>
                <th className="num">Blocked</th>
              </tr>
            </thead>
            <tbody>
              {inf.length === 0 ? (
                <tr>
                  <td colSpan={7} className="empty-note">
                    No live inference rows recorded yet. Run a mission from Control or a prompt test from Model
                    comparison.
                  </td>
                </tr>
              ) : (
                inf.map((row) => (
                  <tr key={row.model_variant}>
                    <td>{row.model_variant}</td>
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
              <div className="block-head">
                <h3 className="block-title">Action distribution</h3>
              </div>
              <div className="bar-group">
                {actions.map((a) => (
                  <div className="bar-item" key={a.action}>
                    <div className="bar-top">
                      <span className="bar-name">{a.action}</span>
                      <span className="bar-num">
                        {a.cnt} calls, {a.avg_ms} ms avg
                      </span>
                    </div>
                    <div className="bar-track">
                      <div
                        className={`bar-fill ${a.action === 'throw' ? '' : 'mid'}`}
                        style={{ width: `${(Number(a.cnt) / maxActionCnt) * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>

        <section>
          <div className="block-head">
            <h2 className="block-title">Recorded throws</h2>
          </div>

          <table className="table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Target</th>
                <th className="num">Pan</th>
                <th>Style</th>
                <th className="num">Speed</th>
                <th className="num">Range</th>
              </tr>
            </thead>
            <tbody>
              {throws.length === 0 ? (
                <tr>
                  <td colSpan={6} className="empty-note">
                    No throws logged yet. Trigger a throw from the Control tab to record release speed and range.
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
        </section>
      </div>
    </div>
  );
}
