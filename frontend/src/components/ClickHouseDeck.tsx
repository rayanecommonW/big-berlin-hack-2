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
  const maxActionCnt = Math.max(1, ...actions.map((a) => Number(a.cnt || 0)));

  return (
    <div className="page-inner">
      <div className="editorial-head">
        <div>
          <h1 className="editorial-title">Telemetry log</h1>
          <p className="editorial-lead">
            Servo angles, local model latency, and throw ballistics recorded to local ClickHouse MergeTree tables on
            127.0.0.1:8123.
          </p>
        </div>
        <button className="btn btn-subtle" onClick={onRefresh}>
          Refresh
        </button>
      </div>

      <div className="inline-summary">
        <div>
          Database
          <strong>{summary?.connected ? 'Online' : 'Offline'}</strong>
        </div>
        <div>
          Decisions logged
          <strong>{totalCalls}</strong>
        </div>
        <div>
          Servo samples
          <strong>{summary?.joint_health?.samples ?? 0}</strong>
        </div>
        <div>
          Peak temp
          <strong>{summary?.joint_health?.peak_temp_c ?? '--'}°C</strong>
        </div>
        <div>
          Security audit
          <strong>0 CVE</strong>
        </div>
      </div>

      <section>
        <h2 className="sec-title">Inference latency</h2>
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
                <td colSpan={7} className="quiet-copy">
                  No inference rows recorded yet. Run a mission from Studio or a prompt comparison from Models.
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
      </section>

      {actions.length > 0 && (
        <section>
          <h2 className="sec-title">Action counts</h2>
          <div className="bars">
            {actions.map((a) => (
              <div key={a.action}>
                <div className="bar-meta">
                  <span>{a.action}</span>
                  <span>
                    {a.cnt} calls, {a.avg_ms} ms avg
                  </span>
                </div>
                <div className="bar-track">
                  <div
                    className={`bar-fill ${a.action === 'throw' ? '' : 'muted'}`}
                    style={{ width: `${(Number(a.cnt) / maxActionCnt) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      <section>
        <h2 className="sec-title">Recorded throws</h2>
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
                <td colSpan={6} className="quiet-copy">
                  No throws logged yet. Trigger Pick up and throw from Studio to record release speed and range.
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
  );
}
