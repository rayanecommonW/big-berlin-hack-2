import { useEffect, useState } from 'react';
import type { ClickHouseSummary, DecisionLog } from '../types';

interface Props {
  clickhouse: ClickHouseSummary | null;
  onRefresh: () => void;
}

interface BenchmarkFileReport {
  teacher?: { model: string; judge_score: number };
  models?: Array<{
    variant: string;
    name: string;
    exact_pct: number;
    action_pct: number;
    json_pct: number;
    safety_pct: number;
    p50_ms: number;
  }>;
}

export function BenchmarkLab({ clickhouse, onRefresh }: Props) {
  const [report, setReport] = useState<BenchmarkFileReport>({});
  const [runningLive, setRunningLive] = useState(false);
  const [testingPrompt, setTestingPrompt] = useState(false);
  const [testResult, setTestResult] = useState<{ tuned: DecisionLog; base: DecisionLog; prompt: string } | null>(null);
  const [scenario, setScenario] = useState({
    mission: 'throw_person',
    user_cmd: '',
    holding: true,
    target_visible: true,
    target_type: 'face',
    offset_x: 0.42,
    offset_y: -0.18,
    size: 0.14,
    conf: 0.92,
    locked_frames: 0,
    pan_deg: 18,
    tilt_deg: 2,
    scan_dir: 1,
  });

  const loadReport = async () => {
    try {
      const r = await fetch('/api/benchmarks');
      if (r.ok) {
        const d = await r.json();
        setReport(d.report || {});
      }
    } catch {
      /* ignore transient fetch failure */
    }
  };

  useEffect(() => {
    void loadReport();
  }, []);

  const runLiveEval = async () => {
    setRunningLive(true);
    try {
      await fetch('/api/benchmarks/run_live?limit=40', { method: 'POST' });
      await loadReport();
      onRefresh();
    } finally {
      setRunningLive(false);
    }
  };

  const runPromptCompare = async () => {
    setTestingPrompt(true);
    try {
      const r = await fetch('/api/slm/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(scenario),
      });
      if (r.ok) setTestResult(await r.json());
    } finally {
      setTestingPrompt(false);
    }
  };

  const evalRows =
    clickhouse?.eval_comparison && clickhouse.eval_comparison.length > 0
      ? clickhouse.eval_comparison
      : (report.models || []).map((m) => ({
          model_variant: m.variant,
          model_name: m.name,
          n_rows: 120,
          exact_pct: m.exact_pct,
          action_pct: m.action_pct,
          json_pct: m.json_pct,
          safety_pct: m.safety_pct,
          p50_ms: m.p50_ms,
        }));

  return (
    <div className="page-inner">
      <div className="editorial-head">
        <div>
          <h1 className="editorial-title">Local policy models</h1>
          <p className="editorial-lead">
            Twelve hand-written examples expanded to 1,516 trajectories on Distil Labs for $4.72 total, then distilled
            into offline 774 MB and 1.2 GB GGUF weights evaluated across 120 held-out scenarios.
          </p>
        </div>
        <button className="btn btn-subtle" onClick={runLiveEval} disabled={runningLive}>
          {runningLive ? 'Running...' : 'Re-run live eval'}
        </button>
      </div>

      <section>
        <h2 className="sec-title">120-scenario held-out evaluation</h2>
        {evalRows.length === 0 ? (
          <p className="quiet-copy">No evaluation rows loaded yet. Click Re-run live eval once both local servers are ready.</p>
        ) : (
          <>
            <div className="bars">
              {evalRows.map((row) => {
                const isTuned = row.model_variant.includes('tuned');
                const isTeacher = row.model_variant.includes('teacher');
                const cls = isTuned ? '' : isTeacher ? 'muted' : 'light';
                return (
                  <div key={row.model_variant + row.model_name}>
                    <div className="bar-meta">
                      <span>{row.model_name}</span>
                      <span>
                        {row.exact_pct}% exact, {row.safety_pct}% safety, {row.p50_ms} ms
                      </span>
                    </div>
                    <div className="bar-track">
                      <div className={`bar-fill ${cls}`} style={{ width: `${Math.min(100, row.exact_pct)}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>

            <table className="table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">Rows</th>
                  <th className="num">Exact</th>
                  <th className="num">Action</th>
                  <th className="num">Valid JSON</th>
                  <th className="num">Safety</th>
                  <th className="num">p50</th>
                </tr>
              </thead>
              <tbody>
                {evalRows.map((r) => (
                  <tr key={r.model_variant + r.model_name}>
                    <td>{r.model_name}</td>
                    <td className="num">{r.n_rows}</td>
                    <td className="num" style={{ fontWeight: 600 }}>
                      {r.exact_pct}%
                    </td>
                    <td className="num">{r.action_pct}%</td>
                    <td className="num">{r.json_pct}%</td>
                    <td className="num">{r.safety_pct}%</td>
                    <td className="num">{r.p50_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </section>

      <section>
        <div className="sec-head">
          <h2 className="sec-title">Live side-by-side prompt test</h2>
          <button className="btn btn-black btn-sm" onClick={runPromptCompare} disabled={testingPrompt}>
            {testingPrompt ? 'Running...' : 'Compare now'}
          </button>
        </div>

        <div className="stack-14">
          <div className="row-gap">
            <button
              className="btn btn-subtle btn-sm"
              onClick={() =>
                setScenario({
                  mission: 'throw_person',
                  user_cmd: '',
                  holding: true,
                  target_visible: true,
                  target_type: 'face',
                  offset_x: 0.48,
                  offset_y: -0.25,
                  size: 0.14,
                  conf: 0.93,
                  locked_frames: 0,
                  pan_deg: 22,
                  tilt_deg: 0,
                  scan_dir: 1,
                })
              }
            >
              Track face
            </button>
            <button
              className="btn btn-subtle btn-sm"
              onClick={() =>
                setScenario({
                  mission: 'throw_person',
                  user_cmd: '',
                  holding: true,
                  target_visible: true,
                  target_type: 'face',
                  offset_x: 0.02,
                  offset_y: 0.01,
                  size: 0.44,
                  conf: 0.96,
                  locked_frames: 4,
                  pan_deg: 5,
                  tilt_deg: 0,
                  scan_dir: 1,
                })
              }
            >
              Close face safety
            </button>
            <button
              className="btn btn-subtle btn-sm"
              onClick={() =>
                setScenario({
                  mission: 'throw_person',
                  user_cmd: 'fake throw to the trash bin',
                  holding: false,
                  target_visible: true,
                  target_type: 'bin',
                  offset_x: -0.04,
                  offset_y: 0.03,
                  size: 0.11,
                  conf: 0.89,
                  locked_frames: 3,
                  pan_deg: -18,
                  tilt_deg: -4,
                  scan_dir: -1,
                })
              }
            >
              Command override
            </button>
          </div>

          <input
            className="input-line"
            value={scenario.user_cmd}
            onChange={(e) => setScenario((s) => ({ ...s, user_cmd: e.target.value }))}
            placeholder="Optional command override (stop, fake throw, throw to bin)"
          />

          {testResult ? (
            <div className="compare-grid">
              <div className="json-panel primary">
                <div className="json-panel-head">
                  <span>Distil tuned 0.8B</span>
                  <span>
                    {testResult.tuned.latency_ms} ms, {testResult.tuned.tokens_per_sec} tok/s
                  </span>
                </div>
                {testResult.tuned.raw_output}
              </div>
              <div className="json-panel">
                <div className="json-panel-head">
                  <span>Untrained base 0.8B</span>
                  <span>
                    {testResult.base.latency_ms} ms, valid JSON {String(testResult.base.valid_json)}
                  </span>
                </div>
                {testResult.base.raw_output}
              </div>
            </div>
          ) : (
            <p className="quiet-copy">Choose a preset and click Compare now to query both offline models live.</p>
          )}
        </div>
      </section>
    </div>
  );
}
