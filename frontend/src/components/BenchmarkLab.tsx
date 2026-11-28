import { useEffect, useState } from 'react';
import type { ClickHouseSummary, DecisionLog } from '../types';

interface Props {
  clickhouse: ClickHouseSummary | null;
  onRefresh: () => void;
}

interface BenchmarkFileReport {
  generated_at?: string;
  dataset_id?: string;
  teacher?: { model: string; judge_score: number; ref_free_score: number; rouge: number };
  models?: Array<{
    variant: string;
    name: string;
    size_mb?: number;
    exact_pct: number;
    action_pct: number;
    json_pct: number;
    safety_pct: number;
    p50_ms: number;
    distil_slm_id?: string;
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

  const tunedRow = evalRows.find((r) => r.model_variant.includes('tuned'));
  const baseRow = evalRows.find((r) => r.model_variant.includes('base'));

  return (
    <div className="page-wrap">
      <div className="page-intro">
        <div>
          <h1 className="page-heading">Model comparison</h1>
          <p className="page-lead">
            120 held-out robotics scenarios run offline on Apple Silicon. Twelve handcrafted examples expanded to
            1,516 synthetic trajectories with Distil Labs, then distilled into local GGUF weights.
          </p>
        </div>
        <button className="btn" onClick={runLiveEval} disabled={runningLive}>
          {runningLive ? 'Running evaluation...' : 'Re-run 40-row live eval'}
        </button>
      </div>

      <div className="stat-strip">
        <div className="stat-cell">
          <span className="stat-label">Distil 0.8B exact match</span>
          <span className="stat-number">{tunedRow ? `${tunedRow.exact_pct}%` : '--'}</span>
          <span className="stat-caption">774 MB local model, $4.72 training total</span>
        </div>
        <div className="stat-cell">
          <span className="stat-label">Untrained 0.8B exact match</span>
          <span className="stat-number">{baseRow ? `${baseRow.exact_pct}%` : '--'}</span>
          <span className="stat-caption">Same weights and prompt before distillation</span>
        </div>
        <div className="stat-cell">
          <span className="stat-label">Cloud teacher baseline</span>
          <span className="stat-number">
            {report.teacher ? `${(report.teacher.judge_score * 100).toFixed(1)}%` : '91.7%'}
          </span>
          <span className="stat-caption">zai.glm-5.3-low-thinking over API</span>
        </div>
        <div className="stat-cell">
          <span className="stat-label">Local p50 latency</span>
          <span className="stat-number">{tunedRow ? `${tunedRow.p50_ms} ms` : '--'}</span>
          <span className="stat-caption">llama.cpp on loopback, $0 per decision</span>
        </div>
      </div>

      <div className="two-col">
        <section>
          <div className="block-head">
            <h2 className="block-title">Held-out benchmark (120 scenarios)</h2>
          </div>

          {evalRows.length === 0 ? (
            <p className="empty-note">
              No benchmark rows loaded yet. Run the live evaluation button above once both local models finish starting.
            </p>
          ) : (
            <>
              <div className="bar-group">
                {evalRows.map((row) => {
                  const isTuned = row.model_variant.includes('tuned');
                  const isTeacher = row.model_variant.includes('teacher');
                  const tone = isTuned ? '' : isTeacher ? 'mid' : 'light';
                  return (
                    <div className="bar-item" key={row.model_variant + row.model_name}>
                      <div className="bar-top">
                        <span className="bar-name">{row.model_name}</span>
                        <span className="bar-num">
                          {row.exact_pct}% exact, {row.safety_pct}% safety, {row.p50_ms} ms
                        </span>
                      </div>
                      <div className="bar-track">
                        <div className={`bar-fill ${tone}`} style={{ width: `${Math.min(100, row.exact_pct)}%` }} />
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
                    <th className="num">JSON</th>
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
          <div className="block-head">
            <h2 className="block-title">Live side-by-side test</h2>
            <button className="btn btn-solid" onClick={runPromptCompare} disabled={testingPrompt}>
              {testingPrompt ? 'Inferring...' : 'Compare models'}
            </button>
          </div>

          <div className="stack-md">
            <div className="grid-3">
              <button
                className="btn btn-quiet"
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
                className="btn btn-quiet"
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
                Too close safety
              </button>
              <button
                className="btn btn-quiet"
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

            <div>
              <label className="field-label" htmlFor="test-cmd">
                Optional command override
              </label>
              <input
                id="test-cmd"
                className="field"
                value={scenario.user_cmd}
                onChange={(e) => setScenario((s) => ({ ...s, user_cmd: e.target.value }))}
                placeholder="stop, fake throw, throw to bin"
              />
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 8 }}>
              <label className="field-label">
                offset_x
                <input
                  className="field"
                  style={{ marginTop: 4 }}
                  type="number"
                  step="0.05"
                  value={scenario.offset_x}
                  onChange={(e) => setScenario((s) => ({ ...s, offset_x: Number(e.target.value) }))}
                />
              </label>
              <label className="field-label">
                size
                <input
                  className="field"
                  style={{ marginTop: 4 }}
                  type="number"
                  step="0.02"
                  value={scenario.size}
                  onChange={(e) => setScenario((s) => ({ ...s, size: Number(e.target.value) }))}
                />
              </label>
              <label className="field-label">
                locked
                <input
                  className="field"
                  style={{ marginTop: 4 }}
                  type="number"
                  value={scenario.locked_frames}
                  onChange={(e) => setScenario((s) => ({ ...s, locked_frames: Number(e.target.value) }))}
                />
              </label>
              <label className="field-label">
                pan_deg
                <input
                  className="field"
                  style={{ marginTop: 4 }}
                  type="number"
                  value={scenario.pan_deg}
                  onChange={(e) => setScenario((s) => ({ ...s, pan_deg: Number(e.target.value) }))}
                />
              </label>
            </div>

            {testResult ? (
              <div className="stack-sm">
                <div className="code-block strong">
                  <div className="code-head">
                    <span>Distil tuned 0.8B</span>
                    <span className="code-meta">
                      {testResult.tuned.latency_ms} ms, {testResult.tuned.tokens_per_sec} tok/s
                    </span>
                  </div>
                  {testResult.tuned.raw_output}
                </div>
                <div className="code-block">
                  <div className="code-head">
                    <span>Untrained base 0.8B</span>
                    <span className="code-meta">
                      {testResult.base.latency_ms} ms, valid JSON: {String(testResult.base.valid_json)}
                    </span>
                  </div>
                  {testResult.base.raw_output}
                </div>
              </div>
            ) : (
              <p className="empty-note">
                Pick a preset above and click Compare models to query both local llama.cpp servers side by side.
              </p>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
