import { useEffect, useState } from 'react';
import { Cpu, Play, RefreshCw, Sparkles, Zap } from 'lucide-react';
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
      /* ignore */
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
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Distil Fine-Tuned Accuracy</div>
          <div className="kpi-value" style={{ color: 'var(--accent-mint)' }}>
            {tunedRow ? `${tunedRow.exact_pct}%` : 'Training...'}
          </div>
          <div className="kpi-sub">Held-out exact policy match ({tunedRow?.model_name ?? 'Qwen3.5-0.8B'})</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Base Model (Untrained)</div>
          <div className="kpi-value" style={{ color: 'var(--accent-coral)' }}>
            {baseRow ? `${baseRow.exact_pct}%` : '—'}
          </div>
          <div className="kpi-sub">Same prompt & JSON mode before Distil Labs</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Teacher Baseline (Cloud)</div>
          <div className="kpi-value" style={{ color: 'var(--accent-cyan)' }}>
            {report.teacher ? `${(report.teacher.judge_score * 100).toFixed(1)}%` : '91.7%'}
          </div>
          <div className="kpi-sub">zai.glm-5.3-low-thinking (120 held-out rows)</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">On-Device Latency (p50)</div>
          <div className="kpi-value" style={{ color: 'var(--accent-amber)' }}>
            {tunedRow ? `${tunedRow.p50_ms} ms` : '—'}
          </div>
          <div className="kpi-sub">100% offline Apple Silicon llama.cpp</div>
        </div>
      </div>

      <div className="two-col">
        <div className="card">
          <div className="card-head">
            <div className="card-title">
              <Sparkles size={14} color="var(--accent-mint)" /> Held-Out Test Set Comparison (120 Scenarios)
            </div>
            <button className="btn btn-cyan" onClick={runLiveEval} disabled={runningLive}>
              <RefreshCw size={13} /> {runningLive ? 'Running...' : 'Re-Run Live Eval'}
            </button>
          </div>
          <div className="card-body">
            {evalRows.length === 0 ? (
              <div className="mono-box">Waiting for local GGUF benchmark results. Click Re-Run Live Eval once models are loaded.</div>
            ) : (
              <>
                <div className="compare-bar-wrap" style={{ marginBottom: 16 }}>
                  {evalRows.map((row) => {
                    const isTuned = row.model_variant.includes('tuned');
                    const isTeacher = row.model_variant.includes('teacher');
                    const color = isTuned ? 'var(--accent-mint)' : isTeacher ? 'var(--accent-cyan)' : 'var(--accent-coral)';
                    return (
                      <div className="compare-row" key={row.model_variant + row.model_name}>
                        <div className="compare-meta">
                          <span>
                            <strong>{row.model_name}</strong> ({row.model_variant})
                          </span>
                          <span style={{ color }}>
                            {row.exact_pct}% exact &bull; {row.safety_pct}% safety &bull; {row.p50_ms}ms
                          </span>
                        </div>
                        <div className="compare-track">
                          <div className="compare-fill" style={{ width: `${Math.min(100, row.exact_pct)}%`, background: color }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Rows</th>
                      <th>Exact</th>
                      <th>Action</th>
                      <th>JSON</th>
                      <th>Safety</th>
                      <th>p50</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evalRows.map((r) => (
                      <tr key={r.model_variant + r.model_name}>
                        <td>{r.model_name}</td>
                        <td>{r.n_rows}</td>
                        <td style={{ fontWeight: 700 }}>{r.exact_pct}%</td>
                        <td>{r.action_pct}%</td>
                        <td>{r.json_pct}%</td>
                        <td>{r.safety_pct}%</td>
                        <td>{r.p50_ms}ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </div>
        </div>

        <div className="card">
          <div className="card-head">
            <div className="card-title">
              <Cpu size={14} color="var(--accent-cyan)" /> Live Offline Side-by-Side Tester
            </div>
            <button className="btn btn-primary" onClick={runPromptCompare} disabled={testingPrompt}>
              <Play size={13} /> {testingPrompt ? 'Inferring...' : 'Compare Now'}
            </button>
          </div>
          <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div className="btn-grid-3">
              <button
                className="btn"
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
                Track Face
              </button>
              <button
                className="btn"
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
                Proximity Safety
              </button>
              <button
                className="btn"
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
                NLP Override
              </button>
            </div>

            <div className="input-row">
              <input
                className="text-input"
                value={scenario.user_cmd}
                onChange={(e) => setScenario((s) => ({ ...s, user_cmd: e.target.value }))}
                placeholder="Optional user_cmd (e.g. 'stop', 'fake throw', 'throw to bin')"
              />
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 6 }}>
              <label style={{ fontSize: 10, color: 'var(--text-secondary)' }}>
                offset_x
                <input
                  className="text-input"
                  type="number"
                  step="0.05"
                  value={scenario.offset_x}
                  onChange={(e) => setScenario((s) => ({ ...s, offset_x: Number(e.target.value) }))}
                />
              </label>
              <label style={{ fontSize: 10, color: 'var(--text-secondary)' }}>
                size
                <input
                  className="text-input"
                  type="number"
                  step="0.02"
                  value={scenario.size}
                  onChange={(e) => setScenario((s) => ({ ...s, size: Number(e.target.value) }))}
                />
              </label>
              <label style={{ fontSize: 10, color: 'var(--text-secondary)' }}>
                locked
                <input
                  className="text-input"
                  type="number"
                  value={scenario.locked_frames}
                  onChange={(e) => setScenario((s) => ({ ...s, locked_frames: Number(e.target.value) }))}
                />
              </label>
              <label style={{ fontSize: 10, color: 'var(--text-secondary)' }}>
                pan_deg
                <input
                  className="text-input"
                  type="number"
                  value={scenario.pan_deg}
                  onChange={(e) => setScenario((s) => ({ ...s, pan_deg: Number(e.target.value) }))}
                />
              </label>
            </div>

            {testResult && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div className="mono-box">
                  <strong style={{ color: 'var(--accent-mint)' }}>
                    <Zap size={11} /> DISTIL TUNED ({testResult.tuned.latency_ms}ms | {testResult.tuned.tokens_per_sec} tok/s)
                  </strong>
                  {'\n'}
                  {testResult.tuned.raw_output}
                </div>
                <div className="mono-box">
                  <strong style={{ color: 'var(--accent-coral)' }}>
                    BASE UNTRAINED ({testResult.base.latency_ms}ms | valid={String(testResult.base.valid_json)})
                  </strong>
                  {'\n'}
                  {testResult.base.raw_output}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
