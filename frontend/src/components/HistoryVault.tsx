import { useMemo, useState } from 'react';
import type { HistoryRun, HistoryShot } from '../types';

interface Props {
  runs: HistoryRun[];
  recording: boolean;
  onRefresh: () => void;
  onSnapNow: () => Promise<void>;
  onDelete: (id: string) => Promise<void>;
}

function formatDate(iso: string | null): string {
  if (!iso) return 'Just now';
  try {
    const d = new Date(iso);
    return d.toLocaleString([], {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  } catch {
    return iso;
  }
}

function formatBytes(bytes: number): string {
  if (!bytes) return '0 KB';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function missionLabel(mission: string, grabFirst: boolean): string {
  if (mission === 'snapshot') return 'Wrist snapshot';
  if (mission === 'throw_person') return grabFirst ? 'Pick up & throw' : 'Aim & throw';
  if (mission === 'throw_bin') return grabFirst ? 'Pick up & bin throw' : 'Throw to bin';
  if (mission === 'track_only') return 'Track face in 3D';
  return mission;
}

export function HistoryVault({ runs, recording, onRefresh, onSnapNow, onDelete }: Props) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [snapping, setSnapping] = useState(false);
  const [lightbox, setLightbox] = useState<{ shot: HistoryShot; runId: string } | null>(null);

  const selected = useMemo(() => {
    if (selectedId) {
      const hit = runs.find((r) => r.id === selectedId);
      if (hit) return hit;
    }
    return runs[0] ?? null;
  }, [runs, selectedId]);

  const totalShots = useMemo(
    () => runs.reduce((acc, r) => acc + (r.screenshots?.length ?? 0), 0),
    [runs],
  );

  const handleSnap = async () => {
    setSnapping(true);
    try {
      await onSnapNow();
    } finally {
      setSnapping(false);
    }
  };

  return (
    <div className="page-inner">
      <div className="hero-block">
        <div>
          <p className="eyebrow">Auto-recorded locally</p>
          <h1 className="page-title">History</h1>
          <p className="page-lead">
            Every time you hit <strong>Pick up and throw</strong> or give a voice command, Vektor automatically records
            the wrist camera video and grabs milestone screenshots so you can replay or download them straight to your
            computer.
          </p>
        </div>

        <div className="hero-actions">
          {recording && (
            <span className="rec-badge">
              <span className="rec-dot" />
              Recording live
            </span>
          )}
          <button className="btn btn-black btn-pill" onClick={() => void handleSnap()} disabled={snapping}>
            {snapping ? 'Saving...' : 'Snap screenshot now'}
          </button>
          <button className="btn btn-soft btn-pill" onClick={onRefresh}>
            Refresh
          </button>
        </div>
      </div>

      <div className="inline-strip">
        <div>
          Saved runs
          <strong>{runs.length}</strong>
        </div>
        <div>
          Key screenshots
          <strong>{totalShots}</strong>
        </div>
        <div>
          Storage folder
          <strong>recordings/runs/</strong>
        </div>
        <div>
          Cloud uploads
          <strong>0 bytes</strong>
        </div>
      </div>

      {runs.length === 0 ? (
        <div className="card" style={{ textAlign: 'center', padding: '48px 24px' }}>
          <h2 className="card-title" style={{ marginBottom: 8 }}>
            No recordings yet
          </h2>
          <p className="quiet-copy">
            Go to Studio and hit <strong>Pick up and throw</strong> (or say <strong>&ldquo;hey shoot at me&rdquo;</strong>
            ), and the video plus screenshots will land right here automatically.
          </p>
        </div>
      ) : (
        <div className="history-layout">
          {/* Run list */}
          <aside className="history-list" aria-label="Recorded runs">
            {runs.map((run) => {
              const active = selected?.id === run.id;
              return (
                <button
                  key={run.id}
                  className={`history-row ${active ? 'active' : ''}`}
                  onClick={() => setSelectedId(run.id)}
                >
                  <div className="history-row-top">
                    <span className="history-row-title">{missionLabel(run.mission, run.grab_first)}</span>
                    {run.status === 'recording' ? (
                      <span className="history-pill-dark">REC</span>
                    ) : (
                      <span className="history-pill">{run.source}</span>
                    )}
                  </div>
                  {run.user_cmd && <div className="history-row-cmd">&ldquo;{run.user_cmd}&rdquo;</div>}
                  <div className="history-row-meta">
                    <span>{formatDate(run.started_at)}</span>
                    <span>
                      {run.duration_s > 0 ? `${run.duration_s.toFixed(1)}s` : `${run.screenshots.length} shot`}
                    </span>
                  </div>
                </button>
              );
            })}
          </aside>

          {/* Selected run player + screenshots */}
          {selected && (
            <section className="history-detail">
              <div className="card">
                <div className="card-head">
                  <div>
                    <div className="history-detail-badges">
                      <span className="history-pill-dark">{missionLabel(selected.mission, selected.grab_first)}</span>
                      <span className="history-pill">via {selected.source}</span>
                      {selected.throw_style && <span className="history-pill">arc: {selected.throw_style}</span>}
                      {selected.status === 'recording' && (
                        <span className="rec-badge">
                          <span className="rec-dot" />
                          Recording...
                        </span>
                      )}
                    </div>
                    <h2 className="card-title" style={{ marginTop: 8 }}>
                      {selected.user_cmd ? `"${selected.user_cmd}"` : selected.id}
                    </h2>
                    <p className="quiet-copy" style={{ fontSize: 12.5 }}>
                      {formatDate(selected.started_at)} · {selected.frame_count} frames
                      {selected.fps > 0 ? ` @ ${selected.fps} fps` : ''}
                      {selected.video_bytes > 0 ? ` · ${formatBytes(selected.video_bytes)}` : ''}
                    </p>
                  </div>

                  <div className="hero-actions">
                    {selected.has_video && selected.video_url && (
                      <a
                        className="btn btn-black btn-sm btn-pill"
                        href={`${selected.video_url}?download=1`}
                        download={`vektor-${selected.id}.mp4`}
                        style={{ textDecoration: 'none' }}
                      >
                        Download MP4
                      </a>
                    )}
                    {selected.status !== 'recording' && (
                      <button
                        className="btn btn-soft btn-sm btn-pill"
                        onClick={() => void onDelete(selected.id)}
                      >
                        Delete
                      </button>
                    )}
                  </div>
                </div>

                {selected.status === 'recording' ? (
                  <div className="history-video-placeholder">
                    Recording wrist camera live... video and key screenshots will appear here the moment the arm finishes.
                  </div>
                ) : selected.has_video && selected.video_url ? (
                  <div className="history-video-wrap">
                    <video
                      key={selected.id}
                      className="history-video"
                      src={selected.video_url}
                      controls
                      playsInline
                      preload="metadata"
                    />
                  </div>
                ) : selected.screenshots[0] ? (
                  <div className="history-video-wrap">
                    <img
                      className="history-video"
                      src={selected.screenshots[0].url}
                      alt={selected.screenshots[0].label}
                    />
                  </div>
                ) : null}

                <div className="history-metrics">
                  <div>
                    <span>Duration</span>
                    <strong>{selected.duration_s.toFixed(1)} s</strong>
                  </div>
                  <div>
                    <span>Grip width</span>
                    <strong>{selected.grip_width_mm > 0 ? `${selected.grip_width_mm.toFixed(1)} mm` : '--'}</strong>
                  </div>
                  <div>
                    <span>Throw style</span>
                    <strong>{selected.throw_style || '--'}</strong>
                  </div>
                  <div>
                    <span>Launch speed</span>
                    <strong>
                      {selected.release_speed_mps > 0 ? `${selected.release_speed_mps.toFixed(2)} m/s` : '--'}
                    </strong>
                  </div>
                </div>
              </div>

              {/* Milestone screenshots */}
              {selected.screenshots.length > 0 && (
                <div className="card">
                  <div className="card-head">
                    <h3 className="card-title">Key screenshots ({selected.screenshots.length})</h3>
                    <span className="quiet-copy" style={{ fontSize: 12 }}>
                      Click any frame to zoom, or download straight to your computer
                    </span>
                  </div>
                  <div className="shot-grid">
                    {selected.screenshots.map((shot) => (
                      <div className="shot-card" key={shot.name}>
                        <button
                          className="shot-thumb-btn"
                          onClick={() => setLightbox({ shot, runId: selected.id })}
                          title={`Zoom ${shot.label}`}
                        >
                          <img src={shot.url} alt={shot.label} loading="lazy" />
                        </button>
                        <div className="shot-foot">
                          <strong>{shot.label}</strong>
                          <a
                            className="btn-link"
                            href={`${shot.url}?download=1`}
                            download={`vektor-${selected.id}-${shot.name}.jpg`}
                          >
                            Download JPG
                          </a>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </section>
          )}
        </div>
      )}

      {lightbox && (
        <div className="lightbox" onClick={() => setLightbox(null)}>
          <div className="lightbox-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-head" style={{ marginBottom: 10 }}>
              <strong>{lightbox.shot.label}</strong>
              <div className="hero-actions">
                <a
                  className="btn btn-black btn-sm btn-pill"
                  href={`${lightbox.shot.url}?download=1`}
                  download={`vektor-${lightbox.runId}-${lightbox.shot.name}.jpg`}
                  style={{ textDecoration: 'none' }}
                >
                  Download JPG
                </a>
                <button className="btn btn-soft btn-sm btn-pill" onClick={() => setLightbox(null)}>
                  Close
                </button>
              </div>
            </div>
            <img className="lightbox-img" src={lightbox.shot.url} alt={lightbox.shot.label} />
          </div>
        </div>
      )}
    </div>
  );
}
