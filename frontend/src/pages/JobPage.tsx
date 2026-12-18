import { useCallback, useEffect, useRef, useState, type PointerEvent, type ReactNode } from "react";
import { useNavigate, useParams } from "react-router-dom";
import {
  api, CATEGORIES, localFiles, saveBlob,
  type Box, type Category, type Decision, type JobDetail, type RegionInput, type Report,
} from "../api";
import { Badge, ErrorText, jobState, message, sentence, useLoad, words } from "../ui";

const EXTENSIONS: Record<string, string> = { JPEG: "jpg", PNG: "png", MP4: "mp4" };

export function JobPage() {
  const { id = "" } = useParams();
  const load = useCallback(() => api.job(id), [id]);
  const { data: job, error, reload } = useLoad(load, (j) =>
    j.status === "queued" || j.status === "running" ? 1000 : undefined,
  );
  if (!job) return <ErrorText>{error}</ErrorText>;
  const [label, tone] = jobState(job);
  return (
    <>
      <h1>{sentence(job.kind)} <code>{job.id.slice(0, 8)}</code> <Badge tone={tone}>{label}</Badge></h1>
      <ErrorText>{error ?? job.error}</ErrorText>
      {(job.status === "queued" || job.status === "running") && (
        <progress value={job.progress} max={1} aria-label="Progress" />
      )}
      {job.status === "done" && job.report && (
        // A correction changes the number of corrections, hence a fresh view of the new result.
        <Result key={job.report.manual_corrections} job={job} report={job.report} reload={reload} />
      )}
      {job.status === "failed" && job.mine && <DeleteButton id={job.id} />}
    </>
  );
}

function DeleteButton({ id }: { id: string }) {
  const navigate = useNavigate();
  const [asked, setAsked] = useState(false);
  const [error, setError] = useState<string>();
  const remove = async () => {
    try {
      await api.deleteJob(id);
      localFiles.delete(id);
      navigate("/history");
    } catch (cause) {
      setError(message(cause));
    }
  };
  return (
    <>
      <button className="plain" onClick={() => (asked ? void remove() : setAsked(true))}>
        {asked ? "Confirm: delete files and report" : "Delete"}
      </button>
      <ErrorText>{error}</ErrorText>
    </>
  );
}

/** Object URL of the original (kept by this tab, or by the server) or of the result. */
function useMedia(job: JobDetail, what: "preview" | "original") {
  const [url, setUrl] = useState<string>();
  const [error, setError] = useState<string>();
  const available = what === "preview" ? job.output_available : job.original_available;
  useEffect(() => {
    let created: string | undefined;
    let active = true;
    const local = what === "original" ? localFiles.get(job.id) : undefined;
    if (!local && !available) return;
    Promise.resolve(local ?? api.media(job.id, what)).then(
      (blob) => {
        if (active) setUrl((created = URL.createObjectURL(blob)));
      },
      (cause: unknown) => {
        if (active) setError(message(cause));
      },
    );
    return () => {
      active = false;
      if (created) URL.revokeObjectURL(created);
    };
  }, [job.id, what, available]);
  return { url, error };
}

function Result({ job, report, reload }: { job: JobDetail; report: Report; reload: () => void }) {
  const before = useMedia(job, "original");
  const after = useMedia(job, "preview");
  const [regions, setRegions] = useState<RegionInput[]>([]);
  const [confirmed, setConfirmed] = useState<number[]>([]);
  const [category, setCategory] = useState<Category>("face");
  const [seconds, setSeconds] = useState("2");
  const [training, setTraining] = useState(false);
  const [error, setError] = useState<string>();
  const player = useRef<HTMLVideoElement>(null);
  const { validation, video } = report;

  const run = async (action: () => Promise<unknown>) => {
    setError(undefined);
    try {
      await action();
    } catch (cause) {
      setError(message(cause));
    }
  };
  const draw = (bbox: Box) => {
    const start = player.current?.currentTime;
    setRegions((all) => [
      ...all,
      start === undefined ? { category, bbox } : { category, bbox, start, end: start + Math.max(0, Number(seconds) || 0) },
    ]);
  };
  const download = (what: "file" | "report.json" | "report.pdf") =>
    run(async () => {
      const name =
        what === "file" ? `anonymized-${job.id}.${EXTENSIONS[report.input_format]}` : `report-${job.id}${what.slice(6)}`;
      saveBlob(await api.media(job.id, what), name);
    });
  const released = job.review_status === "approved" || job.review_status === "not_required";
  const pending = regions.length + confirmed.length;

  return (
    <>
      <section className="panel">
        <strong className={validation.status === "passed" ? "high" : validation.status === "failed" ? "low" : "medium"}>
          {validation.status === "passed"
            ? "Automatic validation passed"
            : validation.status === "failed"
              ? "Automatic validation failed"
              : "Automatic validation blocked: a person must review this result"}
        </strong>
        <ul>
          {validation.reasons.map((reason) => <li key={reason}>{words(reason)}</li>)}
          {report.warnings.map((warning) => <li key={warning}>{warning}</li>)}
        </ul>
        {validation.unchecked_categories.length > 0 && (
          <p className="low">Not checked: {validation.unchecked_categories.map(words).join(", ")}.</p>
        )}
        <p className="muted">{validation.disclaimer}</p>
      </section>

      <div className="compare">
        <figure>
          <figcaption>Before, with detections</figcaption>
          {before.url ? (
            <Stage url={before.url} report={report}>
              {!video && report.decisions.map((decision, index) => <DetectionBox key={index} decision={decision} number={index + 1} unit={report.width / 100} />)}
            </Stage>
          ) : (
            <p className="placeholder">{before.error ?? "The original is not stored. It is only shown in the tab that sent it."}</p>
          )}
        </figure>
        <figure>
          <figcaption>After. Draw on the picture to hide something else.</figcaption>
          {after.url ? (
            <Stage url={after.url} report={report} player={player} onDraw={job.output_available ? draw : undefined}>
              {regions.map(({ bbox: [x0, y0, x1, y1] }, index) => (
                <rect key={index} x={x0} y={y0} width={x1 - x0} height={y1 - y0} className="drawn" />
              ))}
            </Stage>
          ) : (
            <p className="placeholder">{after.error ?? (job.output_available ? "Loading…" : "The file was deleted.")}</p>
          )}
        </figure>
      </div>
      <p className="legend">
        <span className="high">High confidence</span>
        <span className="medium">Medium: hidden, to review</span>
        <span className="low">Low: to review</span>
        <span>Dashed: hidden area</span>
      </p>

      {job.output_available && (
        <section className="panel stack">
          <h2>Review</h2>
          <div className="row">
            <label>
              Category of drawn regions
              <select value={category} onChange={(e) => setCategory(e.target.value as Category)}>
                {CATEGORIES.map((c) => <option key={c} value={c}>{sentence(c)}</option>)}
              </select>
            </label>
            {video && (
              <label>
                Seconds to hide, from the current time
                <input type="number" min={0} step={0.1} value={seconds} onChange={(e) => setSeconds(e.target.value)} />
              </label>
            )}
            <button
              disabled={!pending}
              onClick={() => void run(async () => { await api.correct(job.id, confirmed, regions); setRegions([]); reload(); })}
            >
              Hide {pending || ""} selected and validate again
            </button>
            {regions.length > 0 && <button className="plain" onClick={() => setRegions([])}>Clear drawn regions</button>}
          </div>
          <div className="row">
            <label className="check">
              <input type="checkbox" checked={training} onChange={(e) => setTraining(e.target.checked)} />
              Allow the anonymized result and its annotations in future training data
            </label>
          </div>
          <div className="row">
            <button onClick={() => void run(async () => { await api.review(job.id, "approved", training); reload(); })}>Approve</button>
            <button className="plain" onClick={() => void run(async () => { await api.review(job.id, "rejected", false); reload(); })}>Reject</button>
          </div>
        </section>
      )}
      <ErrorText>{error}</ErrorText>

      <div className="row">
        <button disabled={!released || !job.output_available} onClick={() => void download("file")}>Download anonymized file</button>
        <button className="plain" onClick={() => void download("report.pdf")}>PDF report</button>
        <button className="plain" onClick={() => void download("report.json")}>JSON report</button>
        {job.mine && <DeleteButton id={job.id} />}
      </div>

      <h2>Detections ({report.decisions.length})</h2>
      {report.decisions.length > 0 && (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>No.</th><th>Category</th><th>Kind</th><th className="number">Confidence</th><th>Action</th>
                {video ? <th>Time</th> : <th>Review</th>}
              </tr>
            </thead>
            <tbody>
              {report.decisions.map((decision, index) => (
                <tr key={index}>
                  <td>{index + 1}</td>
                  <td>{sentence(decision.detection.type)}</td>
                  <td>{decision.detection.label ? words(decision.detection.label) : "–"}</td>
                  <td className={`number ${decision.band}`}>{decision.detection.confidence.toFixed(3)}</td>
                  <td>{decision.method ? words(decision.method) : "flagged only"}</td>
                  <td>
                    {video && decision.frames ? (
                      <button className="link" onClick={() => { if (player.current && decision.frames) player.current.currentTime = decision.frames.start / video.fps; }}>
                        {(decision.frames.start / video.fps).toFixed(1)} to {(decision.frames.end / video.fps).toFixed(1)} s
                      </button>
                    ) : !decision.anonymize && job.output_available ? (
                      <label className="check">
                        <input
                          type="checkbox"
                          checked={confirmed.includes(index)}
                          onChange={(e) => setConfirmed((all) => (e.target.checked ? [...all, index] : all.filter((i) => i !== index)))}
                        />
                        Hide it
                      </label>
                    ) : decision.needs_review ? "to check" : "–"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="muted">
        {report.width} × {report.height}{video && `, ${video.duration_seconds} s, ${video.frames} frames`}. Processed in{" "}
        {(report.duration_ms / 1000).toFixed(1)} s with policy {report.policy_version}.
      </p>
    </>
  );
}

function DetectionBox({ decision, number, unit }: { decision: Decision; number: number; unit: number }) {
  const [x0, y0, x1, y1] = decision.detection.bbox;
  const [a0, b0, a1, b1] = decision.region;
  return (
    <g className={decision.band}>
      <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} />
      {decision.anonymize && <rect x={a0} y={b0} width={a1 - a0} height={b1 - b0} className="dashed" />}
      <text x={a0} y={Math.max(2.6 * unit, b0 - 0.6 * unit)} fontSize={2.6 * unit}>
        {number}
      </text>
    </g>
  );
}

interface StageProps {
  url: string;
  report: Report;
  children?: ReactNode;
  player?: React.RefObject<HTMLVideoElement | null>;
  onDraw?: (box: Box) => void;
}

/** A picture or a video, with a drawing layer that uses the coordinates of the media. */
function Stage({ url, report, children, player, onDraw }: StageProps) {
  const [drag, setDrag] = useState<Box>();
  const point = (event: PointerEvent<SVGSVGElement>): [number, number] => {
    const frame = event.currentTarget.getBoundingClientRect();
    const clamp = (value: number, max: number) => Math.round(Math.min(Math.max(value, 0), max));
    return [
      clamp(((event.clientX - frame.left) / frame.width) * report.width, report.width),
      clamp(((event.clientY - frame.top) / frame.height) * report.height, report.height),
    ];
  };
  const normalize = ([x0, y0, x1, y1]: Box): Box => [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)];
  const finish = () => {
    if (drag && onDraw) {
      const box = normalize(drag);
      if (box[2] - box[0] > 3 && box[3] - box[1] > 3) onDraw(box);
    }
    setDrag(undefined);
  };
  const shown = drag && normalize(drag);
  return (
    <>
      <div className="stage">
        {report.kind === "image" ? <img src={url} alt="" /> : <video ref={player} src={url} playsInline />}
        <svg
          viewBox={`0 0 ${report.width} ${report.height}`}
          className={onDraw ? "drawable" : undefined}
          onPointerDown={(event) => {
            if (!onDraw) return;
            event.currentTarget.setPointerCapture(event.pointerId);
            const [x, y] = point(event);
            setDrag([x, y, x, y]);
          }}
          onPointerMove={(event) => {
            if (!drag) return;
            const [x, y] = point(event);
            setDrag([drag[0], drag[1], x, y]);
          }}
          onPointerUp={finish}
          onPointerCancel={() => setDrag(undefined)}
        >
          {children}
          {shown && <rect x={shown[0]} y={shown[1]} width={shown[2] - shown[0]} height={shown[3] - shown[1]} className="drawn" />}
        </svg>
      </div>
      {report.kind === "video" && <Controls url={url} player={player} />}
    </>
  );
}

/** Own controls, because the drawing layer covers those of the browser. */
function Controls({ url, player }: { url: string; player?: React.RefObject<HTMLVideoElement | null> }) {
  const bar = useRef<HTMLDivElement>(null);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const video = () => player?.current ?? bar.current?.previousElementSibling?.querySelector("video") ?? null;
  useEffect(() => {
    const element = video();
    if (!element) return;
    const update = () => {
      setTime(element.currentTime);
      setDuration(element.duration || 0);
      setPlaying(!element.paused);
    };
    const events = ["timeupdate", "seeked", "loadedmetadata", "play", "pause"];
    events.forEach((name) => element.addEventListener(name, update));
    update();
    return () => events.forEach((name) => element.removeEventListener(name, update));
    // The element does not change while the address stays the same.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [url]);
  const toggle = () => {
    const element = video();
    if (element?.paused) void element.play();
    else element?.pause();
  };
  return (
    <div className="controls" ref={bar}>
      <button type="button" className="plain" onClick={toggle}>{playing ? "Pause" : "Play"}</button>
      <input
        type="range" min={0} max={duration} step={0.01} value={time} aria-label="Position"
        onChange={(event) => { const element = video(); if (element) element.currentTime = event.target.valueAsNumber; }}
      />
      <span>{time.toFixed(1)} s</span>
    </div>
  );
}
