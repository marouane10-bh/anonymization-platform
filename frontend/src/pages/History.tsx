import { useCallback, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Badge, dateTime, ErrorText, jobState, sentence, useLoad } from "../ui";

const PAGE = 20;

export function History({ toReview = false }: { toReview?: boolean }) {
  const [offset, setOffset] = useState(0);
  const load = useCallback(() => api.jobs(offset, toReview, PAGE), [offset, toReview]);
  const { data, error } = useLoad(load, (page) =>
    page.items.some((job) => job.status === "queued" || job.status === "running") ? 2000 : undefined,
  );
  return (
    <>
      <h1>{toReview ? "Results to review" : "History"}</h1>
      <ErrorText>{error}</ErrorText>
      {data?.total === 0 && <p>{toReview ? "No result is waiting for a review." : "Nothing has been processed yet."}</p>}
      {data && data.total > 0 && (
        <>
          <div className="scroll">
            <table>
              <thead>
                <tr><th>Date</th><th>Kind</th><th>State</th><th className="number">Detections</th><th>Identifier</th></tr>
              </thead>
              <tbody>
                {data.items.map((job) => {
                  const [label, tone] = jobState(job);
                  return (
                    <tr key={job.id}>
                      <td>{dateTime(job.created_at)}</td>
                      <td>{sentence(job.kind)}</td>
                      <td><Badge tone={tone}>{label}</Badge></td>
                      <td className="number">{job.detections ?? "–"}</td>
                      <td><Link to={`/jobs/${job.id}`}>{job.id.slice(0, 8)}</Link>{!job.mine && " (another user)"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {data.total > PAGE && (
            <div className="row">
              <button className="plain" disabled={offset === 0} onClick={() => setOffset(offset - PAGE)}>Previous</button>
              <span>{offset + 1} to {Math.min(offset + PAGE, data.total)} of {data.total}</span>
              <button className="plain" disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>Next</button>
            </div>
          )}
        </>
      )}
    </>
  );
}
