import { Link } from "react-router-dom";
import { api, CATEGORIES } from "../api";
import { Badge, ErrorText, sentence, useLoad, words } from "../ui";

export function Dashboard() {
  const { data, error } = useLoad(api.statistics, (s) => (s.in_progress ? 3000 : undefined));
  if (!data) return <ErrorText>{error}</ErrorText>;
  const empty = data.images + data.videos === 0;
  const tiles: [string, number | string][] = [
    ["Images", data.images],
    ["Videos", data.videos],
    ["In progress", data.in_progress],
    ["Passed", data.passed],
    ["To review", data.to_review],
    ["Approved", data.approved],
    ["Rejected", data.rejected],
    ["Failed", data.failed],
    ["Mean duration", data.mean_duration_ms === null ? "–" : `${(data.mean_duration_ms / 1000).toFixed(1)} s`],
  ];
  return (
    <>
      <h1>Dashboard</h1>
      {empty && (
        <p>
          Nothing has been processed yet. <Link to="/upload">Upload an image or a video</Link>.
        </p>
      )}
      <dl className="tiles">
        {tiles.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      <h2>Detections by category</h2>
      <div className="scroll">
        <table>
          <thead>
            <tr><th>Category</th><th className="number">Detected</th><th className="number">Anonymized</th><th className="number">Uncertain</th><th className="number">Mean confidence</th><th>Detector</th></tr>
          </thead>
          <tbody>
            {CATEGORIES.map((category) => {
              const row = data.categories[category];
              const coverage = data.coverage.find((c) => c.category === category);
              return (
                <tr key={category}>
                  <td>{sentence(category)}</td>
                  <td className="number">{row.detected}</td>
                  <td className="number">{row.anonymized}</td>
                  <td className="number">{row.uncertain}</td>
                  <td className="number">{row.detected ? row.mean_confidence.toFixed(2) : "–"}</td>
                  <td>
                    {coverage?.status === "covered" ? (
                      coverage.model_name
                    ) : (
                      <Badge tone="low">{words(coverage?.status ?? "unavailable")}</Badge>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </>
  );
}
