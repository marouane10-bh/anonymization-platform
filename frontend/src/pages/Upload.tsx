import { useState, type DragEvent } from "react";
import { Link } from "react-router-dom";
import { api, CATEGORIES, localFiles, METHODS, type Category, type Job, type Method } from "../api";
import { message, sentence } from "../ui";

interface Entry {
  key: number;
  name: string;
  job?: Job;
  error?: string;
}

let nextKey = 0;

export function Upload() {
  const [methods, setMethods] = useState<Partial<Record<Category, Method>>>({});
  const [entries, setEntries] = useState<Entry[]>([]);
  const [over, setOver] = useState(false);

  const add = async (files: FileList | null) => {
    const queue = Array.from(files ?? []).map((file) => ({ file, key: nextKey++ }));
    setEntries((all) => [...all, ...queue.map(({ file, key }) => ({ key, name: file.name }))]);
    for (const { file, key } of queue) {
      let result: Partial<Entry>;
      try {
        const job = await api.upload(file, methods);
        localFiles.set(job.id, file);
        result = { job };
      } catch (cause) {
        result = { error: message(cause) };
      }
      setEntries((all) => all.map((entry) => (entry.key === key ? { ...entry, ...result } : entry)));
    }
  };
  const drop = (event: DragEvent) => {
    event.preventDefault();
    setOver(false);
    void add(event.dataTransfer.files);
  };

  return (
    <>
      <h1>Upload</h1>
      <fieldset className="panel row">
        <legend>Anonymization methods</legend>
        {CATEGORIES.map((category) => (
          <label key={category}>
            {sentence(category)}
            <select
              value={methods[category] ?? ""}
              onChange={(event) => {
                const { [category]: _, ...others } = methods;
                const value = event.target.value as Method | "";
                setMethods(value ? { ...others, [category]: value } : others);
              }}
            >
              <option value="">As in the policy</option>
              {METHODS.map((method) => <option key={method} value={method}>{sentence(method)}</option>)}
            </select>
          </label>
        ))}
      </fieldset>
      <label
        className={over ? "drop over" : "drop"}
        onDragOver={(event) => { event.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={drop}
      >
        <strong>Choose files, or drop them here</strong>
        <span>JPEG, PNG or MP4. In videos, the sound is kept as it is.</span>
        <input
          type="file"
          accept="image/jpeg,image/png,video/mp4"
          multiple
          onChange={(event) => { void add(event.target.files); event.target.value = ""; }}
        />
      </label>
      {entries.length > 0 && (
        <ul className="files" aria-live="polite">
          {entries.map((entry) => (
            <li key={entry.key}>
              <span>{entry.name}</span>
              {entry.job ? (
                <Link to={`/jobs/${entry.job.id}`}>Open result</Link>
              ) : entry.error ? (
                <span className="error">{entry.error}</span>
              ) : (
                <span className="muted">Sending…</span>
              )}
            </li>
          ))}
        </ul>
      )}
    </>
  );
}
