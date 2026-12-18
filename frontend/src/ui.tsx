import { useCallback, useEffect, useState, type ReactNode } from "react";
import type { Job } from "./api";

export const words = (value: string) => value.replaceAll("_", " ");
export const sentence = (value: string) => {
  const text = words(value);
  return text.charAt(0).toUpperCase() + text.slice(1);
};
export const dateTime = (value: string) =>
  new Date(value).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
export const message = (error: unknown) => (error instanceof Error ? error.message : "Unexpected error");

/** Load data, and load it again every `every` ms while that value is set. */
export function useLoad<T>(load: () => Promise<T>, every?: (data: T) => number | undefined) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState<string>();
  const [round, setRound] = useState(0);
  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const run = async () => {
      try {
        const result = await load();
        if (!active) return;
        setData(result);
        setError(undefined);
        const delay = every?.(result);
        if (delay) timer = setTimeout(run, delay);
      } catch (cause) {
        if (active) setError(message(cause));
      }
    };
    void run();
    return () => {
      active = false;
      clearTimeout(timer);
    };
    // `every` only reads its argument.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [load, round]);
  const reload = useCallback(() => setRound((n) => n + 1), []);
  return { data, error, reload };
}

export function ErrorText({ children }: { children?: ReactNode }) {
  return children ? (
    <p className="error" role="alert">
      {children}
    </p>
  ) : null;
}

export function jobState(job: Job): [label: string, tone: string] {
  if (job.status === "failed") return ["Failed", "low"];
  if (job.status === "queued") return ["Waiting", "neutral"];
  if (job.status === "running") return [`Processing ${Math.round(job.progress * 100)}%`, "neutral"];
  switch (job.review_status) {
    case "approved":
      return ["Approved", "high"];
    case "rejected":
      return ["Rejected", "low"];
    case "pending":
      return ["To review", "medium"];
    default:
      return ["Passed", "high"];
  }
}

export function Badge({ tone, children }: { tone: string; children: ReactNode }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}
