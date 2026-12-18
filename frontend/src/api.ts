export type Category = "face" | "license_plate" | "sensitive_text";
export type Method = "gaussian_blur" | "pixelation" | "black_box";
export type Box = [number, number, number, number];
export type Role = "user" | "reviewer" | "admin";

export const CATEGORIES: Category[] = ["face", "license_plate", "sensitive_text"];
export const METHODS: Method[] = ["gaussian_blur", "pixelation", "black_box"];

export interface User {
  id: string;
  username: string;
  role: Role;
  active: boolean;
  created_at: string;
}

export interface Coverage {
  category: Category;
  status: string;
  model_name: string | null;
  model_version: string | null;
  detail: string | null;
}

export interface Detection {
  type: Category;
  label: string | null;
  bbox: Box;
  confidence: number;
  model_name: string;
}

export interface Decision {
  detection: Detection;
  band: "high" | "medium" | "low";
  anonymize: boolean;
  needs_review: boolean;
  method: Method | null;
  region: Box;
  frames: { track: number; start: number; end: number; observations: number; missed: number } | null;
}

export interface Finding {
  detection: Detection;
  kind: string;
  frame: number | null;
}

export interface Report {
  processing_id: string;
  kind: "image" | "video";
  input_format: string;
  width: number;
  height: number;
  video: { fps: number; frames: number; duration_seconds: number; audio_preserved: boolean } | null;
  policy_version: string;
  coverage: Coverage[];
  decisions: Decision[];
  warnings: string[];
  manual_corrections: number;
  validation: {
    status: "passed" | "review_required" | "failed";
    reasons: string[];
    residual_count: number;
    residuals: Finding[];
    unchecked_categories: Category[];
    disclaimer: string;
  };
  duration_ms: number;
}

export interface Job {
  id: string;
  kind: "image" | "video";
  status: "queued" | "running" | "done" | "failed";
  progress: number;
  error: string | null;
  review_status: "not_required" | "pending" | "approved" | "rejected";
  validation_status: "passed" | "review_required" | "failed" | null;
  detections: number | null;
  created_at: string;
  output_available: boolean;
  original_available: boolean;
  mine: boolean;
}

export interface JobDetail extends Job {
  report: Report | null;
}

export interface Page<T> {
  items: T[];
  total: number;
}

export interface CategoryRule {
  required: boolean;
  method: Method;
  auto_threshold: number;
  review_threshold: number;
  detection_floor: number;
  low_confidence_action: "flag" | "anonymize";
  margin: number;
}

export interface Policy {
  version: string;
  sha256: string;
  created_at: string;
  categories: Record<Category, CategoryRule>;
}

export interface Statistics {
  images: number;
  videos: number;
  in_progress: number;
  failed: number;
  passed: number;
  to_review: number;
  approved: number;
  rejected: number;
  mean_duration_ms: number | null;
  categories: Record<
    Category,
    { detected: number; anonymized: number; uncertain: number; mean_confidence: number }
  >;
  coverage: Coverage[];
}

export interface AuditEntry {
  at: string;
  actor_id: string | null;
  action: string;
  object_id: string | null;
  outcome: string;
}

export interface RegionInput {
  category: Category;
  bbox: Box;
  start?: number;
  end?: number;
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set("X-Requested-With", "fetch");
  let response: Response;
  try {
    response = await fetch(`/api/v1${path}`, { ...init, headers });
  } catch {
    throw new ApiError(0, "The service is not reachable");
  }
  if (response.ok) return response;
  let message = `The server answered ${response.status}`;
  try {
    const { detail } = (await response.json()) as { detail: unknown };
    if (typeof detail === "string") message = detail;
    else if (Array.isArray(detail))
      message = detail.map((d: { loc: string[]; msg: string }) => `${d.loc.at(-1)}: ${d.msg}`).join("; ");
  } catch {
    // Not JSON: keep the generic message.
  }
  if (response.status === 401 && path !== "/auth/login" && path !== "/auth/me")
    window.dispatchEvent(new Event("session-expired"));
  throw new ApiError(response.status, message);
}

const json = async <T>(path: string, init?: RequestInit) => (await (await request(path, init)).json()) as T;
const send = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  me: () => json<User>("/auth/me"),
  login: (username: string, password: string) =>
    json<{ user: User }>("/auth/login", send("POST", { username, password })),
  logout: () => request("/auth/logout", { method: "POST" }),
  statistics: () => json<Statistics>("/statistics"),
  upload: (file: File, methods: Partial<Record<Category, Method>>) =>
    json<Job>(`/jobs?${new URLSearchParams(methods)}`, { method: "POST", body: file }),
  jobs: (offset = 0, toReview = false, limit = 20) =>
    json<Page<Job>>(`/jobs?offset=${offset}&limit=${limit}&to_review=${toReview}`),
  job: (id: string) => json<JobDetail>(`/jobs/${id}`),
  deleteJob: (id: string) => request(`/jobs/${id}`, { method: "DELETE" }),
  media: async (id: string, what: "file" | "preview" | "original" | "report.json" | "report.pdf") =>
    (await request(`/jobs/${id}/${what}`)).blob(),
  correct: (id: string, confirm: number[], regions: RegionInput[]) =>
    json<Job>(`/jobs/${id}/corrections`, send("POST", { confirm, regions })),
  review: (id: string, verdict: "approved" | "rejected", allow_training: boolean) =>
    json<Job>(`/jobs/${id}/review`, send("POST", { verdict, allow_training })),
  policy: () => json<Policy>("/policy"),
  policyVersions: () => json<Policy[]>("/policy/versions"),
  savePolicy: (version: string, categories: Policy["categories"]) =>
    json<Policy>("/policy", send("PUT", { version, categories })),
  users: () => json<User[]>("/users"),
  createUser: (username: string, password: string, role: Role) =>
    json<User>("/users", send("POST", { username, password, role })),
  changeUser: (id: string, change: { role?: Role; active?: boolean }) =>
    request(`/users/${id}`, send("PATCH", change)),
  audit: (offset: number) => json<Page<AuditEntry>>(`/audit?offset=${offset}&limit=50`),
};

/** Files sent from this tab. They allow a before/after view without storing originals. */
export const localFiles = new Map<string, File>();

export function saveBlob(blob: Blob, name: string): void {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}
