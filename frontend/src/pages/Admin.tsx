import { useCallback, useState, type FormEvent } from "react";
import { api, type Role, type User } from "../api";
import { dateTime, ErrorText, message, useLoad } from "../ui";

const ROLES: Role[] = ["user", "reviewer", "admin"];

export function Accounts({ me }: { me: User }) {
  const { data, error, reload } = useLoad(api.users);
  const [problem, setProblem] = useState<string>();
  const [form, setForm] = useState({ username: "", password: "", role: "user" as Role });

  const run = async (action: () => Promise<unknown>) => {
    setProblem(undefined);
    try {
      await action();
      reload();
      return true;
    } catch (cause) {
      setProblem(message(cause));
      return false;
    }
  };
  const create = async (event: FormEvent) => {
    event.preventDefault();
    if (await run(() => api.createUser(form.username, form.password, form.role)))
      setForm({ username: "", password: "", role: "user" });
  };
  return (
    <>
      <h1>Accounts</h1>
      <ErrorText>{problem ?? error}</ErrorText>
      <div className="scroll">
        <table>
          <thead><tr><th>User name</th><th>Role</th><th>Created</th><th>Access</th></tr></thead>
          <tbody>
            {data?.map((user) => (
              <tr key={user.id}>
                <td>{user.username}</td>
                <td>
                  <select aria-label={`Role of ${user.username}`} value={user.role} disabled={user.id === me.id} onChange={(e) => void run(() => api.changeUser(user.id, { role: e.target.value as Role }))}>
                    {ROLES.map((role) => <option key={role}>{role}</option>)}
                  </select>
                </td>
                <td>{dateTime(user.created_at)}</td>
                <td>
                  <button className="plain" disabled={user.id === me.id} onClick={() => void run(() => api.changeUser(user.id, { active: !user.active }))}>
                    {user.active ? "Disable" : "Enable"}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h2>New account</h2>
      <form className="panel row" onSubmit={(event) => void create(event)}>
        <label>User name<input value={form.username} onChange={(e) => setForm({ ...form, username: e.target.value })} pattern="[A-Za-z0-9._\-]{3,64}" autoComplete="off" required /></label>
        <label>Password, 12 characters or more<input type="password" minLength={12} value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} autoComplete="new-password" required /></label>
        <label>Role<select value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value as Role })}>{ROLES.map((role) => <option key={role}>{role}</option>)}</select></label>
        <button>Create account</button>
      </form>
    </>
  );
}

export function Audit() {
  const [offset, setOffset] = useState(0);
  const { data, error } = useLoad(useCallback(() => api.audit(offset), [offset]));
  return (
    <>
      <h1>Audit log</h1>
      <ErrorText>{error}</ErrorText>
      <div className="scroll">
        <table>
          <thead><tr><th>Date</th><th>Action</th><th>Outcome</th><th>Account</th><th>Object</th></tr></thead>
          <tbody>
            {data?.items.map((entry, index) => (
              <tr key={`${offset}-${index}`}>
                <td>{dateTime(entry.at)}</td><td>{entry.action}</td><td>{entry.outcome}</td>
                <td><code>{entry.actor_id?.slice(0, 8) ?? "–"}</code></td><td><code>{entry.object_id?.slice(0, 8) ?? "–"}</code></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {data && data.total > 50 && (
        <div className="row">
          <button className="plain" disabled={offset === 0} onClick={() => setOffset(offset - 50)}>Newer</button>
          <button className="plain" disabled={offset + 50 >= data.total} onClick={() => setOffset(offset + 50)}>Older</button>
        </div>
      )}
    </>
  );
}
