import { useState, type FormEvent } from "react";
import { api, type User } from "../api";
import { ErrorText, message } from "../ui";

export function Login({ onLogin }: { onLogin: (user: User) => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(undefined);
    try {
      onLogin((await api.login(username, password)).user);
    } catch (cause) {
      setError(message(cause));
      setBusy(false);
    }
  };
  return (
    <main className="login">
      <h1>Anonymization platform</h1>
      <form className="panel stack" onSubmit={(event) => void submit(event)}>
        <label>
          User name
          <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" required autoFocus />
        </label>
        <label>
          Password
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" required />
        </label>
        <ErrorText>{error}</ErrorText>
        <button disabled={busy}>Log in</button>
      </form>
    </main>
  );
}
