import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes } from "react-router-dom";
import { ApiError, api, localFiles, type User } from "./api";
import "./style.css";
import { ErrorText, message } from "./ui";
import { Accounts, Audit } from "./pages/Admin";
import { Dashboard } from "./pages/Dashboard";
import { History } from "./pages/History";
import { JobPage } from "./pages/JobPage";
import { Login } from "./pages/Login";
import { PolicyPage } from "./pages/PolicyPage";
import { Upload } from "./pages/Upload";

function App() {
  const [user, setUser] = useState<User | null>();
  const [error, setError] = useState<string>();

  useEffect(() => {
    api.me().then(setUser, (cause: unknown) => {
      if (cause instanceof ApiError && cause.status === 401) setUser(null);
      else setError(message(cause));
    });
    const expired = () => setUser(null);
    window.addEventListener("session-expired", expired);
    return () => window.removeEventListener("session-expired", expired);
  }, []);

  if (error) return <main><ErrorText>{error}</ErrorText></main>;
  if (user === undefined) return null;
  if (user === null) return <Login onLogin={setUser} />;

  const logout = async () => {
    await api.logout().catch(() => undefined);
    localFiles.clear();
    setUser(null);
  };
  return (
    <>
      <header>
        <nav aria-label="Main">
          <NavLink to="/" end>Dashboard</NavLink>
          <NavLink to="/upload">Upload</NavLink>
          <NavLink to="/review">Review</NavLink>
          <NavLink to="/history">History</NavLink>
          <NavLink to="/policy">Policy</NavLink>
          {user.role === "admin" && <NavLink to="/accounts">Accounts</NavLink>}
          {user.role === "admin" && <NavLink to="/audit">Audit log</NavLink>}
        </nav>
        <div className="account">
          <span>{user.username} ({user.role})</span>
          <button className="plain" onClick={() => void logout()}>Log out</button>
        </div>
      </header>
      <main>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/upload" element={<Upload />} />
          <Route path="/review" element={<History key="review" toReview />} />
          <Route path="/history" element={<History key="history" />} />
          <Route path="/jobs/:id" element={<JobPage />} />
          <Route path="/policy" element={<PolicyPage admin={user.role === "admin"} />} />
          {user.role === "admin" && <Route path="/accounts" element={<Accounts me={user} />} />}
          {user.role === "admin" && <Route path="/audit" element={<Audit />} />}
          <Route path="*" element={<h1>Page not found</h1>} />
        </Routes>
      </main>
    </>
  );
}

const root = document.getElementById("root");
if (root)
  createRoot(root).render(
    <StrictMode>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </StrictMode>,
  );
