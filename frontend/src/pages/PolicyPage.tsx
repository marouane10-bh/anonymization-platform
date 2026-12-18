import { useState, type FormEvent } from "react";
import { api, CATEGORIES, METHODS, type Category, type CategoryRule, type Method, type Policy } from "../api";
import { dateTime, ErrorText, message, sentence, useLoad } from "../ui";

const NUMBERS: [keyof CategoryRule & ("auto_threshold" | "review_threshold" | "detection_floor" | "margin"), string][] = [
  ["auto_threshold", "Automatic from"],
  ["review_threshold", "With review from"],
  ["detection_floor", "Reported from"],
  ["margin", "Margin"],
];

export function PolicyPage({ admin }: { admin: boolean }) {
  const { data, error, reload } = useLoad(api.policyVersions);
  const current = data?.[0];
  return (
    <>
      <h1>Anonymization policy</h1>
      <ErrorText>{error}</ErrorText>
      {current && <PolicyForm key={current.version} policy={current} admin={admin} onSaved={reload} />}
      {data && (
        <>
          <h2>Versions</h2>
          <ul>
            {data.map((policy) => (
              <li key={policy.version}>
                {policy.version}, {dateTime(policy.created_at)} <code>{policy.sha256.slice(0, 12)}</code>
              </li>
            ))}
          </ul>
        </>
      )}
    </>
  );
}

function PolicyForm({ policy, admin, onSaved }: { policy: Policy; admin: boolean; onSaved: () => void }) {
  const [rules, setRules] = useState(policy.categories);
  const [version, setVersion] = useState("");
  const [error, setError] = useState<string>();
  const change = (category: Category, values: Partial<CategoryRule>) =>
    setRules((all) => ({ ...all, [category]: { ...all[category], ...values } }));

  const save = async (event: FormEvent) => {
    event.preventDefault();
    setError(undefined);
    try {
      await api.savePolicy(version, rules);
      onSaved();
    } catch (cause) {
      setError(message(cause));
    }
  };
  return (
    <form onSubmit={(event) => void save(event)}>
      <p className="muted">
        Version {policy.version}. Confidence at or above "Automatic from" is anonymized directly; from
        "With review from", it is anonymized and reviewed; from "Reported from", the low-confidence rule applies.
      </p>
      <fieldset disabled={!admin} className="bare">
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Category</th><th>Method</th>
                {NUMBERS.map(([, label]) => <th key={label}>{label}</th>)}
                <th>Low confidence</th><th>Required</th>
              </tr>
            </thead>
            <tbody>
              {CATEGORIES.map((category) => {
                const rule = rules[category];
                const name = sentence(category);
                return (
                  <tr key={category}>
                    <td>{name}</td>
                    <td>
                      <select aria-label={`${name}: method`} value={rule.method} onChange={(e) => change(category, { method: e.target.value as Method })}>
                        {METHODS.map((m) => <option key={m} value={m}>{sentence(m)}</option>)}
                      </select>
                    </td>
                    {NUMBERS.map(([key, label]) => (
                      <td key={key}>
                        <input
                          type="number" min={0} max={1} step={0.01} required
                          aria-label={`${name}: ${label}`}
                          value={Number.isNaN(rule[key]) ? "" : rule[key]}
                          onChange={(e) => change(category, { [key]: e.target.valueAsNumber })}
                        />
                      </td>
                    ))}
                    <td>
                      <select aria-label={`${name}: low confidence`} value={rule.low_confidence_action} onChange={(e) => change(category, { low_confidence_action: e.target.value as "flag" | "anonymize" })}>
                        <option value="flag">Flag only</option>
                        <option value="anonymize">Anonymize</option>
                      </select>
                    </td>
                    <td>
                      <input type="checkbox" aria-label={`${name}: required`} checked={rule.required} onChange={(e) => change(category, { required: e.target.checked })} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </fieldset>
      {admin ? (
        <div className="row">
          <label>
            New version name
            <input value={version} onChange={(e) => setVersion(e.target.value)} pattern="[A-Za-z0-9._\-]{1,32}" required />
          </label>
          <button>Save as new version</button>
        </div>
      ) : (
        <p className="muted">Only an administrator can change the policy.</p>
      )}
      <ErrorText>{error}</ErrorText>
    </form>
  );
}
