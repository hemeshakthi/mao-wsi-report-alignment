// Honest state components: every "no data" or "error" case in this app renders one of these
// instead of a fabricated number or a silently empty chart, per System Specification 's core rule.

export function Loading({ label = "Loading real results from the backend..." }) {
  return <div className="loading-panel">{label}</div>;
}

export function UnavailablePanel({ title = "Not available yet", message }) {
  return (
    <div className="unavailable-panel">
      <strong>{title}</strong>
      {message}
    </div>
  );
}

export function ErrorPanel({ error }) {
  return (
    <div className="error-panel">
      <strong>{error?.status ? `Backend error (${error.status})` : "Request failed"}</strong>
      <div>{error?.message}</div>
      {error?.detail && <div className="detail">{String(error.detail)}</div>}
    </div>
  );
}

export function CaveatBanner({ children }) {
  return (
    <div className="caveat-banner" role="note">
      <span className="icon" aria-hidden="true">
        &#9888;
      </span>
      <span>{children}</span>
    </div>
  );
}
