// Renders an arbitrary flat object of real backend values as stat tiles -- used where the exact
// schema of a results artifact isn't fixed by this codebase (e.g. pointing_game_accuracy.json),
// so this displays whatever real keys/values actually come back rather than assuming a shape.
function formatValue(v) {
  if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString() : v.toFixed(4);
  if (typeof v === "boolean") return v ? "true" : "false";
  return String(v);
}

function humanizeKey(key) {
  return key.replace(/_/g, " ");
}

export function StatGrid({ data }) {
  const primitiveEntries = Object.entries(data).filter(([, v]) => typeof v !== "object" || v === null);
  const tileEntries = primitiveEntries.filter(([, v]) => !(typeof v === "string" && v.length > 50));
  const noteEntries = primitiveEntries.filter(([, v]) => typeof v === "string" && v.length > 50);
  if (primitiveEntries.length === 0) return null;
  return (
    <>
      {tileEntries.length > 0 && (
        <div className="stat-grid">
          {tileEntries.map(([key, value]) => (
            <div className="stat-tile" key={key}>
              <div className="stat-label">{humanizeKey(key)}</div>
              <div className="stat-value">{value === null ? "—" : formatValue(value)}</div>
            </div>
          ))}
        </div>
      )}
      {noteEntries.map(([key, value]) => (
        <p className="card-note" key={key} style={{ marginTop: 10 }}>
          <strong style={{ color: "var(--text-primary)" }}>{humanizeKey(key)}:</strong> {value}
        </p>
      ))}
    </>
  );
}

// Raw-JSON fallback so every real value is reachable even when it doesn't fit a stat tile or
// chart (dataviz skill: "tooltips enhance, they never gate" -- the same applies to any summary
// view here, a table/raw view keeps every number reachable).
export function RawJson({ data, label = "raw data" }) {
  return (
    <details className="raw-json">
      <summary>{label}</summary>
      <pre>{JSON.stringify(data, null, 2)}</pre>
    </details>
  );
}
