import { useState } from "react";
import { HoverTooltip } from "./HoverTooltip";

// Horizontal bar chart. `groups` is [{ label, bars: [{ key, name, value, available, message, color }] }].
// Unavailable bars render as a dashed/textured track with no numeric fill -- never a zero-height
// or zero-value bar, which would misreport "measured zero" instead of "not measured yet".
export function BarChart({ groups, maxValue = 1, formatValue = (v) => `${(v * 100).toFixed(1)}%` }) {
  const [tooltip, setTooltip] = useState(null);

  const legendEntries = new Map();
  for (const group of groups) {
    for (const bar of group.bars) {
      if (!legendEntries.has(bar.key)) legendEntries.set(bar.key, bar);
    }
  }

  return (
    <div>
      <div className="legend">
        {[...legendEntries.values()].map((bar) => (
          <span className={`legend-item${bar.available ? "" : " unavailable"}`} key={bar.key}>
            <span className="legend-swatch" style={{ background: bar.available ? bar.color : undefined }} />
            {bar.name}
          </span>
        ))}
      </div>

      {groups.map((group) => (
        <div className="bar-chart-group" key={group.label}>
          <div className="group-label">{group.label}</div>
          {group.bars.map((bar) => {
            const pct = bar.available && bar.value != null ? Math.min(100, (bar.value / maxValue) * 100) : 0;
            return (
              <div className="bar-row" key={bar.key}>
                <span className="bar-name">{bar.name}</span>
                <div
                  className={`bar-track${bar.available ? "" : " unavailable"}`}
                  onPointerMove={(e) =>
                    setTooltip({
                      x: e.clientX,
                      y: e.clientY,
                      rows: bar.available
                        ? [{ value: formatValue(bar.value), label: `${bar.name} -- ${group.label}` }]
                        : [{ value: "not available", label: bar.message || `${bar.name} has not been run yet` }],
                    })
                  }
                  onPointerLeave={() => setTooltip(null)}
                  tabIndex={0}
                  onFocus={(e) => {
                    const rect = e.target.getBoundingClientRect();
                    setTooltip({
                      x: rect.left,
                      y: rect.top,
                      rows: bar.available
                        ? [{ value: formatValue(bar.value), label: `${bar.name} -- ${group.label}` }]
                        : [{ value: "not available", label: bar.message || `${bar.name} has not been run yet` }],
                    });
                  }}
                  onBlur={() => setTooltip(null)}
                >
                  {bar.available && bar.value != null && (
                    <div className="bar-fill rounded-end" style={{ width: `${pct}%`, background: bar.color }} />
                  )}
                </div>
                <span className={`bar-value${bar.available ? "" : " muted"}`}>
                  {bar.available && bar.value != null ? formatValue(bar.value) : "—"}
                </span>
              </div>
            );
          })}
        </div>
      ))}
      <HoverTooltip tooltip={tooltip} />
    </div>
  );
}

// Diverging bar for a bootstrap CI on a DIFFERENCE (System Specification Section 8: report the CI on the
// difference, not just each system's own score). Renders a zero baseline in the middle, the point
// estimate as a filled bar, and the CI as a thin whisker -- so a CI that crosses zero (not
// significant) is immediately visible as a whisker straddling the baseline.
export function DivergingCIBar({ label, observedDifference, ciLower, ciUpper, significant, scaleMax }) {
  const [tooltip, setTooltip] = useState(null);
  const scale = scaleMax ?? Math.max(Math.abs(ciLower), Math.abs(ciUpper), 0.05) * 1.15;
  const toPct = (v) => 50 + (v / scale) * 50;
  const barLeft = Math.min(toPct(0), toPct(observedDifference));
  const barWidth = Math.abs(toPct(observedDifference) - toPct(0));
  const color = significant
    ? observedDifference > 0
      ? "var(--status-good)"
      : "var(--status-critical)"
    : "var(--text-muted)";

  return (
    <div>
      <div className="group-label">{label}</div>
      <div
        style={{ position: "relative", height: 34, background: "var(--surface-2)", borderRadius: 4 }}
        onPointerMove={(e) =>
          setTooltip({
            x: e.clientX,
            y: e.clientY,
            rows: [
              { value: observedDifference.toFixed(3), label: "observed difference" },
              { value: `[${ciLower.toFixed(3)}, ${ciUpper.toFixed(3)}]`, label: "95% CI" },
              { value: significant ? "yes" : "not significant (CI crosses zero)", label: "significant" },
            ],
          })
        }
        onPointerLeave={() => setTooltip(null)}
      >
        <div style={{ position: "absolute", left: "50%", top: 0, bottom: 0, width: 1, background: "var(--axis)" }} />
        <div
          style={{
            position: "absolute",
            left: `${toPct(ciLower)}%`,
            width: `${Math.max(0.5, toPct(ciUpper) - toPct(ciLower))}%`,
            top: 15,
            height: 2,
            background: "var(--text-muted)",
          }}
        />
        <div
          style={{
            position: "absolute",
            left: `${barLeft}%`,
            width: `${Math.max(0.5, barWidth)}%`,
            top: 8,
            height: 16,
            borderRadius: 4,
            background: color,
          }}
        />
      </div>
      <div className="bar-value" style={{ textAlign: "left", marginTop: 4 }}>
        {observedDifference >= 0 ? "+" : ""}
        {observedDifference.toFixed(3)}{" "}
        <span className="muted" style={{ color: "var(--text-muted)" }}>
          (95% CI [{ciLower.toFixed(3)}, {ciUpper.toFixed(3)}]{significant ? "" : " -- not significant"})
        </span>
      </div>
      <HoverTooltip tooltip={tooltip} />
    </div>
  );
}
