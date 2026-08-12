// Shared hover/focus tooltip layer (dataviz skill: "the hit target is the mark itself; the
// tooltip is its overflow home"). Parent components own the tooltip state and just render this
// at the current pointer position.
export function HoverTooltip({ tooltip }) {
  if (!tooltip) return null;
  return (
    <div className="viz-tooltip" style={{ left: tooltip.x + 14, top: tooltip.y + 14 }} role="status">
      {tooltip.rows.map((row, i) => (
        <div key={i}>
          <span className="tt-value">{row.value}</span>{" "}
          <span className="tt-label">{row.label}</span>
        </div>
      ))}
    </div>
  );
}

