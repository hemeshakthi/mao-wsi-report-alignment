import { useRef, useState } from "react";
import { HoverTooltip } from "./HoverTooltip";

const WIDTH = 520;
const HEIGHT = 170;
const PAD_L = 44;
const PAD_R = 16;
const PAD_T = 10;
const PAD_B = 24;

// Adaptive precision so small magnitudes (e.g. a 1e-4 learning rate) don't collapse to "0.000"
// on every tick, without carrying unnecessary digits for larger values (loss, entropy, ...).
function defaultYFormat(v) {
  if (v === 0) return "0";
  const abs = Math.abs(v);
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 1) return v.toFixed(2);
  return v.toPrecision(2);
}

// Multi-series line chart over training step, real data only (src/learning/training_engine.py's
// metrics.jsonl). One shared y-axis per chart -- callers must only group series of comparable
// scale/units (dataviz skill: never a dual-axis chart; different scales get separate charts).
export function LineChart({ data, series, yFormat = defaultYFormat }) {
  const wrapRef = useRef(null);
  const [hoverStep, setHoverStep] = useState(null);

  if (!data || data.length === 0) return <div className="unavailable-panel">No steps logged yet.</div>;

  const steps = data.map((d) => d.step);
  const xMin = Math.min(...steps);
  const xMax = Math.max(...steps);
  const xSpan = xMax - xMin || 1;

  const allValues = series.flatMap((s) => data.map((d) => d[s.key]).filter((v) => typeof v === "number"));
  let yMin = Math.min(...allValues);
  let yMax = Math.max(...allValues);
  if (yMin === yMax) {
    yMin -= 1;
    yMax += 1;
  }
  const yPad = (yMax - yMin) * 0.08;
  yMin -= yPad;
  yMax += yPad;

  const xToPx = (x) => PAD_L + ((x - xMin) / xSpan) * (WIDTH - PAD_L - PAD_R);
  const yToPx = (y) => HEIGHT - PAD_B - ((y - yMin) / (yMax - yMin)) * (HEIGHT - PAD_T - PAD_B);

  function handleMove(e) {
    const rect = wrapRef.current.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * WIDTH;
    const targetX = xMin + ((relX - PAD_L) / (WIDTH - PAD_L - PAD_R)) * xSpan;
    let nearest = data[0];
    let bestDist = Infinity;
    for (const d of data) {
      const dist = Math.abs(d.step - targetX);
      if (dist < bestDist) {
        bestDist = dist;
        nearest = d;
      }
    }
    setHoverStep(nearest);
  }

  const yTicks = [yMin + (yMax - yMin) * 0.1, (yMin + yMax) / 2, yMax - (yMax - yMin) * 0.1];

  return (
    <div>
      {series.length > 1 && (
        <div className="legend">
          {series.map((s) => (
            <span className="legend-item" key={s.key}>
              <span className="legend-swatch" style={{ background: s.color }} />
              {s.name}
            </span>
          ))}
        </div>
      )}
      <div ref={wrapRef} style={{ position: "relative" }}>
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          width="100%"
          height={HEIGHT}
          onPointerMove={handleMove}
          onPointerLeave={() => setHoverStep(null)}
          style={{ display: "block", cursor: "crosshair" }}
        >
          {yTicks.map((t, i) => (
            <g key={i}>
              <line x1={PAD_L} x2={WIDTH - PAD_R} y1={yToPx(t)} y2={yToPx(t)} stroke="var(--gridline)" strokeWidth="1" />
              <text x={PAD_L - 6} y={yToPx(t) + 3} fontSize="9" fill="var(--text-muted)" textAnchor="end">
                {yFormat(t)}
              </text>
            </g>
          ))}
          <line x1={PAD_L} x2={WIDTH - PAD_R} y1={HEIGHT - PAD_B} y2={HEIGHT - PAD_B} stroke="var(--axis)" strokeWidth="1" />
          <text x={PAD_L} y={HEIGHT - 6} fontSize="9" fill="var(--text-muted)">
            step {xMin}
          </text>
          <text x={WIDTH - PAD_R} y={HEIGHT - 6} fontSize="9" fill="var(--text-muted)" textAnchor="end">
            step {xMax}
          </text>

          {series.map((s) => {
            const points = data
              .filter((d) => typeof d[s.key] === "number")
              .map((d) => `${xToPx(d.step)},${yToPx(d[s.key])}`)
              .join(" ");
            const last = [...data].reverse().find((d) => typeof d[s.key] === "number");
            return (
              <g key={s.key}>
                <polyline points={points} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
                {last && (
                  <circle cx={xToPx(last.step)} cy={yToPx(last[s.key])} r="4" fill={s.color} stroke="var(--surface-1)" strokeWidth="2" />
                )}
              </g>
            );
          })}

          {hoverStep && (
            <line
              x1={xToPx(hoverStep.step)}
              x2={xToPx(hoverStep.step)}
              y1={PAD_T}
              y2={HEIGHT - PAD_B}
              stroke="var(--axis)"
              strokeWidth="1"
            />
          )}
        </svg>
        {hoverStep && (
          <HoverTooltip
            tooltip={{
              x: wrapRef.current.getBoundingClientRect().left + xToPx(hoverStep.step) * (wrapRef.current.getBoundingClientRect().width / WIDTH),
              y: wrapRef.current.getBoundingClientRect().top + 20,
              rows: [
                { value: `step ${hoverStep.step}`, label: "" },
                ...series
                  .filter((s) => typeof hoverStep[s.key] === "number")
                  .map((s) => ({ value: yFormat(hoverStep[s.key]), label: s.name })),
              ],
            }}
          />
        )}
      </div>
    </div>
  );
}
