import { useEffect, useRef, useState } from "react";
import { HoverTooltip } from "./HoverTooltip";

// Sequential blue ramp (dataviz skill palette.md), stepped stops interpolated linearly in RGB --
// magnitude only, never identity, per the "sequential = one hue, light->dark" rule.
const SEQ_STOPS = [
  "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
  "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
];

function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function seqColor(t) {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (SEQ_STOPS.length - 1);
  const i = Math.floor(scaled);
  const frac = scaled - i;
  const a = hexToRgb(SEQ_STOPS[i]);
  const b = hexToRgb(SEQ_STOPS[Math.min(i + 1, SEQ_STOPS.length - 1)]);
  const mix = a.map((v, k) => Math.round(v + (b[k] - v) * frac));
  return `rgb(${mix[0]}, ${mix[1]}, ${mix[2]})`;
}

// Canvas-based patch heatmap: WSI patches at their real level-0 (x, y) coordinates, colored by a
// real per-patch magnitude (MAO transport mass for one phrase, or Baseline A's attention weight).
// No WSI thumbnail is composited underneath -- System Specification Section 10 never persists raw slide
// pixels, only cached embeddings/coordinates, so this coordinate-space rendering is the honest
// option (an overlay image would have to be fabricated).
export function Heatmap({ patchCoordinates, values, size = 340, emptyMessage }) {
  const canvasRef = useRef(null);
  const [tooltip, setTooltip] = useState(null);
  const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;

  const n = patchCoordinates?.length ?? 0;
  const vMin = n ? Math.min(...values) : 0;
  const vMax = n ? Math.max(...values) : 1;
  const span = vMax - vMin || 1;

  const bounds = useRef({ minX: 0, minY: 0, scale: 1, cell: 6 });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || n === 0) return;
    const ctx = canvas.getContext("2d");
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    canvas.style.width = `${size}px`;
    canvas.style.height = `${size}px`;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, size, size);

    const xs = patchCoordinates.map((c) => c[0]);
    const ys = patchCoordinates.map((c) => c[1]);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const spanX = maxX - minX || 1;
    const spanY = maxY - minY || 1;
    const padding = 12;
    const usable = size - padding * 2;
    const scale = usable / Math.max(spanX, spanY);
    const cell = Math.max(3, Math.min(18, usable / Math.sqrt(n) / 1.4));
    bounds.current = { minX, minY, scale, cell, padding, spanX, spanY, usable };

    for (let i = 0; i < n; i++) {
      const [x, y] = patchCoordinates[i];
      const px = padding + (x - minX) * scale;
      const py = padding + (y - minY) * scale;
      const t = (values[i] - vMin) / span;
      ctx.fillStyle = seqColor(t);
      ctx.fillRect(px - cell / 2, py - cell / 2, cell, cell);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [patchCoordinates, values, size, dpr, n]);

  function handlePointerMove(e) {
    if (n === 0) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const { minX, minY, scale, padding } = bounds.current;

    // nearest-point layer (dataviz skill: dense scatter needs "closest", not dead-center)
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 0; i < n; i++) {
      const [x, y] = patchCoordinates[i];
      const px = padding + (x - minX) * scale;
      const py = padding + (y - minY) * scale;
      const d = (px - mx) ** 2 + (py - my) ** 2;
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    if (bestIdx === -1 || bestDist > 20 ** 2) {
      setTooltip(null);
      return;
    }
    setTooltip({
      x: e.clientX,
      y: e.clientY,
      rows: [
        { value: values[bestIdx].toFixed(5), label: "value" },
        { value: `(${patchCoordinates[bestIdx][0]}, ${patchCoordinates[bestIdx][1]})`, label: "patch coordinate (level-0 px)" },
      ],
    });
  }

  if (n === 0) {
    return <div className="unavailable-panel">{emptyMessage || "No patch data to render."}</div>;
  }

  return (
    <div>
      <canvas
        ref={canvasRef}
        style={{ borderRadius: 8, background: "var(--surface-2)", cursor: "crosshair" }}
        onPointerMove={handlePointerMove}
        onPointerLeave={() => setTooltip(null)}
      />
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 8, fontSize: 11, color: "var(--text-muted)" }}>
        <span>{vMin.toFixed(4)}</span>
        <div
          style={{
            height: 8,
            flex: 1,
            borderRadius: 4,
            background: `linear-gradient(to right, ${SEQ_STOPS.join(",")})`,
          }}
        />
        <span>{vMax.toFixed(4)}</span>
      </div>
      <HoverTooltip tooltip={tooltip} />
    </div>
  );
}
