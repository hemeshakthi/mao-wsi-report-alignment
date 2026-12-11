import { useState } from "react";
import { api } from "../api";
import { useApi } from "../hooks/useApi";
import { Loading, UnavailablePanel, ErrorPanel } from "../components/StatusStates";
import { LineChart } from "../components/LineChart";
import { RawJson } from "../components/StatGrid";

// System Specification Section 7 Stage G's real, known metrics.jsonl field names (src/learning/training_engine.py).
// Grouped only where units genuinely match (marginal violation to mu vs. nu) -- otherwise kept as
// separate small-multiple charts per the "never a dual-axis chart" rule.
const CHART_SPECS = [
  { title: "Loss", series: [{ key: "loss", name: "loss", color: "var(--series-1)" }] },
  {
    title: "Coupling entropy (G2)",
    series: [{ key: "coupling_entropy_mean", name: "coupling entropy (mean)", color: "var(--series-1)" }],
  },
  {
    title: "Coupling sparsity (G2)",
    series: [{ key: "coupling_sparsity_mean", name: "coupling sparsity (mean)", color: "var(--series-3)" }],
  },
  {
    title: "Marginal violation (G3)",
    series: [
      { key: "marginal_violation_mu_mean", name: "KL(pi*1 || mu)", color: "var(--series-1)" },
      { key: "marginal_violation_nu_mean", name: "KL(pi*^T 1 || nu)", color: "var(--series-2)" },
    ],
  },
  {
    title: "Sinkhorn converged fraction",
    series: [{ key: "sinkhorn_converged_fraction", name: "converged fraction", color: "var(--series-3)" }],
  },
  { title: "Epsilon (annealing schedule)", series: [{ key: "epsilon", name: "epsilon", color: "var(--series-2)" }] },
  { title: "Learning rate", series: [{ key: "learning_rate", name: "learning rate", color: "var(--series-4)" }] },
  { title: "G1 consistency-probe gap", series: [{ key: "g1_gap", name: "g1 gap", color: "var(--series-1)" }] },
];

function extraNumericSeries(records) {
  const known = new Set(["step", ...CHART_SPECS.flatMap((s) => s.series.map((x) => x.key))]);
  const keys = new Set();
  for (const r of records) {
    for (const [k, v] of Object.entries(r)) {
      if (!known.has(k) && typeof v === "number") keys.add(k);
    }
  }
  return [...keys].map((key) => ({ title: key.replace(/_/g, " "), series: [{ key, name: key, color: "var(--series-1)" }] }));
}

export default function TrainingDiagnostics() {
  const [runIdInput, setRunIdInput] = useState("");
  const [runId, setRunId] = useState(undefined);
  const diagnostics = useApi(() => api.getTrainingDiagnostics(runId), [runId]);

  return (
    <div>
      <div className="card">
        <h2>Training diagnostics</h2>
        <p className="card-note">
          Real coupling-entropy/sparsity/marginal-violation curves logged every step during training (System Specification Section 7, Stage G2/G3), read live from results/logs/. Defaults to the most recent MAO run.
        </p>
        <div className="controls-row" style={{ marginBottom: 0 }}>
          <label className="field">
            run_id (optional)
            <input
              type="text"
              placeholder="e.g. mao_run_20260601T000000"
              value={runIdInput}
              onChange={(e) => setRunIdInput(e.target.value)}
            />
          </label>
          <button onClick={() => setRunId(runIdInput.trim() || undefined)}>Load</button>
          {runId && (
            <button
              onClick={() => {
                setRunId(undefined);
                setRunIdInput("");
              }}
            >
              Reset to latest
            </button>
          )}
        </div>
      </div>

      {diagnostics.loading && <Loading />}
      {diagnostics.error && <ErrorPanel error={diagnostics.error} />}

      {diagnostics.data && !diagnostics.data.available && (
        <UnavailablePanel
          title={diagnostics.data.run_id ? `No diagnostics for run "${diagnostics.data.run_id}"` : "No training runs yet"}
          message={diagnostics.data.message}
        />
      )}

      {diagnostics.data?.available && (
        <>
          <p className="card-note">
            run <strong style={{ color: "var(--text-primary)" }}>{diagnostics.data.run_id}</strong> --{" "}
            {diagnostics.data.data.length} logged steps
          </p>
          <div className="grid-2">
            {[...CHART_SPECS, ...extraNumericSeries(diagnostics.data.data)]
              .filter((spec) => diagnostics.data.data.some((r) => spec.series.some((s) => typeof r[s.key] === "number")))
              .map((spec) => (
                <div className="card" key={spec.title}>
                  <h3>{spec.title}</h3>
                  <LineChart data={diagnostics.data.data} series={spec.series} />
                </div>
              ))}
          </div>
          <RawJson data={diagnostics.data.data} label="raw metrics.jsonl records" />
        </>
      )}
    </div>
  );
}
