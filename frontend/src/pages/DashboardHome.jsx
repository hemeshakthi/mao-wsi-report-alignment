import { useState } from "react";
import { api } from "../api";
import { useApi } from "../hooks/useApi";
import { Loading, UnavailablePanel, ErrorPanel, CaveatBanner } from "../components/StatusStates";
import { BarChart, DivergingCIBar } from "../components/BarChart";
import { StatGrid, RawJson } from "../components/StatGrid";

const K_VALUES = [1, 5, 10];
const SYSTEM_META = [
  { key: "mao", name: "MAO", color: "var(--series-1)" },
  { key: "baseline_a", name: "Baseline A (attn. InfoNCE)", color: "var(--series-2)" },
  { key: "baseline_b", name: "Baseline B (MGPath)", color: "var(--series-3)" },
  { key: "baseline_c", name: "Baseline C", color: "var(--series-4)" },
];

function buildGroups(systems, direction, directionLabel) {
  return K_VALUES.map((k) => ({
    label: `${directionLabel} -- Recall@${k}`,
    bars: SYSTEM_META.map((sys) => {
      const artifact = systems[sys.key];
      const value = artifact?.available ? artifact.data?.[direction]?.[String(k)] : null;
      return {
        key: sys.key,
        name: sys.name,
        color: sys.color,
        available: artifact?.available && value != null,
        value,
        message: artifact?.message,
      };
    }),
  }));
}

export default function DashboardHome() {
  const [split, setSplit] = useState("test");
  const retrieval = useApi(() => api.getRetrievalResults(split), [split]);
  const correspondence = useApi(() => api.getCorrespondenceResults(), []);

  return (
    <div>
      <div className="card">
        <h2>The research gap, and MAO's answer</h2>
        <p className="card-note" style={{ marginBottom: 0 }}>
          Pathology vision-language models learn only from whole-slide-to-whole-report supervision, because their
          InfoNCE objective needs point-level positive pairs that this data doesn't provide (System Specification Section 1).
          The Measure Alignment Objective (MAO) replaces point-level InfoNCE with an entropic <em>unbalanced</em>{" "}
          optimal-transport discrepancy between the patch measure and the phrase measure of a slide-report pair,
          recovering a real patch-phrase correspondence as a byproduct (Section 3). The charts below are the direct
          empirical test of that claim, read live from this run's real evaluation outputs -- not illustrative
          numbers.
        </p>
      </div>

      <div className="card">
        <h2>Retrieval -- Recall@1/5/10, both directions</h2>
        <p className="card-note">System Specification Section 8's primary metric. Split:</p>
        <div className="controls-row" style={{ marginTop: -10 }}>
          <label className="field">
            <select value={split} onChange={(e) => setSplit(e.target.value)}>
              <option value="test">test</option>
              <option value="val">val</option>
            </select>
          </label>
        </div>

        {retrieval.loading && <Loading />}
        {retrieval.error && <ErrorPanel error={retrieval.error} />}
        {retrieval.data && (
          <>
            <div className="grid-2">
              <div>
                <BarChart groups={buildGroups(retrieval.data.systems, "image_to_text", "Image to text")} />
              </div>
              <div>
                <BarChart groups={buildGroups(retrieval.data.systems, "text_to_image", "Text to image")} />
              </div>
            </div>

            {retrieval.data.systems.baseline_c?.available === false && (
              <UnavailablePanel title="Baseline C" message={retrieval.data.systems.baseline_c.message} />
            )}

            <h3 style={{ marginTop: 20 }}>MAO vs. Baseline A -- bootstrap CI on the difference (Recall@1)</h3>
            {retrieval.data.mao_vs_baseline_a_bootstrap.available ? (
              <DivergingCIBar
                label="Recall@1 difference (MAO - Baseline A), paired bootstrap"
                observedDifference={retrieval.data.mao_vs_baseline_a_bootstrap.data.observed_difference}
                ciLower={retrieval.data.mao_vs_baseline_a_bootstrap.data.ci_lower}
                ciUpper={retrieval.data.mao_vs_baseline_a_bootstrap.data.ci_upper}
                significant={retrieval.data.mao_vs_baseline_a_bootstrap.data.significant}
              />
            ) : (
              <UnavailablePanel message={retrieval.data.mao_vs_baseline_a_bootstrap.message} />
            )}
          </>
        )}
      </div>

      <div className="card">
        <h2>Correspondence recovery (pointing-game accuracy)</h2>
        {correspondence.loading && <Loading />}
        {correspondence.error && <ErrorPanel error={correspondence.error} />}
        {correspondence.data && (
          <>
            <CaveatBanner>{correspondence.data.underpowered_caveat}</CaveatBanner>
            {correspondence.data.accuracy.available ? (
              <>
                <StatGrid data={correspondence.data.accuracy.data} />
                <RawJson data={correspondence.data.accuracy.data} label="raw pointing-game accuracy data" />
              </>
            ) : (
              <UnavailablePanel message={correspondence.data.accuracy.message} />
            )}

            <div className="grid-2" style={{ marginTop: 16 }}>
              <div>
                <h3>H1: MAO advantage vs. correspondence heterogeneity</h3>
                {correspondence.data.h1_correlation.available ? (
                  <StatGrid data={correspondence.data.h1_correlation.data} />
                ) : (
                  <UnavailablePanel message={correspondence.data.h1_correlation.message} />
                )}
              </div>
              <div>
                <h3>H2: accuracy vs. decreasing epsilon</h3>
                {correspondence.data.h2_correlation.available ? (
                  <StatGrid data={correspondence.data.h2_correlation.data} />
                ) : (
                  <UnavailablePanel message={correspondence.data.h2_correlation.message} />
                )}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
