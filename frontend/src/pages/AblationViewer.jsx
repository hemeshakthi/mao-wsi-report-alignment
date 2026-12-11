import { api } from "../api";
import { useApi } from "../hooks/useApi";
import { Loading, UnavailablePanel, ErrorPanel } from "../components/StatusStates";
import { DivergingCIBar } from "../components/BarChart";
import { StatGrid, RawJson } from "../components/StatGrid";

function AblationArtifact({ title, note, artifact }) {
  return (
    <div className="card">
      <h3>{title}</h3>
      {note && <p className="card-note">{note}</p>}
      {artifact.available ? (
        <>
          <StatGrid data={artifact.data} />
          <RawJson data={artifact.data} />
        </>
      ) : (
        <UnavailablePanel message={artifact.message} />
      )}
    </div>
  );
}

export default function AblationViewer() {
  const ablations = useApi(() => api.getAblationResults(), []);
  const retrieval = useApi(() => api.getRetrievalResults("test"), []);

  return (
    <div>
      <div className="card">
        <h2>Ablations</h2>
        <p className="card-note" style={{ marginBottom: 0 }}>
          System Specification Section 8's exactly-three frozen ablations -- not a hyperparameter sweep. Each tests one specific
          design decision in isolation.
        </p>
      </div>

      {ablations.loading && <Loading />}
      {ablations.error && <ErrorPanel error={ablations.error} />}

      {ablations.data && (
        <>
          <div className="card">
            <h3>Ablation 1 -- MAO vs. Baseline A (tests the objective itself)</h3>
            <p className="card-note">{ablations.data.ablation1_mao_vs_baseline_a}</p>
            {retrieval.loading && <Loading />}
            {retrieval.error && <ErrorPanel error={retrieval.error} />}
            {retrieval.data &&
              (retrieval.data.mao_vs_baseline_a_bootstrap.available ? (
                <DivergingCIBar
                  label="Recall@1 difference (MAO - Baseline A), paired bootstrap, test split"
                  observedDifference={retrieval.data.mao_vs_baseline_a_bootstrap.data.observed_difference}
                  ciLower={retrieval.data.mao_vs_baseline_a_bootstrap.data.ci_lower}
                  ciUpper={retrieval.data.mao_vs_baseline_a_bootstrap.data.ci_upper}
                  significant={retrieval.data.mao_vs_baseline_a_bootstrap.data.significant}
                />
              ) : (
                <UnavailablePanel message={retrieval.data.mao_vs_baseline_a_bootstrap.message} />
              ))}
          </div>

          <AblationArtifact
            title="Ablation 2 -- unbalanced MAO vs. forced-balanced MAO"
            note="Tests whether Axiom A5 (mass flexibility) is doing real work."
            artifact={ablations.data.ablation2_unbalanced_vs_forced_balanced}
          />

          <AblationArtifact
            title="Ablation 3 -- annealed epsilon vs. fixed epsilon"
            note="Tests whether the Section 5 epsilon-annealing schedule matters."
            artifact={ablations.data.ablation3_annealed_vs_fixed_epsilon}
          />

          <div className="card">
            <h3>Faithfulness ablation</h3>
            <UnavailablePanel message={ablations.data.faithfulness_ablation.message} />
          </div>
        </>
      )}
    </div>
  );
}
