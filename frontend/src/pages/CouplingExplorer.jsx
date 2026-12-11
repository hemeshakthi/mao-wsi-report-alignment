import { useEffect, useState } from "react";
import { api } from "../api";
import { useApi } from "../hooks/useApi";
import { Loading, UnavailablePanel, ErrorPanel } from "../components/StatusStates";
import { Heatmap } from "../components/Heatmap";

export default function CouplingExplorer() {
  const pairs = useApi(() => api.getAvailablePairs(), []);
  const [selectedPair, setSelectedPair] = useState(null); // { patient_id, slide_id }
  const [phraseIndex, setPhraseIndex] = useState(0);

  useEffect(() => {
    if (pairs.data?.pairs?.length && !selectedPair) {
      const first = pairs.data.pairs[0];
      setSelectedPair({ patient_id: first.patient_id, slide_id: first.slide_id });
    }
  }, [pairs.data, selectedPair]);

  const phrases = useApi(
    () => api.getPhrases(selectedPair.patient_id, selectedPair.slide_id),
    [selectedPair?.patient_id, selectedPair?.slide_id],
    !!selectedPair
  );

  useEffect(() => {
    setPhraseIndex(0);
  }, [selectedPair?.patient_id, selectedPair?.slide_id]);

  const coupling = useApi(
    () => api.postCoupling(selectedPair.patient_id, selectedPair.slide_id, phraseIndex),
    [selectedPair?.patient_id, selectedPair?.slide_id, phraseIndex],
    !!selectedPair
  );

  const attention = useApi(
    () => api.postBaselineAttention(selectedPair.patient_id, selectedPair.slide_id),
    [selectedPair?.patient_id, selectedPair?.slide_id],
    !!selectedPair
  );

  return (
    <div>
      <div className="card">
        <h2>Coupling explorer</h2>
        <p className="card-note" style={{ marginBottom: 16 }}>
          Pick a real WSI-report pair and a real report sentence from the evaluation set. The left heatmap is MAO's
          transport mass pi*(.,phrase) for that exact sentence, computed live (POST /inference/coupling) against a
          real trained checkpoint. The right heatmap is Baseline A's pooled-attention weight over the same patches,
          also computed live (POST /inference/baseline-attention). Baseline A's attention pools patches into ONE
          vector regardless of which phrase is selected, so it does not change when you pick a different sentence --
          that phrase-blindness is exactly the limitation MAO's patch-phrase coupling is built to fix (System Specification Sections 3.2, 8).
        </p>

        {pairs.loading && <Loading label="Loading cached WSI-report pairs..." />}
        {pairs.error && <ErrorPanel error={pairs.error} />}
        {pairs.data && pairs.data.pairs.length === 0 && (
          <UnavailablePanel
            title="No cached WSI-report pairs yet"
            message="data/cache/embeddings/index.json is empty -- run the Phase 3 feature-extraction pipeline against at least one real slide-report pair first."
          />
        )}

        {pairs.data && pairs.data.pairs.length > 0 && (
          <div className="controls-row">
            <label className="field">
              WSI-report pair
              <select
                value={selectedPair ? `${selectedPair.patient_id}::${selectedPair.slide_id}` : ""}
                onChange={(e) => {
                  const [patient_id, slide_id] = e.target.value.split("::");
                  setSelectedPair({ patient_id, slide_id });
                }}
              >
                {pairs.data.pairs.map((p) => (
                  <option key={`${p.patient_id}::${p.slide_id}`} value={`${p.patient_id}::${p.slide_id}`}>
                    {p.patient_id} / {p.slide_id} ({p.num_patches} patches, {p.num_phrases} phrases)
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              Report sentence
              {phrases.loading && <span className="loading-panel" style={{ padding: 0 }}>loading...</span>}
              {phrases.error && <ErrorPanel error={phrases.error} />}
              {phrases.data && (
                <select value={phraseIndex} onChange={(e) => setPhraseIndex(Number(e.target.value))}>
                  {phrases.data.phrase_texts.map((text, i) => (
                    <option key={i} value={i}>
                      {text}
                    </option>
                  ))}
                </select>
              )}
            </label>
          </div>
        )}
      </div>

      {selectedPair && (
        <div className="grid-2">
          <div className="card">
            <h3>MAO -- transport mass pi*(., phrase)</h3>
            {coupling.loading && <Loading label="Running live MAO inference..." />}
            {coupling.error && (
              <ErrorPanel
                error={{
                  ...coupling.error,
                  message:
                    coupling.error.status === 404
                      ? "No trained MAO checkpoint/run found for this pair yet."
                      : coupling.error.message,
                }}
              />
            )}
            {coupling.data && (
              <>
                <p className="card-note">
                  "{coupling.data.phrase_text}" -- run {coupling.data.run_id}, checkpoint {coupling.data.checkpoint}
                  , epsilon={coupling.data.epsilon}, tau1={coupling.data.tau1}, tau2={coupling.data.tau2}
                </p>
                <Heatmap patchCoordinates={coupling.data.patch_coordinates} values={coupling.data.transport_mass} />
              </>
            )}
          </div>

          <div className="card">
            <h3>Baseline A -- pooled-attention weight (phrase-agnostic)</h3>
            {attention.loading && <Loading label="Running live Baseline A inference..." />}
            {attention.error && (
              <ErrorPanel
                error={{
                  ...attention.error,
                  message:
                    attention.error.status === 404
                      ? "No trained Baseline A checkpoint/run found for this pair yet."
                      : attention.error.message,
                }}
              />
            )}
            {attention.data && (
              <>
                <p className="card-note">
                  run {attention.data.run_id}, checkpoint {attention.data.checkpoint} -- identical for every phrase
                  selection above
                </p>
                <Heatmap patchCoordinates={attention.data.patch_coordinates} values={attention.data.attention_weights} />
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
