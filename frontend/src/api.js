// Every function here is a real HTTP call against the Phase 8 backend -- nothing in this module
// returns synthesized data. VITE_API_BASE_URL lets a built (non-dev-server) deployment point at a
// backend on a different origin; in dev, relative paths go through vite.config.js's proxy.
const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

class ApiError extends Error {
  constructor(message, status, detail) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, options);
  } catch (networkError) {
    throw new ApiError(
      `Could not reach the backend at ${API_BASE || "(same origin)"}${path}. ` +
        "Is `uvicorn backend.main:app` running?",
      0,
      networkError.message
    );
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail ?? JSON.stringify(body);
    } catch {
      // response body wasn't JSON -- fall back to statusText
    }
    throw new ApiError(`${path} failed (${response.status})`, response.status, detail);
  }
  return response.json();
}

export const api = {
  getRetrievalResults: (split = "test") => request(`/results/retrieval?split=${encodeURIComponent(split)}`),
  getCorrespondenceResults: () => request("/results/correspondence"),
  getAblationResults: () => request("/results/ablations"),
  getTrainingDiagnostics: (runId) =>
    request(`/results/training-diagnostics${runId ? `?run_id=${encodeURIComponent(runId)}` : ""}`),
  getAvailablePairs: () => request("/inference/available-pairs"),
  getPhrases: (patientId, fileUuid) =>
    request(`/inference/phrases?patient_id=${encodeURIComponent(patientId)}&file_uuid=${encodeURIComponent(fileUuid)}`),
  postCoupling: (patientId, fileUuid, phraseIndex, runId) =>
    request("/inference/coupling", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_id: patientId,
        file_uuid: fileUuid,
        phrase_index: phraseIndex,
        ...(runId ? { run_id: runId } : {}),
      }),
    }),
  postBaselineAttention: (patientId, fileUuid, runId) =>
    request("/inference/baseline-attention", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_id: patientId,
        file_uuid: fileUuid,
        ...(runId ? { run_id: runId } : {}),
      }),
    }),
};

export { ApiError };
