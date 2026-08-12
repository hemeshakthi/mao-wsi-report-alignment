import { useEffect, useRef, useState } from "react";

// Generic fetch-lifecycle hook: calls `fetcher` (an async function returning real backend data)
// whenever `deps` changes, tracking loading/error/data state. `fetcher` is skipped entirely when
// `enabled` is false, so callers can wait on user input (e.g. a selected patient) before firing.
export function useApi(fetcher, deps, enabled = true) {
  const [state, setState] = useState({ loading: enabled, error: null, data: null });
  const requestId = useRef(0);

  useEffect(() => {
    if (!enabled) {
      setState({ loading: false, error: null, data: null });
      return;
    }
    const id = ++requestId.current;
    setState((prev) => ({ ...prev, loading: true, error: null }));
    fetcher()
      .then((data) => {
        if (requestId.current === id) setState({ loading: false, error: null, data });
      })
      .catch((error) => {
        if (requestId.current === id) setState({ loading: false, error, data: null });
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  return state;
}
