// Each preview owns one bounded request so a stalled view cannot block the others.
const previews = new Map();
const FRAME_PERIOD_MS = 100;
const RETRY_MS = 500;
const FRAME_TIMEOUT_MS = 1200;

export function stopLiveCameraPreviews() {
  for (const preview of previews.values()) {
    preview.request?.abort();
    clearTimeout(preview.next);
    if (preview.url) URL.revokeObjectURL(preview.url);
  }
  previews.clear();
}

export function startLiveCameraPreview(image, label, key) {
  const preview = { request: null, next: null, url: null };
  previews.set(image, preview);
  const active = () => previews.get(image) === preview && image.isConnected;
  function setStatus(message) {
    label.textContent = message ? `${key} · ${message}` : key;
    label.classList.toggle("cam-stale", Boolean(message));
  }
  async function refresh() {
    if (!active()) return;
    const started = performance.now();
    const request = new AbortController();
    preview.request = request;
    const timeout = setTimeout(() => request.abort(), FRAME_TIMEOUT_MS);
    let retry = false;
    try {
      const response = await fetch(`/api/camera_snapshot/${encodeURIComponent(key)}`, {
        cache: "no-store", signal: request.signal,
      });
      if (!response.ok) {
        if (active()) setStatus(response.status === 503 ? "NO FRESH FRAME" : "RECONNECTING");
        retry = true;
        return;
      }
      const blob = await response.blob();
      if (!active() || request.signal.aborted) return;
      const previous = preview.url;
      preview.url = URL.createObjectURL(blob);
      image.src = preview.url;
      if (previous) URL.revokeObjectURL(previous);
      setStatus("");
    } catch (error) {
      if (active()) setStatus("RECONNECTING");
      retry = true;
    } finally {
      clearTimeout(timeout);
      preview.request = null;
      if (active()) {
        const delay = retry ? RETRY_MS : Math.max(0, FRAME_PERIOD_MS - (performance.now() - started));
        preview.next = setTimeout(refresh, delay);
      }
    }
  }
  setStatus("CONNECTING");
  void refresh();
}
