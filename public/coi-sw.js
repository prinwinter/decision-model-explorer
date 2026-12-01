/*
 * Cross-origin isolation service worker for static hosts (GitHub Pages can't set headers).
 *
 * Adds COOP/COEP headers to same-origin responses so the page becomes
 * `crossOriginIsolated`, which unlocks SharedArrayBuffer and therefore multi-threaded
 * ONNX Runtime WASM (≈3-4× faster CPU inference). COEP "credentialless" keeps
 * cross-origin fonts/stylesheets and the CORS model download working. Browsers that
 * don't support "credentialless" simply stay non-isolated (single-threaded) — nothing breaks.
 * Same idea as https://github.com/gzuidhof/coi-serviceworker (MIT).
 */
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  if (new URL(req.url).origin !== self.location.origin) return; // never touch cross-origin traffic
  event.respondWith(
    fetch(req).then((res) => {
      if (res.status === 0 || res.type === 'opaque') return res;
      const headers = new Headers(res.headers);
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
      headers.set('Cross-Origin-Resource-Policy', 'same-origin');
      return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
    }),
  );
});
