// Smart Crop AI service worker (v14) - basic cache
const CACHE = "smart-crop-ai-v14";
const ASSETS = ["/static/style.css", "/manifest.json",
  "/static/icons/icon-192.png", "/static/icons/icon-512.png"];
self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(ASSETS)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((keys) => Promise.all(
    keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return;
  const url = new URL(e.request.url);
  if (url.pathname.startsWith("/static/") || url.pathname === "/manifest.json") {
    e.respondWith(caches.match(e.request).then((hit) => hit || fetch(e.request).then((resp) => {
      const copy = resp.clone();
      caches.open(CACHE).then((c) => c.put(e.request, copy));
      return resp;
    })));
    return;
  }
  // Pages: network-first so login/results are always fresh.
  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));
});
