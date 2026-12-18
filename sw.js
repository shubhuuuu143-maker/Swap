const C='app-v2',SHELL=['./','index.html','app.js','config.js','manifest.webmanifest','icon-180.png'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(C).then(c=>c.addAll(SHELL)));self.skipWaiting()});
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k.startsWith('app-')&&k!==C).map(k=>caches.delete(k)))).then(()=>clients.claim())));
const put=(rq,r)=>{if(r.ok){const k=r.clone();caches.open(C).then(c=>c.put(rq,k))}return r};
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);
 if(e.request.method!=='GET'||u.hostname.includes('huggingface'))return; // models are cached by the app itself
 if(u.origin===location.origin){e.respondWith(fetch(e.request).then(r=>put(e.request,r)).catch(()=>caches.match(e.request)));return} // app files: network first
 e.respondWith(caches.match(e.request).then(h=>h||fetch(e.request).then(r=>put(e.request,r))))}); // libraries: cache first
