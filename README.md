# Consent Face Swap (iPhone Safari, on-device)

## Deploy from an iPhone (free)
1. Save all files from this folder to the Files app (keep them flat, no subfolders).
2. In Safari open github.com, sign up/in, tap + > New repository (public or private), then "Add file > Upload files" and pick every file.
3. In Safari open app.netlify.com, sign up with GitHub, Add new project > Import from Git > your repo. Build command: empty. Publish directory: `.` > Deploy.
4. Open your *.netlify.app address in Safari > Share > Add to Home Screen.
5. First run downloads ~450 MB of models over Wi-Fi (cached in the browser, not on any server).

## Known limits
- Only the single best-scoring face per frame is swapped. Swap quality is capped by the 128x128 model (no enhancer).
- Needs iOS 17+ / Safari with WebGPU (iOS 26 recommended). Without WebGPU it falls back to WASM, which is impractically slow and likely to crash.
- Audio is copied losslessly (AAC); tiny A/V offsets are possible if the source MP4 uses edit lists.
- inswapper / InsightFace weights are licensed for non-commercial research use only. Fine for personal use; do not run this as a public service.
- Netlify's free plan is now credit-based; light personal use is fine, but "unlimited" is not guaranteed by Netlify.
