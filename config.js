// Model + library locations. I could NOT verify these URLs from my sandbox (no network). Open each in Safari once to confirm.
export const CFG = {
  ORT_BASE: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/',
  MP4BOX: 'https://cdn.jsdelivr.net/npm/mp4box@0.5.2/dist/mp4box.all.min.js',
  MUXER: 'https://cdn.jsdelivr.net/npm/mp4-muxer@5.1.3/+esm',
  DET_URL: 'https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/det_10g.onnx',
  REC_URL: 'https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx',
  // fp16 (~265 MB) is the only size with a realistic chance on iPhone. fp32 (~554 MB) will very likely crash the tab:
  SWAP_URL: 'https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx',
  EMAP_URL: 'https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx', // only its last 4 MB is read
  MAX_SIDE: 1280,       // output long side (memory/speed)
  MAX_SECONDS: 32,
  DET_THRESH: 0.5,
  DET_SIZE: 480,        // detector input (multiple of 32). 640 = more accurate, slower; falls back to 640 if rejected
  BITRATE_PER_PIXEL: 0.2
};
