import {CFG} from './config.js';
const $=s=>document.querySelector(s),sleep=ms=>new Promise(r=>setTimeout(r,ms));
const P=(t,f,s)=>{$('#stage').textContent=t;if(f!=null)$('#bar').style.width=(f*100).toFixed(1)+'%';if(s!=null)$('#stat').textContent=s};
const L=t=>{$('#log').textContent+=t+'\n'};
const chk=()=>{$('#go').disabled=!($('#vid').files[0]&&$('#img').files[0]&&$('#c1').checked&&$('#c2').checked&&$('#c3').checked)};
document.querySelectorAll('input').forEach(e=>e.addEventListener('change',chk));
if('serviceWorker'in navigator)navigator.serviceWorker.register('./sw.js');
$('#go').onclick=()=>run().catch(e=>{console.error(e);P('Failed: '+(e.message||e),null);L('Error: '+(e.stack||e));$('#go').disabled=false});

let ort,MP4Box,DataStream;
const loadScript=u=>new Promise((r,j)=>{const s=document.createElement('script');s.src=u;s.onload=r;s.onerror=()=>j(new Error('Cannot load '+u));document.head.appendChild(s)});
const T112=[38.2946,51.6963,73.5318,51.5014,56.0252,71.7366,41.5493,92.3655,70.7299,92.2041],T128=T112.map(v=>v*128/112);
const f16=h=>{const s=h>>15?-1:1,e=(h>>10)&31,m=h&1023;return e===0?s*2**-14*(m/1024):e===31?(m?NaN:s*Infinity):s*2**(e-15)*(1+m/1024)};
const mkc=(w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c};

async function fetchModel(url,label){
  const c=await caches.open('models-v1');let r=await c.match(url);
  if(!r){const n=await fetch(url);if(!n.ok)throw new Error(label+': HTTP '+n.status+' ('+url+')');
    const tot=+n.headers.get('content-length')||0,rd=n.body.getReader(),parts=[];let got=0;
    for(;;){const{done,value}=await rd.read();if(done)break;parts.push(value);got+=value.length;
      P('Downloading '+label+' (first time only)',tot?got/tot:null,(got/1e6).toFixed(0)+(tot?' / '+(tot/1e6).toFixed(0):'')+' MB')}
    const blob=new Blob(parts);try{await c.put(url,new Response(blob))}catch(e){L('Cache write failed (storage quota): will re-download next time')}
    return new Uint8Array(await blob.arrayBuffer())}
  return new Uint8Array(await r.arrayBuffer());
}
// inswapper's emap is its LAST initializer (graph.initializer[-1]): a 512x512 matrix stored as raw_data (tag 4A) or float_data (tag 22).
// Match by structure, not name: tag + varint length (1048576 = fp32, 524288 = fp16) with dims 512,512 (80 04 twice) just before it.
const hx=(u,a,b)=>[...u.subarray(Math.max(0,a),b)].map(x=>x.toString(16).padStart(2,'0')).join(' ');
function findEmap(u,strict=true){let best=null,i=0;
  for(i=0;i<u.length-8;i++){const t=u[i];if(t!==0x4a&&t!==0x22)continue;
    let len=0,sh=0,p=i+1,b;do{b=u[p++];len|=(b&127)<<sh;sh+=7}while((b&128)&&sh<28);
    if(len!==1048576&&!(len===524288&&t===0x4a))continue;if(p+len>u.length)continue;
    if(strict){const w=u.subarray(Math.max(0,i-128),i);let c=0;for(let j=0;j+1<w.length;j++)if(w[j]===0x80&&w[j+1]===0x04){c++;j++}if(c<2)continue}
    best={pos:p,len,tag:t,hdr:hx(u,i-40,i+4)};i=p+len-1}
  if(!best)return null;let f;
  if(best.len===1048576)f=new Float32Array(u.slice(best.pos,best.pos+best.len).buffer);
  else f=Float32Array.from(new Uint16Array(u.slice(best.pos,best.pos+best.len).buffer),f16);
  for(let k=0;k<f.length;k+=997)if(!isFinite(f[k])||Math.abs(f[k])>50)return null;
  best.f=f;return best}
async function fetchEmap(){ // read only the tail of the fp32 file (Range request), widening if needed
  const c=await caches.open('models-v1'),key='https://emap.local/emap-v2',h=await c.match(key);if(h)return new Float32Array(await h.arrayBuffer());
  P('Fetching identity matrix (small, one time)',null,'');
  const hd=await fetch(CFG.EMAP_URL,{method:'HEAD'}),size=+hd.headers.get('content-length');
  if(!size)throw new Error('Cannot read size of '+CFG.EMAP_URL);
  for(const tail of[8,48,160]){const st=Math.max(0,size-tail*1048576);
    const r=await fetch(CFG.EMAP_URL,{headers:{Range:'bytes='+st+'-'}});
    if(r.status!==206){try{r.body.cancel()}catch(_){}throw new Error('Server ignored the Range request (HTTP '+r.status+')')}
    L('Searching last '+tail+' MB for emap');const buf=new Uint8Array(await r.arrayBuffer()),e0=findEmap(buf);const e=e0&&e0.f;if(e0)L('emap found in fp32 tail: '+e0.hdr);else{const lo=findEmap(buf,false);if(lo)L('loose candidate (dims check failed): '+lo.hdr)}
    if(e){await c.put(key,new Response(e.buffer.slice(0)));return e}}
  throw new Error('emap not found in '+CFG.EMAP_URL)}
const mk=async(b,eps)=>ort.InferenceSession.create(b,{executionProviders:eps,graphOptimizationLevel:'all'});

function sim(S,D){const n=S.length/2;let a1=0,b1=0,c1=0,d1=0;for(let i=0;i<n;i++){a1+=S[2*i];b1+=S[2*i+1];c1+=D[2*i];d1+=D[2*i+1]}
  a1/=n;b1/=n;c1/=n;d1/=n;let dot=0,cr=0,nn=0;
  for(let i=0;i<n;i++){const sx=S[2*i]-a1,sy=S[2*i+1]-b1,dx=D[2*i]-c1,dy=D[2*i+1]-d1;dot+=sx*dx+sy*dy;cr+=sx*dy-sy*dx;nn+=sx*sx+sy*sy}
  const a=dot/nn,b=cr/nn;return{a,b,tx:c1-(a*a1-b*b1),ty:d1-(b*a1+a*b1)}}
const inv=m=>{const n=m.a*m.a+m.b*m.b,a=m.a/n,b=-m.b/n;return{a,b,tx:-(a*m.tx-b*m.ty),ty:-(b*m.tx+a*m.ty)}};
const toT=(d,sz,mean,std)=>{const n=sz*sz,f=new Float32Array(3*n);for(let i=0;i<n;i++){f[i]=(d[4*i]-mean)/std;f[n+i]=(d[4*i+1]-mean)/std;f[2*n+i]=(d[4*i+2]-mean)/std}return new ort.Tensor('float32',f,[1,3,sz,sz])};
const cc={};const cropCtx=sz=>cc[sz]||(cc[sz]=(()=>{const x=mkc(sz,sz).getContext('2d',{willReadFrequently:true});x.imageSmoothingQuality='high';return x})());
function crop(src,m,sz){const x=cropCtx(sz);x.setTransform(1,0,0,1,0,0);x.clearRect(0,0,sz,sz);x.setTransform(m.a,m.b,-m.b,m.a,m.tx,m.ty);x.drawImage(src,0,0);x.setTransform(1,0,0,1,0,0);return x.getImageData(0,0,sz,sz).data}

let DS=CFG.DET_SIZE||640;const dcs={};
async function detect(det,src,W,H,thr,sz){ // SCRFD: returns 5 keypoints of the best-scoring face in src pixels
  sz=sz||DS;const dctx=dcs[sz]||(dcs[sz]=mkc(sz,sz).getContext('2d',{willReadFrequently:true}));
  dctx.fillStyle='#000';dctx.fillRect(0,0,sz,sz);const sc=Math.min(sz/W,sz/H);dctx.drawImage(src,0,0,W*sc,H*sc);
  let r;try{r=await det.run({[det.inputNames[0]]:toT(dctx.getImageData(0,0,sz,sz).data,sz,127.5,128)})}
  catch(e){if(sz===640)throw e;L('Detector rejected '+sz+'px input, falling back to 640');DS=640;return detect(det,src,W,H,thr,640)}
  const o=det.outputNames.map(n=>r[n]),g=d=>o.filter(x=>x.dims[x.dims.length-1]===d).sort((a,b)=>b.dims[b.dims.length-2]-a.dims[a.dims.length-2]);
  const S=g(1),K=g(10);let best=null;
  [8,16,32].forEach((st,k)=>{const cols=sz/st,sd=S[k].data,kp=K[k].data;
    for(let n=0;n<sd.length;n++)if(sd[n]>(best?best.s:thr)){const c=n>>1,cx=(c%cols)*st,cy=((c/cols)|0)*st,kk=[];
      for(let j=0;j<5;j++)kk.push((cx+kp[n*10+2*j]*st)/sc,(cy+kp[n*10+2*j+1]*st)/sc);best={s:sd[n],k:kk}}});
  return best&&best.k}

function demux(buf){return new Promise((res,rej)=>{const f=MP4Box.createFile(),o={v:[],a:[],f};f.onError=rej;
  f.onReady=i=>{o.vt=i.videoTracks[0];o.at=i.audioTracks[0];if(!o.vt)return rej(new Error('No video track'));
    f.setExtractionOptions(o.vt.id,'v',{nbSamples:1e9});if(o.at)f.setExtractionOptions(o.at.id,'a',{nbSamples:1e9});f.start()};
  f.onSamples=(id,u,s)=>{for(const x of s)(u==='v'?o.v:o.a).push(x)};
  buf.fileStart=0;f.appendBuffer(buf);f.flush();res(o)})}
function desc(f,id){const t=f.getTrackById(id);for(const e of t.mdia.minf.stbl.stsd.entries){const b=e.avcC||e.hvcC||e.vpcC||e.av1C;
  if(b){const s=new DataStream(undefined,0,DataStream.BIG_ENDIAN);b.write(s);return new Uint8Array(s.buffer,8)}}}
function audioCfg(f,id){const t=f.getTrackById(id),e=t.mdia.minf.stbl.stsd.entries[0];
  try{return new Uint8Array(e.esds.esd.descs[0].descs[0].data)}catch(_){return null}}

async function run(){
  $('#go').disabled=true;$('#pc').hidden=false;$('#rc').hidden=true;$('#log').textContent='';
  const vf=$('#vid').files[0],imf=$('#img').files[0];
  for(const k of['VideoDecoder','VideoEncoder','EncodedAudioChunk'])if(!(k in window))throw new Error('This Safari lacks WebCodecs ('+k+'). iOS 16.4+ required (17+ recommended).');
  let wake;try{wake=await navigator.wakeLock.request('screen')}catch(_){}
  P('Loading libraries',0.01);
  ort=await import(CFG.ORT_BASE+'ort.webgpu.min.mjs');ort.env.wasm.wasmPaths=CFG.ORT_BASE;ort.env.wasm.numThreads=1;
  await loadScript(CFG.MP4BOX);MP4Box=window.MP4Box;DataStream=window.DataStream;
  const {Muxer,ArrayBufferTarget}=await import(CFG.MUXER);
  const gpu=!!navigator.gpu;L('WebGPU: '+(gpu?'available':'NOT available -> WASM (extremely slow, likely to run out of memory)'));
  const eps=gpu?['webgpu','wasm']:['wasm'];

  // ---- source face -> identity latent (recognition model is released before the swapper loads, to save RAM)
  const bm=await createImageBitmap(imf),sc0=Math.min(1,CFG.MAX_SIDE/Math.max(bm.width,bm.height)),iw=Math.round(bm.width*sc0),ih=Math.round(bm.height*sc0);
  const ic=mkc(iw,ih);ic.getContext('2d').drawImage(bm,0,0,iw,ih);
  const det=await mk(await fetchModel(CFG.DET_URL,'face detector'),['wasm']);
  P('Finding face in image',0.02);const sk=await detect(det,ic,iw,ih,CFG.DET_THRESH,640);
  if(!sk)throw new Error('No face found in the image. Use a clear, front-facing photo.');
  const rec=await mk(await fetchModel(CFG.REC_URL,'face recognition'),['wasm']);
  P('Computing identity',0.03);
  const emb=(await rec.run({[rec.inputNames[0]]:toT(crop(ic,sim(sk,T112),112),112,127.5,127.5)}))[rec.outputNames[0]].data;
  await rec.release();
  let en=0;for(const v of emb)en+=v*v;en=Math.sqrt(en);
  let swBytes=await fetchModel(CFG.SWAP_URL,'swap model (large)');
  const em0=findEmap(swBytes);if(em0)L('emap found in swap model: len '+em0.len+' tag '+em0.tag.toString(16)+' hdr: '+em0.hdr);else L('emap not in swap model file; trying fp32 tail');
  const emap=em0?em0.f:await fetchEmap();
  const lat=new Float32Array(512);for(let j=0;j<512;j++){let s=0;for(let i=0;i<512;i++)s+=emb[i]/en*emap[i*512+j];lat[j]=s}
  let ln=0;for(const v of lat)ln+=v*v;ln=Math.sqrt(ln);for(let j=0;j<512;j++)lat[j]/=ln;
  const latT=new ort.Tensor('float32',lat,[1,512]);
  P('Initialising swap model',0.04);const sw=await mk(swBytes,eps);swBytes=null;
  L('Swap model ready on '+(gpu?'WebGPU (if the browser accepted it)':'WASM'));

  // ---- demux video
  P('Reading video',0.05);const o=await demux(await vf.arrayBuffer());const vt=o.vt,N=o.v.length;
  const aud=[];let acfg=null;if(o.at){acfg=audioCfg(o.f,o.at.id);for(const x of o.a)aud.push({d:x.data.slice(),t:x.cts*1e6/x.timescale,u:x.duration*1e6/x.timescale});o.a=null}
  const dur=vt.duration/vt.timescale;if(dur>CFG.MAX_SECONDS)throw new Error('Video is '+dur.toFixed(1)+' s; max is '+CFG.MAX_SECONDS+' s.');
  const m=vt.matrix||[1,0,0,0,1,0],rot=((Math.round(Math.atan2(m[1],m[0])*180/Math.PI)%360)+360)%360;
  const cw=vt.video.width,ch=vt.video.height,sw90=rot%180!==0,W0=sw90?ch:cw,H0=sw90?cw:ch,s=Math.min(1,CFG.MAX_SIDE/Math.max(W0,H0));
  const W=Math.round(W0*s/2)*2,H=Math.round(H0*s/2)*2,fps=N/dur;
  const cv=mkc(W,H),ctx=cv.getContext('2d');ctx.imageSmoothingQuality='high';
  const dcfg={codec:vt.codec,codedWidth:cw,codedHeight:ch,description:desc(o.f,vt.id)};o.f=null; // drop the demuxer (and its copy of the file) now that the decoder config is read
  if(!(await VideoDecoder.isConfigSupported(dcfg)).supported)throw new Error('Video codec '+vt.codec+' not decodable here.');
  let ecfg=null;for(const c of['avc1.640028','avc1.4d0028','avc1.42001f']){const t={codec:c,width:W,height:H,bitrate:Math.round(W*H*fps*CFG.BITRATE_PER_PIXEL),framerate:fps};
    if((await VideoEncoder.isConfigSupported(t)).supported){ecfg=t;break}}
  if(!ecfg)throw new Error('No H.264 encoder available at '+W+'x'+H);
  const mux=new Muxer({target:new ArrayBufferTarget(),video:{codec:'avc',width:W,height:H},
    audio:o.at?{codec:'aac',numberOfChannels:o.at.audio.channel_count,sampleRate:o.at.audio.sample_rate}:undefined,fastStart:'in-memory',firstTimestampBehavior:'offset'});
  const enc=new VideoEncoder({output:(c,md)=>mux.addVideoChunk(c,md),error:e=>{throw e}});enc.configure(ecfg);
  const q=[];const dec=new VideoDecoder({output:f=>q.push(f),error:e=>{throw e}});dec.configure(dcfg);
  const fc=mkc(128,128),fx=fc.getContext('2d'),mc=mkc(128,128),mx=mc.getContext('2d');mx.imageSmoothingQuality='high';
  const grad=mx.createRadialGradient(64,64,26,64,64,54);grad.addColorStop(0,'rgba(255,255,255,1)');grad.addColorStop(1,'rgba(255,255,255,0)');
  const od=fx.createImageData(128,128);let prev=null,prevD=null,fi=0,done=0,flushed=false,swapped=0,tDet=0,tSw=0;const t0=performance.now();
  L(`Video ${cw}x${ch} rot ${rot}° -> ${W}x${H}, ${N} frames @ ${fps.toFixed(1)} fps, codec ${vt.codec}`);

  while(done<N){
    while(fi<N&&dec.decodeQueueSize<6&&q.length<6){const x=o.v[fi++];dec.decode(new EncodedVideoChunk({type:x.is_sync?'key':'delta',timestamp:x.cts*1e6/x.timescale,duration:x.duration*1e6/x.timescale,data:x.data}))}
    if(fi===N&&!flushed){flushed=true;dec.flush().catch(()=>{})}
    if(!q.length){await sleep(4);if(flushed&&dec.decodeQueueSize===0&&!q.length&&done<N){await sleep(200);if(!q.length)break}continue}
    const fr=q.shift();ctx.save();ctx.translate(W/2,H/2);ctx.rotate(rot*Math.PI/180);ctx.drawImage(fr,-(sw90?H:W)/2,-(sw90?W:H)/2,sw90?H:W,sw90?W:H);ctx.restore();
    const ta=performance.now();let k=await detect(det,cv,W,H,CFG.DET_THRESH);tDet+=performance.now()-ta;const tb=performance.now();
    if(k){const ed=Math.hypot(k[2]-k[0],k[3]-k[1]);let mv=1; // adaptive smoothing: strong when still (removes jitter), none when moving (removes lag)
      if(prev){let ds=0;for(let j=0;j<5;j++)ds+=Math.hypot(k[2*j]-prev[2*j],k[2*j+1]-prev[2*j+1]);mv=ds/5/ed;
        if(mv<0.8){const al=Math.min(1,0.45+mv*5);k=k.map((v,i)=>v*al+prev[i]*(1-al))}}
      prev=k;const tw=prevD&&mv<0.15?0.3*(1-mv/0.15):0; // light temporal blend of the swapped face, only when the head is nearly still (reduces lip flicker)
      const mt=sim(k,T128),cd=crop(cv,mt,128),r=(await sw.run({target:toT(cd,128,0,255),source:latT}))[sw.outputNames[0]];
      if(r.type!=='float32')throw new Error('Swap model outputs '+r.type+'; need float32 I/O model.');
      let d=r.data;if(prevD&&tw>0){const b=new Float32Array(49152);for(let i=0;i<49152;i++)b[i]=d[i]*(1-tw)+prevD[i]*tw;d=b}else d=Float32Array.from(d);prevD=d;
    const so=[0,0,0],ss=[0,0,0],qo=[0,0,0],qs=[0,0,0];let cnt=0; // match mean/contrast of swapped face to the original face (central region)
    for(let y=0;y<128;y++)for(let x=0;x<128;x++){if((x-64)**2+(y-64)**2>1936)continue;const i=y*128+x;cnt++;for(let c=0;c<3;c++){const a=cd[4*i+c],b=d[c*16384+i]*255;so[c]+=a;qo[c]+=a*a;ss[c]+=b;qs[c]+=b*b}}
    const adj=[0,1,2].map(c=>{const mo=so[c]/cnt,ms=ss[c]/cnt,vo=Math.sqrt(Math.max(1,qo[c]/cnt-mo*mo)),vs=Math.sqrt(Math.max(1,qs[c]/cnt-ms*ms));return[mo,ms,Math.min(1.3,Math.max(0.75,vo/vs))]});
    for(let i=0;i<16384;i++){for(let c=0;c<3;c++){const v=(d[c*16384+i]*255-adj[c][1])*adj[c][2]+adj[c][0];od.data[4*i+c]=Math.max(0,Math.min(255,v))}od.data[4*i+3]=255}
      fx.putImageData(od,0,0);mx.globalCompositeOperation='source-over';mx.clearRect(0,0,128,128);mx.drawImage(fc,0,0);mx.globalCompositeOperation='destination-in';mx.fillStyle=grad;mx.fillRect(0,0,128,128);mx.globalCompositeOperation='source-over';
      const iv=inv(mt);ctx.setTransform(iv.a,iv.b,-iv.b,iv.a,iv.tx,iv.ty);ctx.drawImage(mc,0,0);ctx.setTransform(1,0,0,1,0,0);swapped++;tSw+=performance.now()-tb}
    else{prev=null;prevD=null}
    // mandatory AI-generated label
    const fs=Math.max(12,Math.round(W/38));ctx.font=`600 ${fs}px -apple-system,sans-serif`;const tx='AI-generated · consensual face swap',tw=ctx.measureText(tx).width;
    ctx.fillStyle='rgba(0,0,0,.6)';ctx.fillRect(fs*.5,H-fs*2.2,tw+fs,fs*1.7);ctx.fillStyle='#fff';ctx.fillText(tx,fs,H-fs*.95);
    const ts=fr.timestamp,du=fr.duration;fr.close();
    while(enc.encodeQueueSize>4)await sleep(4);
    const out=new VideoFrame(cv,{timestamp:ts,duration:du});enc.encode(out,{keyFrame:done%60===0});out.close();done++;
    if(done%3===0||done===N){const el=(performance.now()-t0)/1000,sp=done/el;P('Swapping faces',0.06+0.88*done/N,`Frame ${done}/${N} · ${sp.toFixed(2)} fps · ETA ${Math.max(0,Math.round((N-done)/sp))} s · faces swapped in ${swapped} · detect ${(tDet/done).toFixed(0)} ms, swap ${(tSw/Math.max(1,swapped)).toFixed(0)} ms per frame`)}
    if(done%10===0)await sleep(0)}
  P('Freeing memory before building the MP4',0.95);
  await enc.flush();enc.close();try{dec.close()}catch(_){}
  await sw.release();await det.release();o.v=null;q.length=0; // models + source samples are no longer needed: critical on iPhone
  await sleep(300);P('Finalising MP4 + copying original audio',0.97);
  if(aud.length){let first=true;
    for(const x of aud){const meta=first?{decoderConfig:{codec:'mp4a.40.2',numberOfChannels:o.at.audio.channel_count,sampleRate:o.at.audio.sample_rate,description:acfg}}:undefined;first=false;
      mux.addAudioChunkRaw(x.d,'key',x.t,x.u,meta)}}
  aud.length=0;mux.finalize();const blob=new Blob([mux.target.buffer],{type:'video/mp4'});mux.target.buffer=null;
  const url=URL.createObjectURL(blob);$('#out').src=url;$('#dl').href=url;$('#rc').hidden=false;
  $('#sh').onclick=async()=>{const f=new File([blob],'ai-generated-faceswap.mp4',{type:'video/mp4'});try{await navigator.share({files:[f]})}catch(e){}};
  wake&&wake.release();
  P('Done',1,`${done} frames, ${swapped} with a swapped face, ${((performance.now()-t0)/1000).toFixed(0)} s`);$('#go').disabled=false}
