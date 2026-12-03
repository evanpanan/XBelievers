"use strict";
const {items, links} = window.XMAX_CATALOG;
const sourceUpdated = document.querySelector("#source-updated");
if (sourceUpdated && Number.isFinite(window.XMAX_CATALOG.sourceUpdatedAt)) {
  const day = new Intl.DateTimeFormat("zh-CN", {timeZone:"Asia/Shanghai",year:"numeric",month:"2-digit",day:"2-digit"}).format(window.XMAX_CATALOG.sourceUpdatedAt);
  sourceUpdated.textContent = "Notion 更新于 " + day;
  sourceUpdated.hidden = false;
}
const categoryInfo = {
  video: {name:"专题影片", short:"影片", icon:"film", unit:"部影片"},
  document: {name:"公司文档", short:"文档", icon:"file", unit:"份文档"},
  article: {name:"精选文章", short:"文章", icon:"news", unit:"条索引"},
  poster: {name:"海报图库", short:"海报", icon:"image", unit:"张海报"},
  guide: {name:"购股教程", short:"教程", icon:"book", unit:"份教程"}
};
const paths = {
  grid:'<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  film:'<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v16m10-16v16M3 9h4m10 0h4M3 15h4m10 0h4"/>',
  play:'<path d="m8 4 12 8-12 8z"/>', file:'<path d="M5 3h9l5 5v13H5z"/><path d="M14 3v6h5M8 13h8m-8 4h6"/>',
  news:'<rect x="3" y="4" width="18" height="16" rx="1.5"/><path d="M6 8h5v5H6zM14 8h4m-4 4h4M6 16h12"/>',
  image:'<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="8.5" r="1.5"/><path d="m3 17 5-4 3 2 5-6 5 6"/>',
  book:'<path d="M12 6c-3-2-6-2-10-1v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-4-1-7-1-10 1zm0 0v14"/>',
  globe:'<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
  chevron:'<path d="m7 10 5 5 5-5"/>',search:'<circle cx="10.5" cy="10.5" r="6.7"/><path d="m16 16 4.5 4.5"/>',
  download:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>', close:'<path d="m6 6 12 12M18 6 6 18"/>',
  external:'<path d="M14 3h7v7m0-7L10 14m-1-9H4v15h15v-5"/>',
  view:'<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="2.5"/>',
  check:'<path d="m4 12 5 5L20 6"/>'
};
const svg = (name, size=18) => '<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">'+paths[name]+'</svg>';
const $ = selector => document.querySelector(selector);
const escape = value => String(value ?? "").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const byId = new Map(items.map(item=>[item.id,item]));
const ofType = type => items.filter(item=>item.category===type);
const ext = ' target="_blank" rel="noopener noreferrer"';
const state = {category:"all", group:"", query:"", page:1};
const dialog = $("#viewer");
const archive = $("#archive");
const filterInput = $("#query");
const groupSelect = $("#group");
let dialogOpener;
const pageSize = 20;
document.querySelectorAll("[data-icon]").forEach(el=>{el.innerHTML=svg(el.dataset.icon,el.dataset.icon==="chevron"?13:18);});
$("#lang-options").innerHTML=links.filter(l=>l.group==="其他语言版本").map(l=>'<a href="'+escape(l.url)+'"'+ext+'>'+escape(l.title)+svg("external",13)+'</a>').join("");
const languageMenu = $(".langs");
document.addEventListener("click",e=>{if(!languageMenu.contains(e.target))languageMenu.open=false;});
document.addEventListener("keydown",e=>{if(e.key==="Escape")languageMenu.open=false;});
$("#category-strip").innerHTML=Object.entries(categoryInfo).map(([type,info])=>
  '<a class="category-tile" href="#'+type+'"><span class="cat-icon">'+svg(info.icon,25)+'</span><span><b>'+info.name+'</b><small>'+ofType(type).length+' '+info.unit+'</small></span></a>'
).join("");
const previewAttr = item => ' data-open="'+escape(item.id)+'"';
function featureCard(item, title, meta) {
  if (!item) return "";
  const info = categoryInfo[item.category];
  const cover = item.thumb
    ? '<img loading="lazy" decoding="async" src="'+escape(item.thumb)+'" alt="">'
    : '<span class="feature-fallback" aria-hidden="true">'+svg(info.icon,36)+'</span>';
  return '<button type="button" class="feature-card"'+previewAttr(item)+'><span class="cover">'+cover+'<span class="cover-tag">'+svg(info.icon,14)+info.name+'</span>'+(item.category==="video"?'<span class="play-symbol">'+svg("play",19)+'</span>':'')+'</span><span class="feature-info"><small>'+escape(meta)+'</small><span class="card-title">'+escape(title || item.title)+'</span></span></button>';
}
const docs = ofType("document");
const films = ofType("video");
const posters = ofType("poster");
const leadDoc = docs.find(item=>item.title.includes("星辰大海") && !/简版|精简/.test(item.title));
const leadFilm = films.find(item=>item.title.includes("投资埃隆")) || films[0];
const spacePosters = posters.filter(item=>/^太空\d+$/.test(item.title) && item.thumb);
const posterCovers = [2,0,4].map(n=>spacePosters[n]).filter(Boolean);
let featuredPoster = featureCard(posters[0], "", "POSTER  /  海报");
if (posterCovers.length) {
  const images = posterCovers.map(item=>'<img loading="lazy" decoding="async" src="'+escape(item.thumb)+'" alt="">').join("");
  featuredPoster = '<button type="button" class="feature-card" id="space-set"><span class="cover poster-montage">'+images+'<span class="cover-tag">'+svg("image",14)+'海报合集</span></span><span class="feature-info"><small>POSTERS  /  '+spacePosters.length+' 张</small><span class="card-title">太空系列海报</span></span></button>';
}
const lead = leadDoc || docs[0];
$("#features").innerHTML = featureCard(lead, leadDoc ? "与马斯克共赴星辰大海" : "", leadDoc ? "PDF  /  详细版" : (lead?.format || "文档"))
  + featureCard(leadFilm, "", "VIDEO  /  专题影片") + featuredPoster;
$("#featured").hidden = !$("#features").children.length;
function setCategory(type,query="") {
  state.category=Object.hasOwn(categoryInfo,type)?type:"all";
  state.group="";state.query=query;state.page=1;
  filterInput.value=query;
  renderFilters();renderResults();
}
function visitCategory(type, query="") {
  setCategory(type,query);
  const hash=(type==="all"?"archive":type)+(query?"?q="+encodeURIComponent(query):"");
  if(location.hash!=="#"+hash)history.pushState(null,"","#"+hash);
  archive.scrollIntoView();
}
function renderFilters() {
  document.querySelectorAll(".category-tile").forEach(link=>{
    if(link.hash==="#"+state.category) link.setAttribute("aria-current","true");
    else link.removeAttribute("aria-current");
  });
  $("#filters").innerHTML=[["all","全部"],...Object.entries(categoryInfo).map(([k,v])=>[k,v.short])].map(([id,label])=>
    '<button type="button" data-filter="'+id+'" aria-pressed="'+(state.category===id)+'">'+label+'</button>').join("");
  const groups=state.category==="all"?[]:[...new Set(ofType(state.category).map(i=>i.group).filter(Boolean))];
  $("#group-label").hidden=groups.length<=1;
  groupSelect.innerHTML='<option value="">全部子分类</option>'+groups.map(s=>'<option value="'+escape(s)+'">'+escape(s)+'</option>').join("");
  groupSelect.value=state.group;
}
const downloadLabel = item => item.nativeVideo?"下载 540p 中文版":item.category==="video"?"Google Drive 原片":item.category==="poster"?"下载原图":"下载原件";
function downloadAnchor(item, compact=false) {
  if(!item.download)return "";
  const remote=/^https?:/.test(item.download);
  const attr=remote?ext:' download="'+escape(item.fileName||item.title)+'"';
  return '<a class="'+(compact?"mini-action":"button primary")+'" href="'+escape(item.download)+'"'+attr+' aria-label="'+escape(downloadLabel(item)+"，"+item.title)+'" title="'+downloadLabel(item)+'">'+svg("download",16)+(compact?"":escape(downloadLabel(item)))+'</a>';
}
function renderRow(item) {
  const info=categoryInfo[item.category], article=item.category==="article";
  const attrs=article?' href="'+escape(item.source)+'"'+ext:previewAttr(item)+' type="button"';
  const tag=article?"a":"button";
  const titleLink='<'+tag+attrs+' class="row-title">'+escape(item.title)+'</'+tag+'>';
  const action='<'+tag+attrs+' class="mini-action" aria-label="'+(article?"打开原文":"预览")+'，'+escape(item.title)+'">'+svg(article?"external":"view",15)+'<span class="open-label">'+(article?"阅读原文":"预览")+'</span></'+tag+'>';
  const meta=[item.group,item.format,item.date||item.size].filter(Boolean).join("  ·  ");
  return '<div class="result-row"><span class="file-icon">'+svg(info.icon,19)+'</span><div class="row-meta">'+titleLink+'<small>'+escape(meta)+'</small></div><div class="row-actions">'+action+downloadAnchor(item,true)+'</div></div>';
}
function renderTile(item) {
  return '<button type="button" class="media-card"'+previewAttr(item)+'><span class="cover"><img loading="lazy" src="'+escape(item.thumb)+'" alt="">'+(item.category==="video"?'<span class="play-symbol">'+svg("play",18)+'</span>':'')+'</span><span class="media-info"><small>'+escape([item.group,item.size].filter(Boolean).join("  ·  "))+'</small><span class="card-title">'+escape(item.title)+'</span></span></button>';
}
function matches(item) {
  if(state.category!=="all"&&item.category!==state.category || state.group&&item.group!==state.group)return false;
  const words=state.query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const index=[item.title,item.group,item.format,item.date,item.fileName,item.description,categoryInfo[item.category].name].join(" ").normalize("NFKC").toLowerCase();
  return words.every(word=>index.includes(word.normalize("NFKC")));
}
function renderResults() {
  const filtered=items.filter(matches);
  const pages=Math.max(1,Math.ceil(filtered.length/pageSize));
  state.page=Math.min(state.page,pages);
  const visible=filtered.slice((state.page-1)*pageSize,state.page*pageSize);
  $("#results-count").innerHTML='共 '+filtered.length+' 项'+(state.category==="article"?'　<a class="index-download" href="article-index.csv" download="XMAX文章索引.csv">'+svg("download",13)+' 下载文章索引</a>':"");
  if(!visible.length)$("#results").innerHTML='<div class="empty">没有找到匹配的资料。<button class="button secondary" id="reset-search">清除筛选</button></div>';
  else if(state.category==="video"||state.category==="poster")$("#results").innerHTML='<div class="media-grid '+(state.category==="poster"?"posters":"")+'">'+visible.map(renderTile).join("")+'</div>';
  else $("#results").innerHTML='<div class="result-list">'+visible.map(renderRow).join("")+'</div>';
  $("#pagination").innerHTML=pages>1?'<button type="button" class="mini-action" data-page="-1" '+(state.page===1?"disabled":"")+'>上一页</button><span>'+state.page+' / '+pages+'</span><button type="button" class="mini-action" data-page="1" '+(state.page===pages?"disabled":"")+'>下一页</button>':"";
}
const bridgeManifest = "assets/bridge-4k/index.m3u8";
const bridgeFallback = "assets/the-bridge-zh.mp4";
let viewerPlayback;

function createBridgePlayback(media, notice, showQuality) {
  let hls;
  let quality = "4K";
  let started = false;
  let failed = false;
  let disposed = false;
  let resumeAt = 0;
  const switchButton = notice.querySelector(".quality-fallback");
  const message = notice.querySelector("[role=status]");

  function fail() {
    if (failed || disposed) return;
    failed = true;
    resumeAt = Number.isFinite(media.currentTime) ? media.currentTime : 0;
    media.pause();
    hls?.stopLoad();
    message.textContent = quality === "4K" ? "4K 影片未能载入。" : "540p 影片未能载入。";
    switchButton.hidden = quality !== "4K";
    notice.hidden = false;
  }

  function play() {
    if (disposed || failed) return;
    notice.hidden = true;
    media.controls = true;
    if (!started) {
      started = true;
      const nativeHls = media.canPlayType("application/vnd.apple.mpegurl");
      if (nativeHls && /Apple/.test(navigator.vendor)) {
        media.src = bridgeManifest;
      } else if (window.Hls?.isSupported()) {
        hls = new Hls({maxBufferLength:18, backBufferLength:12});
        hls.on(Hls.Events.ERROR, (_, data) => { if (data.fatal) fail(); });
        hls.attachMedia(media);
        hls.loadSource(bridgeManifest);
      } else if (nativeHls) {
        media.src = bridgeManifest;
      } else {
        fail();
        return;
      }
    }
    if (media.ended) media.currentTime = 0;
    media.play().catch(error => {
      if (error.name !== "AbortError" && error.name !== "NotAllowedError") fail();
    });
  }

  function useFallback() {
    hls?.destroy();
    hls = null;
    quality = "540p";
    failed = false;
    showQuality(quality);
    if (resumeAt > 0) media.addEventListener("loadedmetadata", () => {
      if (Number.isFinite(media.duration)) media.currentTime = Math.min(resumeAt,media.duration);
    }, {once:true});
    media.src = bridgeFallback;
    play();
  }
  showQuality(quality);
  switchButton.addEventListener("click",useFallback);
  media.addEventListener("error",fail);
  return {
    play,
    dispose() {
      disposed = true;
      media.pause();
      switchButton.removeEventListener("click",useFallback);
      media.removeEventListener("error",fail);
      hls?.destroy();
      media.removeAttribute("src");
      media.load();
    }
  };
}

function openViewer(item) {
  if(!item)return;
  viewerPlayback?.dispose();
  viewerPlayback=null;
  dialogOpener=document.activeElement;
  $("#viewer-type").textContent=categoryInfo[item.category].name+"  /  "+item.format;
  $("#viewer-title").textContent=item.title;
  const stage=$("#viewer-stage");
  $("#bridge-film").pause();
  const isBridge=item.nativeVideo===bridgeFallback;
  const media=document.createElement(item.nativeVideo?"video":item.category==="poster"?"img":"iframe");
  if(item.nativeVideo){
    media.poster=item.poster;media.controls=true;media.playsInline=true;media.preload="none";
    if (!isBridge) media.src=item.nativeVideo;
    media.setAttribute("aria-label",item.title+"，中文配音");
  }else if(media.tagName==="IMG"){
    media.alt=item.title;media.src=item.thumb;
    const full=new Image();full.onload=()=>{media.src=full.src;};full.src=item.preview;
  }else{
    media.title=item.title;media.src=item.preview;
    if(item.category==="video"){media.allow="autoplay; encrypted-media; picture-in-picture; fullscreen";media.allowFullscreen=true;media.referrerPolicy="strict-origin-when-cross-origin";}
  }
  stage.replaceChildren(media);
  const openUrl=item.category==="video"?item.source:item.preview;
  const fullLabel=item.category==="video"?"YouTube 观看":item.category==="poster"?"查看原图":"新窗口阅读";
  $("#viewer-actions").innerHTML='<a class="button secondary" href="'+escape(openUrl)+'"'+ext+'>'+svg("external",15)+fullLabel+'</a>'+downloadAnchor(item);
  document.body.classList.add("overflow-lock");dialog.showModal();$("#close-viewer").focus();
  if (isBridge) {
    const notice = $("#film-error").cloneNode(true);
    notice.removeAttribute("id");
    notice.hidden = true;
    $("#viewer-actions").prepend(notice);
    viewerPlayback = createBridgePlayback(media, notice, quality => {
      $("#viewer-type").textContent = "专题影片  /  " + quality + "  /  中文配音";
    });
    viewerPlayback.play();
  }
}
$("#close-viewer").addEventListener("click",()=>dialog.close());
dialog.addEventListener("click",e=>{if(e.target!==dialog)return;const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close();});
dialog.addEventListener("close",()=>{viewerPlayback?.dispose();viewerPlayback=null;$("#viewer-stage").replaceChildren();document.body.classList.remove("overflow-lock");dialogOpener?.focus({preventScroll:true});});
document.addEventListener("click",e=>{
  const el=e.target.closest("button,a");if(!el)return;
  if(el.dataset.open){openViewer(byId.get(el.dataset.open));return;}
  if(el.dataset.filter){visitCategory(el.dataset.filter);return;}
  if(el.dataset.page){state.page+=Number(el.dataset.page);renderResults();$("#filters").scrollIntoView();return;}
  if(el.id==="reset-search"){visitCategory("all");return;}
  if(el.id==="space-set"){visitCategory("poster","太空");return;}
  if(el.tagName==="A"){
    const href=el.getAttribute("href");
    if(href==="#archive"||href?.startsWith("#")&&Object.hasOwn(categoryInfo,href.slice(1))){
      e.preventDefault();visitCategory(href.slice(1)); 
    }
  }
});
filterInput.addEventListener("input",()=>{state.query=filterInput.value;state.page=1;renderResults();});
groupSelect.addEventListener("change",()=>{state.group=groupSelect.value;state.page=1;renderResults();});
function readRoute(){
  const [type,params]=location.hash.slice(1).split("?");
  const category=Object.hasOwn(categoryInfo,type)?type:"all";
  setCategory(category,new URLSearchParams(params).get("q")||"");
  if(Object.hasOwn(categoryInfo,type))archive.scrollIntoView({behavior:"instant"});
}
window.addEventListener("hashchange",readRoute);
readRoute();

const bridgeVideo = $("#bridge-film");
const startFilm = $("#film-start");
const bridgePlayback = createBridgePlayback(bridgeVideo, $("#film-error"), quality => {
  $("#bridge-player .film-quality").textContent=quality;
});
startFilm.addEventListener("click", () => {
  startFilm.hidden=true;
  bridgePlayback.play();
  bridgeVideo.focus({preventScroll:true});
});
bridgeVideo.addEventListener("ended", () => {
  bridgeVideo.controls = false;
  startFilm.hidden = false;
  startFilm.setAttribute("aria-label","重新播放《桥梁：下一个百倍机会》");
});
document.querySelector(".shortcut-key").textContent = /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘ K" : "Ctrl K";

const finePointer = matchMedia("(pointer:fine)");
document.addEventListener("pointermove", event => {
  if (!finePointer.matches) return;
  const card = event.target.closest(".feature-card,.media-card");
  if (!card) return;
  const box = card.getBoundingClientRect();
  card.style.setProperty("--pointer-x",(event.clientX - box.left) + "px");
  card.style.setProperty("--pointer-y",(event.clientY - box.top) + "px");
}, {passive:true});

function drawHeroWaves() {
  const canvas = $("#hero-waves");
  const context = canvas.getContext("2d");
  if (!context) return;
  const hero = canvas.parentElement;
  const motion = matchMedia("(prefers-reduced-motion:reduce)");
  let width = 0, height = 0, phase = 0, lastFrame = 0, timer = 0;
  let visible = true, aimX = 0, aimY = 0, offsetX = 0, offsetY = 0;

  function draw() {
    context.clearRect(0,0,width,height);
    const gradient = context.createLinearGradient(0,0,width,height);
    gradient.addColorStop(0,"rgba(75,198,159,0.04)");
    gradient.addColorStop(.35,"rgba(88,221,186,0.30)");
    gradient.addColorStop(.7,"rgba(105,189,226,0.30)");
    gradient.addColorStop(1,"rgba(70,166,176,0.09)");
    context.strokeStyle = gradient;
    context.lineWidth = .8;
    const strands = finePointer.matches ? 34 : 22;
    for (let strand = 0; strand < strands; strand++) {
      context.beginPath();
      const layer = strand / (strands - 1);
      for (let x = 0; x <= width + 12; x += 12) {
        const t = x / width;
        const envelope = 0.4 + .6 * Math.sin(t * Math.PI);
        const curve = Math.sin(t * 5.8 - .5 + layer * .98 + phase + offsetX * .09);
        const y = height * (.81 + layer * .24 - t * .33 + curve * .24 * envelope)
          + Math.cos(t * 8.3 + layer * 1.6 - phase) * 12 + offsetY * envelope * 6;
        if (x === 0) context.moveTo(x,y);
        else context.lineTo(x,y);
      }
      context.stroke();
    }
  }
  function loop(now) {
    timer = 0;
    if (!visible || document.hidden || motion.matches) return;
    if (now - lastFrame >= (finePointer.matches ? 42 : 75)) {
      const dt = Math.min(now-lastFrame,100);
      lastFrame = now; phase += dt * .00015;
      offsetX += (aimX-offsetX)*.1; offsetY += (aimY-offsetY)*.1;
      draw();
    }
    timer=requestAnimationFrame(loop);
  }
  function sync() {
    cancelAnimationFrame(timer); timer=0;
    if (visible && !document.hidden) {
      draw();
      if (!motion.matches && bridgeVideo.paused && !navigator.connection?.saveData && !document.querySelector("dialog[open]")) timer=requestAnimationFrame(loop);
    }
  }
  const observer = new ResizeObserver(() => {
    width = canvas.clientWidth; height = canvas.clientHeight;
    const scale = Math.min(devicePixelRatio || 1,finePointer.matches ? 1.5 : 1);
    canvas.width = Math.max(1,Math.round(width*scale)); canvas.height = Math.max(1,Math.round(height*scale));
    context.setTransform(scale,0,0,scale,0,0);sync();
  });
  observer.observe(canvas);
  new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;sync();}).observe(hero);
  hero.addEventListener("pointermove",event=>{
    if (!finePointer.matches || motion.matches) return;
    const box=hero.getBoundingClientRect();
    aimX=((event.clientX-box.left)/width-.5)*2;aimY=((event.clientY-box.top)/height-.5)*2;
  },{passive:true});
  hero.addEventListener("pointerleave",()=>{aimX=0;aimY=0;});
  bridgeVideo.addEventListener("play",sync);
  bridgeVideo.addEventListener("pause",sync);
  document.addEventListener("toggle",event=>{if(event.target.tagName==="DIALOG")sync();},true);
  motion.addEventListener("change",sync);
  document.addEventListener("visibilitychange",sync);
}
drawHeroWaves();
