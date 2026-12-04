"use strict";
const {items} = window.XMAX_CATALOG;
const {lang, languages} = window.XB_I18N;
const tr = window.uiText;
const siteFile = path => (window.XB_OFFLINE ? "" : "/") + path;
const bridgeFallback = siteFile("assets/the-bridge-zh.mp4");
const chineseBridge = {
  quality:"4K", manifest:siteFile("assets/bridge-4k/index.m3u8"), duration:328.84,
  src:window.XB_OFFLINE?.film, fallback:window.XB_OFFLINE ? "" : bridgeFallback
};
const bridgeIds = {
  zh:"G0Cxq0X5mvE", en:"G0Cxq0X5mvE", ko:"R0yallf_jrk", es:"Q8DBtSvLKxA", ar:"c4X8fsAEBM4",
  vi:"X5ThxHo5Lk0", ja:"GO1pZx-MV_8", th:"enVBlmJdsLU", he:"C7lkT42mLbg"
};
function youtubeId(item) {
  const url = new URL(item.source,location.href);
  return url.searchParams.get("v") || url.pathname.split("/").filter(Boolean).at(-1);
}
function highestSource(item) {
  if (item?.category !== "video") return null;
  if (item.englishPlaybackKey) {
    const english = window.XB_FILMS?.[item.englishPlaybackKey];
    return english ? {...english,fallbackLocale:"en"} : null;
  }
  const source = window.XB_FILMS?.[lang+":"+youtubeId(item)];
  if (lang === "zh" && item.nativeVideo === bridgeFallback) {
    if (window.XB_OFFLINE?.film || !source?.src) return chineseBridge;
    return {...source, alternate:chineseBridge, fallback:bridgeFallback};
  }
  return source || (item.nativeVideo ? {src:item.nativeVideo,quality:item.quality || item.format} : null);
}
function editionLabel(source) {
  return source?.fallbackLocale === "en" ? tr("englishEdition") : "";
}
function filmDetails(item) {
  const source = highestSource(item);
  return [source?.quality,editionLabel(source) || (item.englishPlaybackKey ? tr("englishEdition") : "")].filter(Boolean).join(" · ");
}
const originalLink = document.querySelector("#original-notion");
if (originalLink && window.XMAX_CATALOG.sourceUrl) originalLink.href = window.XMAX_CATALOG.sourceUrl;
const sourceUpdated = document.querySelector("#source-updated");
if (sourceUpdated && Number.isFinite(window.XMAX_CATALOG.sourceUpdatedAt)) {
  const day = new Intl.DateTimeFormat(languages[lang].tag, {timeZone:"Asia/Shanghai",year:"numeric",month:"2-digit",day:"2-digit"}).format(window.XMAX_CATALOG.sourceUpdatedAt);
  sourceUpdated.textContent = tr("updated",{date:day});
  sourceUpdated.hidden = false;
}
const categoryInfo = Object.fromEntries(
  Object.entries({video:"film",document:"file",article:"news",poster:"image",guide:"book"}).map(([type,icon]) =>
    [type, {icon, name:tr("cat."+type), short:tr("short."+type)}])
);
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
const languageMenu = $(".langs");
const languageOptions = $("#lang-options");
for (const [code, locale] of Object.entries(languages)) {
  const link = document.createElement("a");
  link.lang = locale.tag;
  link.hreflang = locale.tag;
  link.dir = locale.dir || "ltr";
  link.dataset.language = code;
  link.textContent = locale.name;
  if (code === lang) {
    link.setAttribute("aria-current","page");
    link.insertAdjacentHTML("beforeend",svg("check",15));
  }
  languageOptions.append(link);
}
function updateLanguageLinks() {
  for (const link of languageOptions.children) {
    const code = link.dataset.language;
    const url = window.XB_OFFLINE?.localeURL?.(code) || (code==="zh" ? "/" : "/"+code+"/");
    link.href = url + location.hash;
  }
}
updateLanguageLinks();
languageMenu.addEventListener("toggle",updateLanguageLinks);
window.addEventListener("hashchange",updateLanguageLinks);
document.addEventListener("click",e=>{if(!languageMenu.contains(e.target))languageMenu.open=false;});
document.addEventListener("keydown",e=>{if(e.key==="Escape")languageMenu.open=false;});
$("#category-strip").innerHTML=Object.entries(categoryInfo).map(([type,info])=>
  '<a class="category-tile" href="#'+type+'"><span class="cat-icon">'+svg(info.icon,25)+'</span><span><b>'+info.name+'</b><small>'+tr('count.'+type,{count:ofType(type).length})+'</small></span></a>'
).join("");
const previewAttr = item => ' data-open="'+escape(item.id)+'"';
function featureCard(item, title, meta) {
  if (!item) return "";
  const info = categoryInfo[item.category];
  const cover = item.thumb
    ? '<img loading="lazy" decoding="async" src="'+escape(item.thumb)+'" alt="">'
    : '<span class="feature-fallback" aria-hidden="true">'+svg(info.icon,36)+'</span>';
  return '<button type="button" class="feature-card"'+previewAttr(item)+'><span class="cover">'+cover+'<span class="cover-tag">'+svg(info.icon,14)+info.name+'</span>'+(item.category==="video"?'<span class="play-symbol">'+svg("play",19)+'</span>':'')+'</span><span class="feature-info"><small>'+escape([meta,filmDetails(item)].filter(Boolean).join(' · '))+'</small><span class="card-title" dir="auto">'+escape(title || item.title)+'</span></span></button>';
}
const docs = ofType("document");
const films = ofType("video");
const posters = ofType("poster");
const leadDoc = lang==="zh" && docs.find(item=>item.title.includes("星辰大海") && !/简版|精简/.test(item.title));
const leadFilm = films.find(item=>item.title.includes("投资埃隆")) || films[0];
const spacePosters = (lang==="zh" ? posters : []).filter(item=>/^太空\d+$/.test(item.title) && item.thumb);
const posterCovers = [2,0,4].map(n=>spacePosters[n]).filter(Boolean);
let featuredPoster = featureCard(posters[0], "", tr("cat.poster"));
if (posterCovers.length) {
  const images = posterCovers.map(item=>'<img loading="lazy" decoding="async" src="'+escape(item.thumb)+'" alt="">').join("");
  featuredPoster = '<button type="button" class="feature-card" id="space-set"><span class="cover poster-montage">'+images+'<span class="cover-tag">'+svg("image",14)+tr("posterCollection")+'</span></span><span class="feature-info"><small>'+tr("count.poster",{count:spacePosters.length})+'</small><span class="card-title" dir="auto">'+tr("spacePosters")+'</span></span></button>';
}
const lead = leadDoc || docs[0];
$("#features").innerHTML = featureCard(lead, leadDoc ? "与马斯克共赴星辰大海" : "", leadDoc ? "PDF  /  "+tr("detailed") : (lead?.format || tr("short.document")))
  + featureCard(leadFilm, "", tr("cat.video")) + featuredPoster;
$("#featured").hidden = !$("#features").children.length;
function setCategory(type,query="") {
  state.category=Object.hasOwn(categoryInfo,type)?type:"all";
  state.group="";state.query=query;state.page=1;
  filterInput.value=query;
  renderFilters();renderResults();
}
function visitCategory(type, query="") {
  const hash = (Object.hasOwn(categoryInfo,type) ? type : "archive") + (query ? "?q="+encodeURIComponent(query) : "");
  navigateTo("#"+hash);
}
function renderFilters() {
  document.querySelectorAll(".category-tile").forEach(link=>{
    if(link.hash==="#"+state.category) link.setAttribute("aria-current","true");
    else link.removeAttribute("aria-current");
  });
  $("#filters").innerHTML=[["all",tr("all")],...Object.entries(categoryInfo).map(([k,v])=>[k,v.short])].map(([id,label])=>
    '<button type="button" data-filter="'+id+'" aria-pressed="'+(state.category===id)+'">'+label+'</button>').join("");
  const groups=state.category==="all"?[]:[...new Set(ofType(state.category).map(i=>i.group).filter(Boolean))];
  $("#group-label").hidden=groups.length<=1;
  groupSelect.innerHTML='<option value="">'+tr('allGroups')+'</option>'+groups.map(s=>'<option value="'+escape(s)+'">'+escape(s)+'</option>').join("");
  groupSelect.value=state.group;
}
function downloadAnchor(item, compact=false) {
  const source = highestSource(item);
  const href = source?.src || item.download;
  if (!href) return "";
  const remote = /^https?:/.test(href);
  const openLocal = window.XB_OFFLINE && !remote;
  let label;
  if (source?.src) label = [tr("downloadFile"),source.quality,editionLabel(source)].filter(Boolean).join(" · ");
  else if (openLocal) label = window.XB_OFFLINE.openLocal;
  else if (item.nativeVideo) label = tr("download540");
  else if (item.category === "video") label = [tr("driveOriginal"),filmDetails(item)].filter(Boolean).join(" · ");
  else label = tr(item.category === "poster" ? "downloadImage" : "downloadFile");
  const attr = remote || openLocal ? ext : ' download="'+escape(item.fileName||item.title)+'"';
  return '<a class="'+(compact?"mini-action":"button primary")+'" href="'+escape(href)+'"'+attr+' aria-label="'+escape(label+" · "+item.title)+'" title="'+escape(label)+'">'+svg("download",16)+(compact?"":escape(label))+'</a>';
}
function readingKey(item) {
  if (item.category === "video") return "video/"+window.XB_filmFamily(item);
  if (item.category === "article") return item.source;
  return item.id;
}
function renderRow(item) {
  const info=categoryInfo[item.category], article=item.category==="article";
  const attrs=article?' href="'+escape(item.source)+'"'+ext:previewAttr(item)+' type="button"';
  const tag=article?"a":"button";
  const titleLink='<'+tag+attrs+' class="row-title" dir="auto">'+escape(item.title)+'</'+tag+'>';
  const action='<'+tag+attrs+' class="mini-action" aria-label="'+(article?tr("openArticle"):tr("preview"))+'，'+escape(item.title)+'">'+svg(article?"external":"view",15)+'<span class="open-label">'+(article?tr("openArticle"):tr("preview"))+'</span></'+tag+'>';
  const meta=[item.group,item.format,item.date||item.size,filmDetails(item)].filter(Boolean).join("  ·  ");
  return '<div class="result-row" data-view-key="'+escape(readingKey(item))+'"><span class="file-icon">'+svg(info.icon,19)+'</span><div class="row-meta">'+titleLink+'<small>'+escape(meta)+'</small></div><div class="row-actions">'+action+downloadAnchor(item,true)+'</div></div>';
}
function renderTile(item) {
  return '<button type="button" class="media-card" data-view-key="'+escape(readingKey(item))+'"'+previewAttr(item)+'><span class="cover"><img loading="lazy" src="'+escape(item.thumb)+'" alt="">'+(item.category==="video"?'<span class="play-symbol">'+svg("play",18)+'</span>':'')+'</span><span class="media-info"><small>'+escape([item.group,item.size,filmDetails(item)].filter(Boolean).join("  ·  "))+'</small><span class="card-title" dir="auto">'+escape(item.title)+'</span></span></button>';
}
function matches(item) {
  if(state.category!=="all"&&item.category!==state.category || state.group&&item.group!==state.group)return false;
  const words=state.query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const index=[item.title,item.group,item.format,item.date,item.fileName,item.description,categoryInfo[item.category].name,filmDetails(item)].join(" ").normalize("NFKC").toLowerCase();
  return words.every(word=>index.includes(word.normalize("NFKC")));
}
function renderResults() {
  const filtered=items.filter(matches);
  const pages=Math.max(1,Math.ceil(filtered.length/pageSize));
  state.page=Math.min(state.page,pages);
  const visible=filtered.slice((state.page-1)*pageSize,state.page*pageSize);
  const csv = window.XB_OFFLINE?.csv || siteFile(lang==="zh"?"article-index.csv":"locales/indexes/"+lang+".csv");
  $("#results-count").innerHTML=tr("count.results",{count:filtered.length})+(state.category==="article"?' <a class="index-download" href="'+csv+'" download="XMAX-'+lang+'.csv">'+svg("download",13)+' '+tr("articleIndex")+'</a>':"");
  if(!visible.length)$("#results").innerHTML='<div class="empty">'+tr("noResults")+'<button class="button secondary" id="reset-search">'+tr("clear")+'</button></div>';
  else if(state.category==="video"||state.category==="poster")$("#results").innerHTML='<div class="media-grid '+(state.category==="poster"?"posters":"")+'">'+visible.map(renderTile).join("")+'</div>';
  else $("#results").innerHTML='<div class="result-list">'+visible.map(renderRow).join("")+'</div>';
  $("#pagination").innerHTML=pages>1?'<button type="button" class="mini-action" data-page="-1" '+(state.page===1?"disabled":"")+'>'+tr("previous")+'</button><span>'+state.page+' / '+pages+'</span><button type="button" class="mini-action" data-page="1" '+(state.page===pages?"disabled":"")+'>'+tr("next")+'</button>':"";
}
let viewerPlayback;

function createFilmPlayback(media, notice, source, showQuality) {
  let hls;
  const alternate = source.compatibleStream ? {...source.compatibleStream, alternate:source} : source;
  let activeSource = source.streamManifest && !window.XB_OFFLINE
    ? {manifest:source.streamManifest, alternate}
    : source;
  let quality = source.quality;
  let started = false;
  let failed = false;
  let disposed = false;
  let resumeAt = 0;
  const switchButton = notice.querySelector(".quality-fallback");
  const message = notice.querySelector("[role=status]");

  function fail() {
    if (failed || disposed) return;
    if (activeSource.alternate) {
      const position = media.currentTime;
      activeSource = activeSource.alternate;
      quality = activeSource.quality || quality;
      showQuality(quality);
      started = false;
      hls?.destroy();
      hls = null;
      media.removeAttribute("src");
      media.load();
      if (position > 0) media.addEventListener("loadedmetadata",() => {media.currentTime = position;},{once:true});
      play();
      return;
    }
    failed = true;
    resumeAt = Number.isFinite(media.currentTime) ? media.currentTime : 0;
    media.pause();
    hls?.stopLoad();
    message.textContent = tr("filmFailed",{quality});
    switchButton.hidden = !source.fallback || quality === "540p";
    notice.hidden = false;
  }

  function play() {
    if (disposed || failed) return;
    notice.hidden = true;
    media.controls = true;
    if (!started) {
      started = true;
      const nativeHls = media.canPlayType("application/vnd.apple.mpegurl");
      if (activeSource.src) {
        media.src = activeSource.src;
      } else if (nativeHls && /Apple/.test(navigator.vendor)) {
        media.src = activeSource.manifest;
      } else if (window.Hls?.isSupported()) {
        hls = new Hls({maxBufferLength:18, backBufferLength:12});
        hls.on(Hls.Events.ERROR, (_, data) => { if (data.fatal) fail(); });
        hls.attachMedia(media);
        hls.loadSource(activeSource.manifest);
      } else if (nativeHls) {
        media.src = activeSource.manifest;
      } else {
        fail();
        return;
      }
    }
    if (media.ended) media.currentTime = 0;
    const attempt = activeSource;
    media.play().catch(error => {
      if (attempt === activeSource && error.name !== "AbortError" && error.name !== "NotAllowedError") fail();
    });
  }

  function useFallback() {
    hls?.destroy();
    hls = null;
    quality = "540p";
    activeSource = {src:source.fallback};
    started = false;
    failed = false;
    showQuality(quality);
    if (resumeAt > 0) media.addEventListener("loadedmetadata", () => {
      if (Number.isFinite(media.duration)) media.currentTime = Math.min(resumeAt,media.duration);
    }, {once:true});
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
  $("#viewer-type").textContent=[categoryInfo[item.category].name,item.format,item.englishPlaybackKey ? tr("englishEdition") : ""].filter(Boolean).join("  /  ");
  $("#viewer-title").textContent=item.title;
  const stage=$("#viewer-stage");
  $("#bridge-film").pause();
  const source = highestSource(item);
  const media=document.createElement(source?"video":item.category==="poster"?"img":"iframe");
  if(source){
    if (item.poster || item.thumb) media.poster=item.poster || item.thumb;
    media.controls=true;media.playsInline=true;media.preload="none";
    media.setAttribute("aria-label",item.title);
  }else if(media.tagName==="IMG"){
    media.alt=item.title;media.src=item.thumb;
    const full=new Image();full.onload=()=>{media.src=full.src;};full.src=item.preview;
  }else{
    media.title=item.title;media.src=item.preview;
    if(item.category==="video"){media.allow="autoplay; encrypted-media; picture-in-picture; fullscreen";media.allowFullscreen=true;media.referrerPolicy="strict-origin-when-cross-origin";}
  }
  stage.replaceChildren(media);
  const openUrl=item.category==="video"?item.source:item.preview;
  const fullLabel=item.category==="video"?tr("youtube"):item.category==="poster"?tr("openImage"):tr("newTab");
  $("#viewer-actions").innerHTML='<a class="button secondary" href="'+escape(openUrl)+'"'+ext+'>'+svg("external",15)+fullLabel+'</a>'+downloadAnchor(item);
  document.body.classList.add("overflow-lock");dialog.showModal();$("#close-viewer").focus();
  if (source) {
    const notice = $("#film-error").cloneNode(true);
    notice.removeAttribute("id");
    notice.hidden = true;
    $("#viewer-actions").prepend(notice);
    notice.querySelector("a").href = item.source;
    viewerPlayback = createFilmPlayback(media, notice, source, quality => {
      $("#viewer-type").textContent = [tr("cat.video"),quality,editionLabel(source)].filter(Boolean).join("  /  ");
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
  if(el.dataset.page){state.page+=Number(el.dataset.page);renderResults();$("#filters").scrollIntoView();saveSoon();return;}
  if(el.id==="reset-search"){visitCategory("all");return;}
  if(el.id==="space-set"){visitCategory("poster","太空");return;}
  if (el.tagName === "A" && !e.defaultPrevented && !e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) {
    if (el.dataset.language) {
      if (el.dataset.language === lang) {
        e.preventDefault();
        languageMenu.open = false;
      } else {
        const view = rememberView();
        if (view) position.transfer(el.href,view);
      }
      return;
    }
    const href = el.getAttribute("href");
    if (href?.startsWith("#") && (document.getElementById(href.slice(1)) || Object.hasOwn(categoryInfo,href.slice(1)))) {
      e.preventDefault();
      navigateTo(href);
    }
  }
});
filterInput.addEventListener("input",()=>{state.query=filterInput.value;state.page=1;renderResults();saveSoon();});
groupSelect.addEventListener("change",()=>{state.group=groupSelect.value;state.page=1;renderResults();saveSoon();});
const position = window.XB_position;
let locationHandled = location.href;
let restoring = false;
let saveTimer;
let restoration = 0;
function rememberView() {
  if (restoring || location.href !== locationHandled) return null;
  const view = position.capture(state,lang);
  position.save(view);
  return view;
}
function saveSoon() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(rememberView,180);
}
function renderRoute(view) {
  const [type,params] = location.hash.slice(1).split("?");
  const saved = view?.filters;
  if (saved) {
    state.category = Object.hasOwn(categoryInfo,saved.category) ? saved.category : "all";
    state.query = saved.query || "";
    const sameGroup = saved.group && items.some(i=>i.category===state.category && i.group===saved.group);
    const counterpart = !sameGroup && saved.group && view.key && items.find(i=>i.category===state.category && readingKey(i)===view.key);
    state.group = sameGroup ? saved.group : counterpart?.group || "";
    state.page = Math.max(1,saved.page || 1);
    if (view.key) {
      const index = items.filter(matches).findIndex(i=>readingKey(i) === view.key);
      if (index >= 0) state.page = 1+Math.floor(index/pageSize);
    }
    filterInput.value=state.query;
    renderFilters();renderResults();
  } else if (!type || type === "archive" || Object.hasOwn(categoryInfo,type)) {
    setCategory(type,new URLSearchParams(params).get("q") || "");
  } else {
    renderFilters();renderResults();
  }
  return Object.hasOwn(categoryInfo,type) ? archive : document.getElementById(type);
}
function showLocation(view,initial=false) {
  clearTimeout(saveTimer);
  const id = ++restoration;
  locationHandled = location.href;
  restoring = true;
  const target = renderRoute(view);
  function align() {
    if (initial && position.nativeResume) return;
    if (view) position.restore(view);
    else if (target) target.scrollIntoView({behavior:"instant"});
    else if (!initial) window.scrollTo({top:0,behavior:"instant"});
  }
  align();
  if (!initial) { restoring=false; rememberView(); return; }
  // Recheck after web fonts settle. Hands-on scrolling always takes precedence.
  const finish = () => {
    if (id !== restoration) return;
    align();
    restoring=false;
    document.documentElement.classList.remove("restoring-view");
    if ("scrollRestoration" in history) history.scrollRestoration = "manual";
    rememberView();
  };
  requestAnimationFrame(() => {
    if (document.fonts?.status === "loading") {
      Promise.race([document.fonts.ready,new Promise(resolve=>setTimeout(resolve,450))]).then(finish);
    } else finish();
  });
}
function navigateTo(hash) {
  rememberView();
  if (hash !== location.hash) history.pushState(null,"",hash);
  showLocation(null);
  updateLanguageLinks();
}
function onTraversal() {
  if (location.href === locationHandled) return;
  showLocation(position.entry());
  updateLanguageLinks();
}
window.addEventListener("popstate",onTraversal);
window.addEventListener("hashchange",onTraversal);
window.addEventListener("scroll",saveSoon,{passive:true});
window.addEventListener("pagehide",rememberView);
document.addEventListener("visibilitychange",()=>{if(document.hidden) rememberView();});
for (const event of ["wheel","touchstart","pointerdown","keydown"]) {
  window.addEventListener(event,()=>{
    if (restoring) {
      restoration++;
      restoring=false;
      document.documentElement.classList.remove("restoring-view");
    }
  },{passive:true});
}
showLocation(position.initial,true);

const bridgeVideo = $("#bridge-film");
const startFilm = $("#film-start");
const localBridge = films.find(item=>youtubeId(item)===bridgeIds[lang]) || films.find(item=>youtubeId(item)===bridgeIds.en);
const englishBridge = window.XB_FILMS?.["en:"+bridgeIds.en];
const localizedSource = highestSource(localBridge) || (lang !== "zh" && englishBridge ? {...englishBridge,fallbackLocale:"en"} : null);
if (lang !== "zh" && localizedSource) {
  const title = localBridge?.title || localizedSource.title;
  $(".film-description strong").textContent = title;
  $(".film-description [data-i18n=chineseAudio]").textContent = editionLabel(localizedSource) || languages[lang].name;
  startFilm.setAttribute("aria-label",title);
  bridgeVideo.setAttribute("aria-label",title);
  $("#film-error a").href=localBridge?.source || "https://www.youtube.com/watch?v="+bridgeIds.en;
  if (localizedSource.duration) {
    const seconds=Math.round(localizedSource.duration);
    $(".runtime").lastChild.textContent=Math.floor(seconds/60)+":"+String(seconds%60).padStart(2,"0");
  }
}
const bridgePlayback = createFilmPlayback(bridgeVideo, $("#film-error"), localizedSource || chineseBridge, quality => {
  $("#bridge-player .film-quality").textContent=quality;
});
const filmPreview = $("#bridge-preview");
const previewMotion = matchMedia("(prefers-reduced-motion:reduce)");
let previewVisible = false;
function updateFilmPreview() {
  const enabled = !startFilm.hidden && !document.hidden && previewVisible && !previewMotion.matches;
  filmPreview.hidden = startFilm.hidden || previewMotion.matches;
  filmPreview.classList.toggle("is-animating",enabled);
}
new IntersectionObserver(entries => {
  previewVisible = entries[0].isIntersecting;
  updateFilmPreview();
}, {threshold:0.05}).observe(filmPreview.parentElement);
document.addEventListener("visibilitychange",updateFilmPreview);
previewMotion.addEventListener("change",updateFilmPreview);
startFilm.addEventListener("click", () => {
  startFilm.hidden=true;
  updateFilmPreview();
  bridgePlayback.play();
  bridgeVideo.focus({preventScroll:true});
});
bridgeVideo.addEventListener("ended", () => {
  bridgeVideo.controls = false;
  startFilm.hidden = false;
  updateFilmPreview();
  startFilm.setAttribute("aria-label",localBridge && localizedSource ? localBridge.title : tr("replayBridge"));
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
