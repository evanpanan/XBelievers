// History entries retain their own view. A language link hands its view to the next document once.
(() => {
  const transferKey = "xbelievers:language-view";
  const sections = [".hero", ".category-band", "#featured", "#channels", "#archive", "footer"];
  const landmarks = {
    ".hero": ".hero-copy, #bridge-player",
    "#featured": "#features",
    "#channels": ".channel-group h3, .channel-group li",
    "#archive": "#filters, .archive-options, [data-view-key], #pagination"
  };
  const navigationType = performance.getEntriesByType("navigation")[0]?.type;
  function entry() {
    const view = history.state?.libraryView;
    return view?.url === location.href ? view : null;
  }
  function receive() {
    try {
      const data = JSON.parse(sessionStorage.getItem(transferKey));
      sessionStorage.removeItem(transferKey);
      if (data?.to === location.href && Date.now() - data.time < 60000) return data.view;
    } catch { /* Storage can be unavailable in a restricted file viewer. */ }
    return null;
  }
  const incoming = receive();
  const initial = entry() || incoming;
  // Tabs opened before this feature have only the browser's saved offset.
  const nativeResume = !initial && ["reload","back_forward"].includes(navigationType);
  if ("scrollRestoration" in history) history.scrollRestoration = nativeResume ? "auto" : "manual";
  const root = document.documentElement;
  if (initial?.y > 0 || location.hash) {
    root.classList.add("restoring-view");
    setTimeout(() => root.classList.remove("restoring-view"),2500);
  }

  function nearest(nodes,line) {
    let choice, best = -Infinity;
    for (const el of nodes) {
      const rect = el.getBoundingClientRect();
      if (rect.height && rect.top <= line && rect.top > best + 1) {
        choice = el;
        best = rect.top;
      }
    }
    return choice;
  }
  function capture(filters,locale) {
    const line = document.querySelector(".topbar").offsetHeight + 24;
    const elements = sections.map(selector => document.querySelector(selector));
    const region = nearest(elements,line) || elements[0];
    const section = sections[elements.indexOf(region)];
    const view = {url:location.href,locale,filters:{...filters},section,y:scrollY,
      sectionTop:region.getBoundingClientRect().top};
    const nodes = landmarks[section] ? [...region.querySelectorAll(landmarks[section])] : [];
    const el = nearest(nodes,line);
    if (el) {
      view.index = nodes.indexOf(el);
      view.key = el.dataset.viewKey;
      view.id = el.id;
      view.top = el.getBoundingClientRect().top;
    }
    return view;
  }
  function restore(view) {
    if (view.y <= 1) { window.scrollTo({top:0,behavior:"instant"}); return; }
    const region = sections.includes(view.section) && document.querySelector(view.section);
    if (!region) { window.scrollTo({top:view.y,behavior:"instant"}); return; }
    const nodes = landmarks[view.section] ? [...region.querySelectorAll(landmarks[view.section])] : [];
    const el = (view.key && nodes.find(n => n.dataset.viewKey === view.key))
      || (view.id && nodes.find(n => n.id === view.id))
      || (Number.isInteger(view.index) && nodes[Math.min(view.index,nodes.length-1)]);
    window.scrollBy({top:el ? el.getBoundingClientRect().top-view.top : region.getBoundingClientRect().top-view.sectionTop,behavior:"instant"});
  }
  function save(view) {
    try { history.replaceState({...history.state,libraryView:view},""); } catch { /* History may be read-only on file URLs. */ }
  }
  function transfer(to,view) {
    try { sessionStorage.setItem(transferKey,JSON.stringify({to,time:Date.now(),view})); } catch { /* Normal link navigation still works. */ }
  }
  window.XB_position = {entry,initial,nativeResume,capture,restore,save,transfer};
})();
