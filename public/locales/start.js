// Load only the selected edition. All first-party resources are relative to the site root.
(async () => {
  const {lang} = window.XB_I18N;
  function loadScript(src) {
    return new Promise((resolve,reject) => {
      const script = document.createElement("script");
      script.src = src;
      script.onload = resolve;
      script.onerror = () => reject(new Error("Could not load "+src));
      document.head.append(script);
    });
  }
  async function readJSON(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error("Could not load "+url);
    return response.json();
  }
  async function loadCatalog() {
    if (lang === "zh") await loadScript("/catalog.js");
    else window.XMAX_CATALOG = await readJSON("/locales/catalogs/"+lang+".json");
  }
  function resolvePaths() {
    for (const item of window.XMAX_CATALOG.items) {
      for (const key of ["thumb","nativeVideo","poster","preview","download"]) {
        if (item[key] && !/^(https?:\/\/|\/)/i.test(item[key])) item[key] = "/"+item[key];
      }
    }
  }
  const prefix = lang === "zh" ? "/" : "/"+lang+"/";
  const canonical = new URL(prefix,"https://www.xbelievers.com").href;
  document.querySelector('link[rel="canonical"]').href = canonical;
  document.querySelector('meta[property="og:url"]').content = canonical;
  try {
    const [,filmMap,englishFilms] = await Promise.all([
      loadCatalog(),readJSON("/assets/films.json").catch(() => ({})),
      lang === "en" ? [] : readJSON("/locales/english-films.json").catch(() => [])
    ]);
    window.XB_FILMS = filmMap;
    window.XB_completeFilms(window.XMAX_CATALOG,englishFilms,filmMap,lang);
    resolvePaths();
    await loadScript("/app.js");
    await loadScript("/command.js");
  } catch (error) {
    console.error(error);
    const link = document.createElement("a");
    link.className = "button secondary";
    link.href = location.href;
    link.textContent = window.uiText("retry");
    document.querySelector(".hero-actions").prepend(link);
  }
})();
