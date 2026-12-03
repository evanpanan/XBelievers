// Published language editions have different YouTube IDs for the same film.
(() => {
  const editions = {
    G0Cxq0X5mvE: ["R0yallf_jrk","Q8DBtSvLKxA","c4X8fsAEBM4","X5ThxHo5Lk0","GO1pZx-MV_8","enVBlmJdsLU","C7lkT42mLbg"],
    FjKbzWhYYHw: ["uVaEGvhP0yY","ztju8L86r_U","7dk92daoFlE","QC3x1Bs37Ak","GzZhzXNXDUU","LHsGEUnMF6U","AxK8pooU9bA"],
    dsCpP8H1wqQ: ["eW7iQwp2QEw"],
    "8MTUggmykDw": ["oGJAjyA6mSI"]
  };
  // A Notion block keeps its identity when an editor replaces its YouTube link.
  const blocks = {
    "G0Cxq0X5mvE": [
      "35bb24b6-97c3-80fc-9b7b-e5a685269af4",
      "35eb24b6-97c3-8024-86fe-f3b6c76b5e68",
      "38ab24b6-97c3-801f-91af-f7e243c39602",
      "35eb24b6-97c3-807e-973b-c56028c1c8b2",
      "36cb24b6-97c3-80c6-a1a9-d1873cec8f6d",
      "35db24b6-97c3-8002-b278-f9e43e3ed1cc",
      "35db24b6-97c3-807f-9b38-ee155bc73897",
      "35eb24b6-97c3-802c-8ec6-e40af38c0d55",
      "35eb24b6-97c3-804b-83a5-d1872cf00753"
    ],
    "FjKbzWhYYHw": [
      "35bb24b6-97c3-80bb-a151-f70625dd8c20",
      "35eb24b6-97c3-809c-982b-d99a96ae1d7b",
      "390b24b6-97c3-8072-9b49-e9722a87ad0a",
      "35eb24b6-97c3-8049-9b4f-e472c914ca36",
      "35db24b6-97c3-80b9-9d1a-d69ee8fe52a0",
      "35db24b6-97c3-80de-8e9c-f49589aa1f8f",
      "35eb24b6-97c3-8091-aa02-e88788704987",
      "35eb24b6-97c3-809d-abb0-e1ccba1f2213"
    ],
    "dsCpP8H1wqQ": [
      "35bb24b6-97c3-8062-a114-d2eae393ed55",
      "401b24b6-97c3-8074-8524-f3827325ccb4"
    ],
    "8MTUggmykDw": [
      "401b24b6-97c3-8068-8e6d-c68500189700",
      "41db24b6-97c3-8099-b133-d2e3f50bf0a7"
    ]
  };
  const family = new Map();
  for (const [id,originals] of Object.entries(editions)) {
    for (const alias of [id,...originals,...blocks[id]]) family.set(alias,id);
  }
  function videoId(item) {
    const url = new URL(item.source);
    return url.searchParams.get("v") || url.pathname.split("/").filter(Boolean).at(-1);
  }
  window.XB_filmFamily = item => {
    const id = videoId(item);
    return family.get(item.englishVideoId) || item.englishVideoId || family.get(item.id) || family.get(id) || id;
  };
  window.XB_completeFilms = (catalog,englishFilms,filmMap,lang) => {
    if (lang === "en" || !englishFilms.length) return;
    const local = catalog.items.filter(item => item.category === "video");
    const byFilm = new Map(local.map(item => [window.XB_filmFamily(item),item]));
    const additions = [];
    for (const english of englishFilms) {
      const id = videoId(english);
      const key = "en:"+id;
      const existing = byFilm.get(family.get(english.id) || family.get(id) || id) || byFilm.get(id);
      if (existing) {
        // Keep the local title and publisher link when the English file supplies playback.
        const native = filmMap[lang+":"+videoId(existing)];
        if (!existing.nativeVideo && (!native || native.fallbackLocale === "en") && filmMap[key]) {
          existing.englishPlaybackKey = key;
        }
      } else {
        additions.push({...english,id:"en-"+english.id,group:local[0]?.group || english.group,englishPlaybackKey:key});
      }
    }
    const last = catalog.items.findLastIndex(item => item.category === "video");
    catalog.items.splice(last+1,0,...additions);
  };
})();
