(() => {
  "use strict";

  const catalog = window.XMAX_CATALOG.items;
  const normalize = value => String(value || "").normalize("NFKC").toLowerCase();
  const index = catalog.map((item, order) => ({
    item,
    order,
    heading: normalize(item.title),
    words: normalize([item.title, item.group, item.format, item.date, item.fileName, item.description,
      categoryInfo[item.category].name,filmDetails(item)].filter(Boolean).join(" "))
  }));
  const panel = document.createElement("dialog");
  panel.id = "command-panel";
  panel.setAttribute("aria-label", uiText("cmdTitle"));
  panel.innerHTML = `
    <div class="cmd-shell">
      <div class="cmd-search">
        <span class="cmd-glass">${svg("search", 24)}</span>
        <input id="command-query" type="text" role="combobox" aria-label="${escape(uiText("cmdInput"))}"
          aria-autocomplete="list" aria-expanded="false" aria-controls="command-results"
          placeholder="${escape(uiText("cmdPlaceholder"))}" dir="auto" autocomplete="off" spellcheck="false" enterkeyhint="go">
        <button type="button" class="cmd-dismiss" aria-label="${escape(uiText("cmdClose"))}">${svg("close",16)}</button>
      </div>
      <div class="cmd-filters" role="group" aria-label="${escape(uiText("cmdFilters"))}"></div>
      <div class="cmd-status" role="status" aria-live="polite"></div>
      <div class="cmd-list" id="command-results" role="listbox" aria-label="${escape(uiText("cmdResults"))}"></div>
      <div class="cmd-footer" aria-hidden="true"><span><kbd>↑</kbd><kbd>↓</kbd> ${escape(uiText("select"))}</span><span><kbd>↵</kbd> ${escape(uiText("open"))}</span><span><kbd>esc</kbd> ${escape(uiText("close"))}</span></div>
    </div>`;
  document.body.append(panel);
  const input = panel.querySelector("#command-query");
  const filters = panel.querySelector(".cmd-filters");
  const list = panel.querySelector(".cmd-list");
  const status = panel.querySelector(".cmd-status");
  let category = "all";
  let selected = -1;
  let matches = [];
  let opener;
  let composing = false;

  for (const [key, label] of [["all", uiText("all")], ...Object.entries(categoryInfo).map(([key, info]) => [key, info.short])]) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.kind = key;
    button.textContent = label;
    filters.append(button);
  }

  function resultRow(entry, position) {
    const {item} = entry;
    const article = item.category === "article";
    const row = document.createElement(article ? "a" : "div");
    row.id = "cmd-result-" + position;
    row.className = "cmd-row";
    row.dataset.position = position;
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", "false");
    row.setAttribute("aria-posinset", String(position + 1));
    row.setAttribute("aria-setsize", String(matches.length));
    row.tabIndex = -1;
    if (article) {
      row.href = item.source;
      row.target = "_blank";
      row.rel = "noopener noreferrer";
    }
    const badge = document.createElement("span");
    badge.className = "cmd-type";
    badge.innerHTML = svg(categoryInfo[item.category].icon, 18);
    const copy = document.createElement("span");
    copy.className = "cmd-copy";
    const title = document.createElement("strong");
    title.dir = "auto";
    title.textContent = item.title;
    const meta = document.createElement("small");
    meta.dir = "auto";
    meta.textContent = [item.group, item.format, item.date || item.size, filmDetails(item)].filter(Boolean).join("  ·  ");
    copy.append(title, meta);
    const action = document.createElement("span");
    action.className = "cmd-action";
    action.innerHTML = article ? svg("external",14) : "↵";
    action.setAttribute("aria-hidden","true");
    row.append(badge, copy, action);
    return row;
  }

  function appendResults() {
    const first = list.children.length;
    const next = matches.slice(first,first + 30);
    list.append(...next.map((entry,offset)=>resultRow(entry,first+offset)));
  }

  list.addEventListener("scroll", () => {
    if (list.children.length < matches.length && list.scrollHeight-list.scrollTop-list.clientHeight < 130) appendResults();
  }, {passive:true});

  function select(index, scroll = false) {
    if (!matches.length) return;
    const previous = list.children[selected];
    if (previous) previous.setAttribute("aria-selected", "false");
    selected = Math.min(Math.max(0, index), matches.length - 1);
    if (selected >= list.children.length) appendResults();
    const row = list.children[selected];
    row.setAttribute("aria-selected","true");
    input.setAttribute("aria-activedescendant", row.id);
    if (scroll) row.scrollIntoView({block:"nearest"});
  }

  function render() {
    const query = normalize(input.value).trim();
    const tokens = query.split(/\s+/).filter(Boolean);
    matches = index.filter(entry => (category === "all" || entry.item.category === category)
      && tokens.every(word => entry.words.includes(word)));
    if (query) {
      const score = entry => entry.heading === query ? 4 : entry.heading.startsWith(query) ? 3
        : entry.heading.includes(query) ? 2 : tokens.every(word => entry.heading.includes(word)) ? 1 : 0;
      matches.sort((a,b) => score(b) - score(a) || a.order - b.order);
    }
    for (const button of filters.children) button.setAttribute("aria-pressed", String(button.dataset.kind === category));
    list.replaceChildren();
    appendResults();
    selected = -1;
    input.removeAttribute("aria-activedescendant");
    status.textContent = matches.length ? uiText("count.results",{count:matches.length}) : uiText("noResults");
    if (matches.length) select(0);
    list.scrollTop = 0;
  }

  function sizeForKeyboard() {
    if (window.visualViewport) panel.style.setProperty("--cmd-vh", window.visualViewport.height + "px");
  }

  function show(trigger) {
    if (panel.open) return;
    opener = trigger && trigger !== document.body ? trigger : document.querySelector("[data-command]");
    category = "all";
    input.value = "";
    render();
    sizeForKeyboard();
    window.visualViewport?.addEventListener("resize", sizeForKeyboard);
    panel.showModal();
    input.setAttribute("aria-expanded","true");
    document.body.classList.add("cmd-is-open");
    input.focus({preventScroll:true});
  }

  function dismiss() {
    if (!panel.open) return;
    panel.close();
    window.visualViewport?.removeEventListener("resize",sizeForKeyboard);
    document.body.classList.remove("cmd-is-open");
    input.setAttribute("aria-expanded","false");
    if (opener?.isConnected) opener.focus({preventScroll:true});
  }

  document.addEventListener("click", event => {
    const trigger = event.target.closest("[data-command]");
    if (!trigger) return;
    event.preventDefault();
    event.stopPropagation();
    show(trigger);
  }, true);

  document.addEventListener("keydown", event => {
    if ((event.metaKey || event.ctrlKey) && !event.altKey && event.key.toLowerCase() === "k" && !event.isComposing) {
      event.preventDefault();
      if (!event.repeat) panel.open ? dismiss() : show(document.activeElement);
    }
  });

  panel.querySelector(".cmd-dismiss").addEventListener("click", dismiss);
  panel.addEventListener("cancel", event => { event.preventDefault(); dismiss(); });
  panel.addEventListener("click", event => { if (event.target === panel) dismiss(); });
  filters.addEventListener("click", event => {
    const button = event.target.closest("[data-kind]");
    if (!button) return;
    category = button.dataset.kind;
    render();
    input.focus({preventScroll:true});
  });
  list.addEventListener("click", event => {
    const row = event.target.closest("[data-position]");
    if (!row) return;
    const item = matches[Number(row.dataset.position)].item;
    dismiss();
    if (item.category !== "article") openViewer(item);
  });
  list.addEventListener("pointermove", event => {
    if (event.pointerType !== "mouse") return;
    const row = event.target.closest("[data-position]");
    if (row && Number(row.dataset.position) !== selected) select(Number(row.dataset.position));
  });
  input.addEventListener("input", render);
  input.addEventListener("compositionstart", () => { composing = true; });
  input.addEventListener("compositionend", () => { composing = false; });
  input.addEventListener("keydown", event => {
    if (composing || event.isComposing || event.keyCode === 229) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      select(selected + (event.key === "ArrowDown" ? 1 : -1), true);
    } else if (event.key === "Enter" && selected >= 0) {
      event.preventDefault();
      list.children[selected].click();
    }
  });
})();
