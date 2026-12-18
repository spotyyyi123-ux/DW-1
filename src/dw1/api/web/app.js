"use strict";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const state = { entries: [], current: null, busy: false, tab: "overview", metricsLoaded: false };
const pageNames = { analysis: "Анализ писем", history: "История", metrics: "Метрики качества", about: "Как это работает" };
const labels = {
  ai_generated: "Признаки ИИ", ai_polished: "Обработано ИИ", human: "Человек",
  template: "Шаблон", unknown: "Неизвестно", phishing: "Фишинг", spam: "Спам", legitimate: "Легитимное",
};
const elementNames = {
  subject: "Тема", body_text: "Текст письма", cta: "Призывы к действию", html: "HTML",
  images: "Изображения", qr: "QR-коды", links: "Ссылки", headers: "Заголовки", template: "Шаблон"
};
const signalNames = {
  high_risk_actions: "Запрос конфиденциальных данных или рискованного действия",
  dkim_pass: "Проверка DKIM пройдена", dmarc_pass: "Проверка DMARC пройдена",
  spf_pass: "Проверка SPF пройдена", dkim_fail: "Ошибка DKIM", dmarc_fail: "Ошибка DMARC",
  spf_fail: "Ошибка SPF", fast_detectgpt: "Fast-DetectGPT", ru_detector: "RU-детектор",
  ru_ensemble: "Ансамбль для русского языка", anchor_mismatch: "Текст ссылки отличается от адреса",
  model_p_ai: "Оценка происхождения модели", model_p_malicious: "Оценка намерения модели"
};

function node(tag, className = "", value = null) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (value !== null && value !== undefined) item.textContent = String(value);
  return item;
}

function append(parent, ...children) {
  children.forEach((child) => parent.append(child));
  return parent;
}

const object = (value) => value && typeof value === "object" && !Array.isArray(value) ? value : {};
const list = (value) => Array.isArray(value) ? value : [];
const number = (value) => typeof value === "number" && Number.isFinite(value) ? value : null;
const percent = (value) => number(value) === null ? "—" : Math.round(value * 100) + "%";
const decimal = (value) => number(value) === null ? "—" : value.toFixed(3).replace(".", ",");
const titleFor = (entry) => object(object(entry.data.parts).subject).text || entry.name;
const axis = (entry, key) => object(object(entry.data.fusion)[key]);

function labelClass(label) {
  if (label === "phishing" || label === "spam") return "risk";
  if (label === "human" || label === "legitimate") return "good";
  if (label === "ai_generated" || label === "ai_polished") return "ai";
  return "";
}

function badge(label) {
  return node("span", "badge " + labelClass(label), labels[label] || labels.unknown);
}

function readableSignal(name) {
  const text = String(name || "");
  const core = text.replace(/^гаситель:\s*/i, "");
  return signalNames[core] || core.replaceAll("_", " ");
}

function formatValue(value, limit = 2200) {
  if (value === undefined || value === null || value === "") return "—";
  if (typeof value === "boolean") return value ? "Да" : "Нет";
  const text = typeof value === "object" ? JSON.stringify(value, null, 2) : String(value);
  return text.length > limit ? text.slice(0, limit) + "… (полное значение в JSON)" : text;
}

function button(text, className, action) {
  const result = node("button", className, text);
  result.type = "button";
  result.addEventListener("click", action);
  return result;
}

function announce(text, kind = "") {
  const feedback = $("#feedback");
  feedback.textContent = text;
  feedback.className = "feedback " + kind;
  feedback.hidden = !text;
}

async function request(path, options = {}) {
  const response = await fetch(path, { ...options, credentials: "same-origin", cache: "no-store" });
  if (!response.ok) {
    let detail = "Сервер вернул код " + response.status;
    try {
      const problem = await response.json();
      if (typeof problem.detail === "string") detail = problem.detail;
    } catch { /* retain HTTP status */ }
    throw new Error(detail);
  }
  return response.json();
}

function setTheme(theme) {
  const chosen = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = chosen;
  $$("[data-theme-choice]").forEach((item) =>
    item.setAttribute("aria-pressed", String(item.dataset.themeChoice === chosen)));
  try { localStorage.setItem("dw1-theme", chosen); } catch { /* browser storage unavailable */ }
}

function page() {
  const requested = location.hash.slice(1);
  const name = Object.hasOwn(pageNames, requested) ? requested : "analysis";
  $$("[data-panel]").forEach((section) => { section.hidden = section.dataset.panel !== name; });
  $$("[data-page]").forEach((link) => {
    const active = link.dataset.page === name;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  $("#breadcrumb").textContent = pageNames[name];
  if (name === "history") renderHistory();
  if (name === "metrics" && !state.metricsLoaded) loadMetrics();
}

function setBusy(busy) {
  state.busy = busy;
  $("#page-analysis").setAttribute("aria-busy", String(busy));
  for (const selector of ["#file-button", "#demo-button", "#paste-form button[type=submit]", "#clear-history"]) {
    $(selector).disabled = busy;
  }
}

function updateCounts() {
  $("#count-total").textContent = state.entries.length;
  $("#count-risk").textContent = state.entries.filter((entry) => ["phishing", "spam"].includes(axis(entry, "intent").label)).length;
  $("#count-ai").textContent = state.entries.filter((entry) => ["ai_generated", "ai_polished"].includes(axis(entry, "ai_provenance").label)).length;
  $("#nav-count").textContent = state.entries.length;
}

function acceptResult(data, filename, mode) {
  if (!data || !data.parts || !data.fusion || !data.signals) throw new Error("Сервер не вернул Evidence JSON");
  // Re-running the same file replaces its entry. Demo and regular uploads remain distinguishable.
  const key = mode + ":" + String(data.message_id || filename);
  const entry = { key, data, name: filename, mode, time: new Date() };
  state.entries = [entry, ...state.entries.filter((item) => item.key !== key)];
  selectEntry(entry);
  updateCounts();
  renderHistory();
}

async function demo() {
  if (state.busy) return;
  setBusy(true);
  announce("Анализируем демонстрационное письмо…", "busy");
  try {
    acceptResult(await request("/v1/ui/demo"), "demo.eml", "demo");
    announce("Демонстрационное письмо проверено. Вы можете загрузить собственные файлы.");
  } catch (error) {
    announce("Не удалось выполнить демо. " + error.message, "error");
  } finally { setBusy(false); }
}

async function analyzeFiles(files, mode = "upload") {
  if (state.busy || !files.length) return;
  setBusy(true);
  const failures = [];
  let succeeded = 0;
  try {
    for (const [index, file] of files.entries()) {
      announce("Анализ " + (index + 1) + " из " + files.length + " · " + file.name, "busy");
      if (!file.name.toLowerCase().endsWith(".eml")) { failures.push(file.name + " — требуется .eml"); continue; }
      if (!file.size || file.size > 20 * 1024 * 1024) { failures.push(file.name + " — пустой файл или размер более 20 МиБ"); continue; }
      try {
        const form = new FormData();
        form.append("file", file);
        acceptResult(await request("/v1/analyze", { method: "POST", body: form }), file.name, mode);
        succeeded += 1;
      } catch (error) { failures.push(file.name + " — " + error.message); }
    }
    announce("Проверено " + succeeded + " из " + files.length +
      (failures.length ? ". Ошибки: " + failures.join("; ") : ". Результаты доступны в истории."),
      failures.length ? "error" : "");
    if (succeeded && mode === "text") $("#paste-form").hidden = true;
    if (succeeded && (!location.hash || location.hash === "#analysis")) {
      $("#result").scrollIntoView({ block: "start" });
    }
  } finally {
    setBusy(false);
    $("#file-input").value = "";
  }
}

function selectEntry(entry) {
  state.current = entry;
  state.tab = "overview";
  $("#empty-result").hidden = false;
  $("#result").hidden = true;
  $("#export-button").disabled = !entry;
  if (!entry) {
    $("#result-hint").textContent = "Загрузите письмо или запустите демо.";
    return;
  }
  $("#empty-result").hidden = true;
  $("#result").hidden = false;
  $("#result-hint").textContent = "Evidence JSON · " + (entry.data.schema_version || "1.0");
  const parts = object(entry.data.parts);
  const sender = object(parts.headers).from || "Отправитель не указан";
  const meta = $("#message-meta");
  meta.replaceChildren(
    node("div", "message-icon", "✉"),
    append(node("div", "message-copy"), node("h3", "", titleFor(entry)), node("p", "", sender)),
    append(node("div", "message-side"), node("span", "badge " + (entry.mode === "demo" ? "demo" : ""), entry.mode === "demo" ? "Демо" : entry.mode === "text" ? "Введённый текст" : "EML"), node("p", "muted small", entry.time.toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit" })))
  );
  $("#axis-grid").replaceChildren(
    axisCard("Происхождение", axis(entry, "ai_provenance"), "provenance"),
    axisCard("Намерение", axis(entry, "intent"), "intent")
  );
  renderDetail();
}

function axisCard(heading, value, kind) {
  const card = node("article", "card axis-card " + kind);
  const confidence = value.label === "unknown" ? null : number(value.calibrated_confidence) ?? number(value.confidence);
  const score = node("strong", "", percent(confidence));
  const track = node("div", "bar");
  track.setAttribute("aria-label", "Уверенность " + percent(confidence));
  const fill = node("span", "fill");
  fill.style.width = (confidence === null ? 0 : Math.max(0, Math.min(1, confidence)) * 100) + "%";
  track.append(fill);
  append(card,
    append(node("div", "axis-top"), node("h3", "", heading), badge(value.label)),
    append(node("div", "axis-score"), score, node("span", "", "уверенность вывода")),
    track,
    node("p", "axis-note", (value.calibrated ? "Калибровка применена" : "Калибровка отсутствует") +
      (value.model_version ? " · " + value.model_version : ""))
  );
  return card;
}

function panel(title, values, tone, empty) {
  const container = node("div", "inner-panel");
  append(container, append(node("div", "panel-title"), node("span", "badge " + tone, tone === "risk" ? "!" : "✓"), node("h3", "", title)));
  const items = node("ul", "signal-list");
  for (const value of values) items.append(node("li", "", readableSignal(typeof value === "object" ? value.signal : value)));
  container.append(values.length ? items : node("p", "small muted", empty));
  return container;
}

function keyValues(values) {
  const dl = node("dl", "kv");
  for (const [label, value] of values) append(dl, node("dt", "", label), node("dd", "", formatValue(value)));
  return dl;
}

function detailBlock(title, child) {
  return append(node("div", "detail-section"), node("h3", "", title), child);
}

function overview(data) {
  const fusion = object(data.fusion);
  const explain = object(data.explanations);
  const positives = list(explain.top_factors);
  const threats = positives.length ? positives : list(fusion.threat_signals);
  const counters = list(explain.counter_evidence);
  const grid = append(node("div", "overview-grid"),
    panel("Подозрительные признаки", threats, "risk", "Усилители опасности не обнаружены."),
    panel("Контр-свидетельства", counters, "good", "Контр-свидетельства не обнаружены.")
  );
  const parts = object(data.parts);
  const media = keyValues([
    ["Ссылки", list(parts.links).length],
    ["Призывы к действию", list(parts.cta).length],
    ["Изображения", list(parts.images).length],
    ["QR-коды", list(parts.qr).length],
  ]);
  const faith = object(explain.faithfulness);
  const description = "Полнота объяснения: " + (number(faith.comprehensiveness) === null ? "не измерена" : decimal(faith.comprehensiveness)) +
    " · достаточность: " + (number(faith.sufficiency) === null ? "не измерена" : decimal(faith.sufficiency));
  return append(node("div"),
    grid, append(node("div", "panel-meta"), node("p", "", description),
      fusion.rejection ? node("p", "", "Система воздержалась от решения.") : node("span")),
    detailBlock("Структура письма", media)
  );
}

function signals(data) {
  const output = node("div");
  for (const [name, raw] of Object.entries(object(data.signals))) {
    const details = node("details");
    const blobs = Array.isArray(raw) ? raw : [raw];
    const summary = append(node("summary"), node("span", "", elementNames[name] || name),
      node("span", "muted small", blobs.length ? blobs.length + " блок(а)" : "нет данных"));
    details.append(summary);
    if (!blobs.length) details.append(node("p", "small muted", "Для этого элемента данных нет."));
    for (const blob of blobs) {
      for (const [kind, value] of Object.entries(object(blob))) {
        if (!value || typeof value !== "object") continue;
        const segment = append(node("div", "signal-row"),
          append(node("div", "panel-title"), node("strong", "small", kind === "intent" ? "Намерение" : "Происхождение"), badge(value.label)),
          node("p", "", "Уверенность " + percent(value.confidence) + " · " + (value.model_version || "версия не указана") + (value.calibrated === true ? " · калибровано" : "")));
        const factors = node("ul");
        for (const evidence of list(value.evidence)) {
          const valueText = formatValue(evidence.value, 500);
          factors.append(append(node("li"), node("b", "", readableSignal(evidence.signal)), node("span", "", " — " + valueText)));
        }
        if (factors.children.length) segment.append(factors);
        details.append(segment);
      }
    }
    output.append(details);
  }
  return output;
}

function content(data) {
  const parts = object(data.parts);
  const body = node("div", "body-preview", object(parts.body_text).text || "Текстовое содержимое отсутствует.");
  const output = append(node("div"), detailBlock("Текст сообщения", body));
  const headers = object(parts.headers);
  output.append(detailBlock("Заголовки", keyValues([
    ["От", headers.from], ["Кому", headers.to], ["Reply-To", headers.reply_to],
    ["Дата", headers.date_tz], ["SPF", headers.spf], ["DKIM", headers.dkim], ["DMARC", headers.dmarc]
  ])));
  const links = node("ul", "signal-list");
  for (const link of list(parts.links)) {
    links.append(node("li", "", (link.anchor_text ? link.anchor_text + " · " : "") + (link.url || "")));
  }
  output.append(detailBlock("Ссылки (без открытия)", links.children.length ? links : node("p", "muted small", "Ссылок нет.")));
  const cta = node("ul", "signal-list");
  for (const action of list(parts.cta)) cta.append(node("li", "", [action.text, action.deadline, action.href].filter(Boolean).join(" · ")));
  output.append(detailBlock("Призывы к действию", cta.children.length ? cta : node("p", "muted small", "Призывы к действию не найдены.")));
  const attachments = list(parts.attachments);
  output.append(detailBlock("Вложения", attachments.length ? node("pre", "", formatValue(attachments, 18000)) : node("p", "muted small", "Вложений нет.")));
  return output;
}

function media(data) {
  const parts = object(data.parts);
  const campaign = object(data.campaign);
  const output = append(node("div"), detailBlock("Кампания", keyValues([
    ["Кластер", campaign.cluster_id ?? "Совпадение не найдено"],
    ["Участников", campaign.member_count], ["Сходство", decimal(campaign.jaccard)],
    ["Шаблон", campaign.template_skeleton], ["Версия", campaign.model_version],
  ])));
  const images = list(parts.images);
  const imagesBlock = node("div");
  for (const [index, image] of images.entries()) {
    const info = object(image.ai_detector);
    const item = append(node("details"), node("summary", "", "Изображение " + (index + 1) + " · " + (image.format || image.mime || "формат неизвестен")),
      keyValues([["Размеры", image.width && image.height ? image.width + " × " + image.height : "—"],
        ["pHash", image.phash], ["EXIF", image.exif],
        ["AI-детектор", ({ scored: "Рассчитано", model_unavailable: "Модель не подключена", model_error: "Ошибка модели" })[info.status] || info.status],
        ["Оценка ИИ", percent(info.p_ai)], ["Модель", info.model_version],
        ["Область оценки", info.evaluation_scope], ["FFT", image.fft_peaks]]));
    imagesBlock.append(item);
  }
  output.append(detailBlock("Изображения", images.length ? imagesBlock : node("p", "muted small", "Изображений нет.")));
  const codes = list(parts.qr);
  const qrBlock = node("div");
  codes.forEach((code, index) => {
    qrBlock.append(append(node("details"), node("summary", "", "QR " + (index + 1)),
      keyValues([["Декодирование", code.decoded === true ? "Успешно" : code.decoded === false ? "Не распознан" : code.status],
        ["Содержимое", code.text || code.decoded_url], ["Координаты", code.points], ["Хеш изображения", code.image_sha256]])));
  });
  output.append(detailBlock("QR-коды", codes.length ? qrBlock : node("p", "muted small", "QR-коды не обнаружены.")));
  return output;
}

function renderDetail() {
  if (!state.current) return;
  const tabs = { overview, signals, content, media, json: (data) => node("pre", "", JSON.stringify(data, null, 2)) };
  $("#detail-content").replaceChildren(tabs[state.tab](state.current.data));
  $("#detail-content").setAttribute("aria-labelledby", "tab-" + state.tab);
  $$("[data-tab]").forEach((tab) => {
    const selected = tab.dataset.tab === state.tab;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  });
  const feedbackCard = $("#feedback-card");
  if (feedbackCard) {
    feedbackCard.hidden = false;
    feedbackCard.dataset.messageId = String(state.current.data.message_id || "");
    const status = $("#feedback-status");
    if (status) status.textContent = "";
  }
}

function historyAxis(entry, key) {
  const value = axis(entry, key);
  const confidence = value.label === "unknown" ? null : number(value.calibrated_confidence) ?? number(value.confidence);
  return append(node("div"), badge(value.label), node("small", "", "Уверенность " + percent(confidence)));
}

function renderHistory() {
  const query = $("#history-search").value.trim().toLowerCase();
  const filter = $("#history-filter").value;
  const rows = state.entries.filter((entry) => (filter === "all" || (axis(entry, "intent").label || "unknown") === filter)
    && (titleFor(entry) + " " + entry.name).toLowerCase().includes(query));
  const body = $("#history-body");
  body.replaceChildren();
  $("#history-empty").hidden = rows.length > 0;
  $("#history-empty h3").textContent = state.entries.length ? "Нет совпадений" : "Писем пока нет";
  $("#history-empty p").textContent = state.entries.length ? "Измените поисковый запрос или фильтр." : "Начните анализ, чтобы создать историю.";
  for (const entry of rows) {
    const name = append(node("td"), node("strong", "", titleFor(entry)),
      node("small", "", entry.name + (entry.mode === "demo" ? " · демо" : "")));
    const open = button("Открыть", "button secondary", () => {
      selectEntry(entry);
      location.hash = "analysis";
      page();
      $("#result").scrollIntoView({ block: "start" });
    });
    body.append(append(node("tr"), name, append(node("td"), historyAxis(entry, "ai_provenance")),
      append(node("td"), historyAxis(entry, "intent")), node("td", "", entry.time.toLocaleTimeString("ru-RU")), append(node("td"), open)));
  }
}

function metricTable(headers, rows) {
  const table = node("table");
  const header = node("tr");
  headers.forEach((value) => header.append(node("th", "", value)));
  const body = node("tbody");
  for (const row of rows) {
    const line = node("tr");
    row.forEach((value) => line.append(append(node("td"), value instanceof Node ? value : node("span", "", value))));
    body.append(line);
  }
  table.append(append(node("thead"), header), body);
  return append(node("div", "table-wrap"), table);
}

function metricBar(value) {
  if (number(value) === null) return node("span", "", "—");
  const track = node("span", "metric-bar-track");
  const mark = node("i");
  mark.style.width = Math.max(0, Math.min(1, value)) * 100 + "%";
  track.append(mark);
  return append(node("div", "metric-bar"), track, node("b", "", decimal(value)));
}

function metricCard(title, subtitle, contents) {
  return append(node("article", "card metric-card"), append(node("header"), node("h2", "", title), node("p", "small muted", subtitle)), contents);
}

async function loadMetrics() {
  $("#refresh-metrics").disabled = true;
  const root = $("#metrics-content");
  root.replaceChildren(node("div", "card empty-result", "Загрузка метрик…"));
  try {
    const result = await request("/v1/ui/metrics");
    const imageRows = list(object(result.images).metrics).map((row) =>
      [row.attack, decimal(object(row.v2).auc), metricBar(object(row.v3).auc), decimal(object(row.v3).f1), decimal(object(row.v3).ece)]);
    const ruRows = Object.entries(object(object(result.ru).metrics)).map(([name, value]) =>
      [name.replaceAll("_", " "), metricBar(value.roc_auc), decimal(value.f1), decimal(value.ece)]);
    const improved = object(result.ru_improved);
    root.replaceChildren(
      metricCard("Images v2 → v3", "CIFAKE · оценка на тестовых изображениях",
        imageRows.length ? metricTable(["Условие", "AUC v2", "AUC v3", "F1 v3", "ECE v3"], imageRows) : node("p", "muted", "Артефакт метрик отсутствует.")),
      metricCard("RU-детектор · CoAT", result.ru ? "Тест: " + result.ru.n_test + " текстов · Sprint 6" : "Оценка происхождения русских текстов",
        ruRows.length ? metricTable(["Метод", "AUC", "F1", "ECE"], ruRows) : node("p", "muted", "Артефакт метрик отсутствует.")),
      metricCard("Расширенный RU-детектор", improved.n ? "CoAT · " + improved.n + " новых отложенных текстов" : "Дополнительный эксперимент",
        improved.candidate ? metricTable(["Метод", "AUC", "F1", "ECE"], [
          ["Базовый", metricBar(object(improved.baseline).roc_auc), decimal(object(improved.baseline).f1), decimal(object(improved.baseline).ece)],
          ["Расширенный", metricBar(object(improved.candidate).roc_auc), decimal(object(improved.candidate).f1), decimal(object(improved.candidate).ece)]
        ]) : node("p", "muted", "Артефакты улучшенного RU-детектора появятся после подключения соответствующей ветки.")),
      metricCard("Кампании · Human-gold BCubed", "Качество группировки по ручной разметке",
        number(object(result.campaigns).human_bcubed_f1) === null
          ? node("p", "muted", result.campaigns ? "Ожидается независимая разметка." : "Артефакт ручной оценки отсутствует.")
          : node("strong", "metric-strong", decimal(result.campaigns.human_bcubed_f1)))
    );
    state.metricsLoaded = true;
  } catch (error) {
    root.replaceChildren(node("div", "card empty-result", "Метрики недоступны. " + error.message));
  } finally { $("#refresh-metrics").disabled = false; }
}

function encodeSubject(text) {
  if (!text.trim()) return "";
  const bytes = new TextEncoder().encode(text.replace(/[\r\n]/g, " ").trim());
  return "=?UTF-8?B?" + btoa(String.fromCharCode(...bytes)) + "?=";
}

$("#file-button").addEventListener("click", () => $("#file-input").click());
$("#file-input").addEventListener("change", (event) => analyzeFiles([...event.target.files]));
$("#demo-button").addEventListener("click", demo);
const drop = $("#drop-area");
drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!state.busy) drop.classList.add("drag-over");
});
drop.addEventListener("dragleave", () => drop.classList.remove("drag-over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("drag-over");
  analyzeFiles([...event.dataTransfer.files]);
});
$("#paste-button").addEventListener("click", () => {
  $("#paste-form").hidden = false;
  $("#body-input").focus();
});
$("#close-paste").addEventListener("click", () => { $("#paste-form").hidden = true; });
$("#paste-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = $("#body-input").value.trim();
  if (!text) { announce("Введите текст письма.", "error"); return; }
  const eml = ["Subject: " + encodeSubject($("#subject-input").value), "MIME-Version: 1.0",
    "Content-Type: text/plain; charset=UTF-8", "Content-Transfer-Encoding: 8bit", "", text].join("\r\n");
  analyzeFiles([new File([eml], "text.eml", { type: "message/rfc822" })], "text");
});
$("#export-button").addEventListener("click", () => {
  if (!state.current) return;
  const blob = new Blob([JSON.stringify(state.current.data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = node("a");
  a.href = url;
  a.download = "dw1-" + String(state.current.data.message_id || "result").replace(/[^a-zA-Z0-9_-]/g, "") + ".json";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
$$("[data-tab]").forEach((tab) => {
  tab.addEventListener("click", () => { state.tab = tab.dataset.tab; renderDetail(); });
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const tabs = $$("[data-tab]");
    const index = tabs.indexOf(tab);
    const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1
      : (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    state.tab = tabs[next].dataset.tab;
    renderDetail();
    tabs[next].focus();
  });
});
$("#history-search").addEventListener("input", renderHistory);
$("#history-filter").addEventListener("change", renderHistory);
$("#clear-history").addEventListener("click", () => {
  if (!state.entries.length || !confirm("Удалить результаты текущей сессии из интерфейса?")) return;
  state.entries = [];
  selectEntry(null);
  updateCounts();
  renderHistory();
  announce("");
});
$("#refresh-metrics").addEventListener("click", loadMetrics);
$$("[data-theme-choice]").forEach((item) => item.addEventListener("click", () => setTheme(item.dataset.themeChoice)));
let theme = "light";
try { theme = localStorage.getItem("dw1-theme") || "light"; } catch { /* browser storage unavailable */ }
setTheme(theme);
window.addEventListener("hashchange", page);
page();
request("/v1/ui/status").then(() => {
  $("#api-status").classList.add("ready");
  $("#api-status span").textContent = "API подключен";
  if ((!location.hash || location.hash === "#analysis") && !state.current) demo();
}).catch(() => {
  $("#api-status").classList.add("error");
  $("#api-status span").textContent = "API недоступен";
  announce("Соединение с сервером отсутствует. Запустите DW-1 локально.", "error");
});

// SOC feedback (SPEC M7): кнопки под карточкой → POST /v1/feedback (SQLite).
document.addEventListener("click", async (event) => {
  const target = event.target.closest ? event.target.closest("[data-feedback-verdict]") : null;
  if (!target) return;
  const card = $("#feedback-card");
  const messageId = card && card.dataset.messageId;
  const status = $("#feedback-status");
  if (!messageId || !status) return;
  status.textContent = "Отправка…";
  try {
    const response = await fetch("/v1/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message_id: messageId,
        axis: "feedback",
        verdict: target.dataset.feedbackVerdict,
        note: "",
      }),
    });
    status.textContent = response.ok ? "Спасибо, фидбек сохранён." : "Не удалось сохранить фидбек.";
  } catch (error) {
    status.textContent = "Ошибка сети: " + error.message;
  }
});
