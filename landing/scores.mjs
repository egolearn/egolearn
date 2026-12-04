import {methodName, startBenchmarks, trainingRegime, validateTable} from "./benchmarks.mjs";

// Fixed membership keeps a score comparable as new benchmarks enter the feed.
export const scoreGroups = [
  {id: "word", title: "Word learning", description: "Match a word to one of four pictures.",
    benchmarks: ["labeled_s_4afc", "babyview_4afc", "konkle_4afc"], metric: "four_afc_acc", baseline: 25, baselineLabel: "chance"},
  {id: "visual", title: "Visual representation", description: "Recognize categories from the model’s visual features.",
    benchmarks: ["labeled_s_linear", "babyview_linear", "imagenet_linear"], metric: "top1"},
];

export const shapeBiasGroup = {
  id: "shape", title: "Shape bias", description: "Choose by shape when shape and texture disagree.",
  benchmarks: ["shape_bias"], metric: "shape_bias", baseline: 50, baselineLabel: "no preference",
  direction: "higher = more shape-biased, like children",
};

const regimes = [
  {id: "streaming", label: "Streaming"},
  {id: "offline", label: "Offline"},
  {id: "reference", label: "References"},
];

function scoreColumns(data, group) {
  const matches = group.benchmarks.map(benchmark => data.columns.filter(column =>
    column.benchmark === benchmark && column.metric === group.metric &&
    column.unit === "fraction" && column.direction === "max"));
  return matches.some(columns => columns.length !== 1) ? null : matches.map(([column]) => column);
}

export function aggregateScore(data, row, group) {
  const columns = scoreColumns(data, group);
  if (columns === null) return {status: "unavailable", value: null};
  const cells = columns.map(column => row.cells[column.id]);
  // Visual-only runs can predate a benchmark and have an incomplete cell for it.
  if (cells.some(cell => cell.status === "not_applicable") && cells.every(cell => cell.n === 0)) {
    return {status: "not_applicable", value: null};
  }
  if (cells.some(cell => cell.status === "not_applicable")) return {status: "unavailable", value: null};
  if (cells.some(cell => cell.status === "incompatible")) return {status: "incompatible", value: null};
  if (cells.some(cell => cell.status !== "complete")) return {status: "incomplete", value: null};
  return {status: "complete", value: cells.reduce((sum, cell) => sum + cell.mean, 0) / cells.length * 100};
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const requestedReferences = [
  {label: "CVCL", matches: row => /\bcvcl\b/i.test(row.condition.label) &&
    /^(offline|iid)$/i.test(row.condition.regime)},
  {label: "BabyCL", matches: row => /\bbabycl\b/i.test(row.condition.label) &&
    /^iid$/i.test(row.condition.regime)},
];

function chart(data, rows, group, dataset) {
  const figure = element("figure", undefined, "score-chart");
  figure.dataset.score = group.id;
  const caption = element("figcaption");
  caption.append(element("h3", group.title), element("p", group.description),
    element("p", group.direction ?? "Higher is better", "score-direction"));
  figure.append(caption);
  if (scoreColumns(data, group) === null) {
    figure.append(element("p", "Score unavailable: the published tests do not match this score’s definition.", "note"));
    return figure;
  }
  const axis = element("div", undefined, "score-axis");
  axis.setAttribute("aria-hidden", "true");
  for (const tick of [0, 25, 50, 75, 100]) {
    const label = element("span", `${tick}${tick === 100 ? "%" : ""}`);
    label.style.left = `${tick}%`;
    axis.append(label);
  }
  figure.append(axis);
  const entries = rows.map(row => ({row, score: aggregateScore(data, row, group),
    regime: trainingRegime(row)?.toLowerCase() ?? "reference", name: methodName(row)}))
    .filter(entry => entry.score.status !== "not_applicable");
  // Missing offline baselines stay in the offline block, without numeric bars.
  if (dataset === "SAYCam-S") {
    for (const reference of requestedReferences.filter(reference => !rows.some(reference.matches))) {
      entries.push({regime: "offline", name: reference.label, score: {status: "unpublished", value: null}});
    }
  }
  const unavailable = {
    incomplete: ["Awaiting results", group.id === "shape"
      ? "Shape-bias results must be complete across the expected training seeds."
      : `All ${group.benchmarks.length} tests must be complete to show a score.`],
    incompatible: ["Not comparable", "Evaluation protocols differ across training seeds."],
    unavailable: ["Not scored", "At least one test does not apply to this model."],
    unpublished: ["Not published", "Offline baseline results are not in the published results yet."],
  };
  for (const regime of regimes) {
    const members = entries.filter(entry => entry.regime === regime.id).sort((a, b) =>
      (b.score.value ?? -1) - (a.score.value ?? -1) || a.name.localeCompare(b.name));
    if (!members.length) continue;
    const block = element("div", undefined, "score-regime");
    block.dataset.regime = regime.id;
    block.append(element("h4", regime.label));
    const list = element("ul", undefined, "score-bars");
    for (const {row, score, name} of members) {
      const item = element("li", undefined, "score-row");
      if (row) item.dataset.resultId = row.id;
      else item.classList.add("reference-pending");
      item.dataset.regime = regime.id;
      const label = element("div", undefined, "score-label");
      label.append(element("span", name, "score-name"), element("span", score.value === null
        ? unavailable[score.status][0] : `${score.value.toFixed(1)}%`, "score-value"));
      item.append(label);
      if (score.value !== null) {
        const track = element("div", undefined, "score-track");
        track.setAttribute("aria-hidden", "true");
        const fill = element("div", undefined, "score-fill");
        fill.style.width = `${score.value.toFixed(4)}%`;
        track.append(fill);
        if (group.baseline !== undefined) {
          const baseline = element("span", undefined, "score-baseline");
          baseline.style.left = `${group.baseline}%`;
          track.append(baseline);
        }
        item.append(track);
      } else {
        item.append(element("p", unavailable[score.status][1], "score-pending"));
      }
      list.append(item);
    }
    block.append(list);
    figure.append(block);
  }
  if (!entries.length) figure.append(element("p", "No applicable results for these models.", "note"));
  if (group.baseline !== undefined && figure.querySelector(".score-track")) {
    figure.append(element("p", `Dashed line: ${group.baselineLabel} (${group.baseline}%).`, "score-footnote"));
  }
  return figure;
}

export function renderScores(data, container) {
  validateTable(data);
  const previousSelect = container.querySelector("select");
  const restoreFocus = previousSelect && document.activeElement === previousSelect;
  const previous = previousSelect?.value;
  const order = ["SAYCam-S", "BabyView", "KrishnaCam", "Walking Tours", "ImageNet"];
  const datasets = [...new Set(data.rows.map(row => row.condition.dataset))]
    .sort((a, b) => (order.includes(a) ? order.indexOf(a) : order.length) -
      (order.includes(b) ? order.indexOf(b) : order.length));
  if (!datasets.length) {
    container.replaceChildren(element("p", "No published results to display.", "note"));
    return;
  }
  const controls = element("div", undefined, "score-controls");
  const label = element("label", "Training data ");
  const select = element("select");
  select.name = "training-data";
  const selected = datasets.includes(previous) ? previous : datasets[0];
  for (const dataset of datasets) {
    const option = element("option", dataset);
    option.value = dataset;
    option.selected = dataset === selected;
    select.append(option);
  }
  label.append(select);
  const legend = element("ul", undefined, "score-legend");
  legend.setAttribute("aria-label", "Training regimes");
  for (const regime of regimes) {
    const item = element("li");
    item.dataset.regime = regime.id;
    const swatch = element("span", undefined, "score-swatch");
    swatch.setAttribute("aria-hidden", "true");
    item.append(swatch, document.createTextNode(regime.label));
    legend.append(item);
  }
  controls.append(label, legend);
  const grid = element("div", undefined, "score-grid");
  function draw() {
    const rows = data.rows.filter(row => row.condition.dataset === select.value);
    const groups = [...scoreGroups, shapeBiasGroup].filter(group => group.id !== "word" ||
      rows.some(row => aggregateScore(data, row, group).status === "complete"));
    grid.replaceChildren(...groups.map(group => chart(data, rows, group, select.value)));
  }
  select.addEventListener("change", draw);
  draw();
  container.replaceChildren(controls, grid);
  if (restoreFocus) select.focus();
}

if (typeof document !== "undefined") {
  const container = document.getElementById("benchmark-charts");
  const status = document.getElementById("benchmark-status");
  if (container && status) startBenchmarks({container, status, renderer: renderScores});
}
