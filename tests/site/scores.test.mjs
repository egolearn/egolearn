import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {test} from "node:test";
import {parseHTML} from "linkedom";
import {aggregateScore, renderScores, scoreGroups, shapeBiasGroup} from "../../landing/scores.mjs";
import {methodLabel, startBenchmarks} from "../../landing/benchmarks.mjs";

function fixture() {
  return structuredClone(JSON.parse(readFileSync(new URL("../fixtures/publication-v1.json", import.meta.url))).table);
}

function dom() {
  const {document} = parseHTML('<html><body><div id="charts"></div><p id="status"></p></body></html>');
  globalThis.document = document;
  return {container: document.getElementById("charts"), status: document.getElementById("status")};
}

test("scores use a fixed, equally weighted set of three benchmark means", () => {
  const data = fixture();
  const row = data.rows[0];
  const expected = [40, 50];
  for (const [i, group] of scoreGroups.entries()) {
    group.benchmarks.forEach((id, j) => { row.cells[id].mean = (i + j + 3) / 10; });
    // Other tests and individual sample standard deviations must not affect the mean.
    row.cells.shape_bias.mean = 0.99;
    assert.deepEqual(aggregateScore(data, row, group), {status: "complete", value: expected[i]});
  }
  row.cells.labeled_s_4afc.mean = row.cells.babyview_4afc.mean = row.cells.konkle_4afc.mean = 0;
  assert.equal(aggregateScore(data, row, scoreGroups[0]).value, 0);
});

test("partial, incompatible and ambiguous scores never become partial averages or zero bars", () => {
  for (const status of ["incomplete", "incompatible", "not_applicable"]) {
    const data = fixture();
    data.rows[0].cells.konkle_4afc = {...data.rows[0].cells.konkle_4afc, status, mean: null, sd: null, n: 0};
    assert.deepEqual(aggregateScore(data, data.rows[0], scoreGroups[0]),
      {status: status === "not_applicable" ? "unavailable" : status, value: null});
  }
  for (const change of [
    data => { data.columns = data.columns.filter(c => c.id !== "konkle_4afc"); },
    data => { data.columns.push({...data.columns.find(c => c.id === "konkle_4afc"), id: "duplicate"}); },
    data => { data.columns.find(c => c.id === "konkle_4afc").metric = "wrong_metric"; },
    data => { data.columns.find(c => c.id === "konkle_4afc").direction = "min"; },
  ]) {
    const data = fixture();
    change(data);
    assert.equal(aggregateScore(data, data.rows[0], scoreGroups[0]).value, null);
  }
});

test("visual-only models have no word score even when a newer word test is missing", () => {
  const data = fixture();
  const row = data.rows[0];
  for (const id of scoreGroups[0].benchmarks) {
    row.cells[id] = {...row.cells[id], status: id === "konkle_4afc" ? "incomplete" : "not_applicable", n: 0};
  }
  assert.equal(aggregateScore(data, row, scoreGroups[0]).status, "not_applicable");
  assert.equal(aggregateScore(data, row, scoreGroups[1]).status, "complete");
});

test("chart labels, scales and dataset selection survive a feed refresh", () => {
  const {container} = dom();
  try {
    const data = fixture();
    data.rows[0].condition.dataset = "SAYCam-S";
    const second = structuredClone(data.rows[0]);
    second.id = second.condition.id = "babyview";
    second.condition.dataset = "BabyView";
    second.condition.label = '<img src=x onerror="alert(1)">';
    data.rows.push(second);
    renderScores(data, container);
    assert.equal(container.querySelectorAll("figure").length, 3);
    assert.equal(container.querySelectorAll("table").length, 0);
    assert.match(container.textContent, /Word learning/);
    assert.match(container.textContent, /Visual representation/);
    assert.deepEqual([...container.querySelectorAll(".score-legend li")].map(node => node.textContent),
      ["Streaming", "Offline", "References"]);
    assert.equal(container.querySelector('[data-score="word"] .score-direction').textContent, "Higher is better");
    assert.match(container.textContent, /20\.0%/);
    assert.equal(parseFloat(container.querySelector(".score-fill").style.width), 20);
    assert.equal(container.querySelector(".score-baseline").style.left, "25%");
    const select = container.querySelector("select");
    for (const option of select.querySelectorAll("option")) option.selected = option.value === "BabyView";
    renderScores(data, container);
    assert.equal(container.querySelector(".score-row").dataset.resultId, "babyview");
    assert.ok(container.textContent.includes(second.condition.label));
    assert.equal(container.querySelectorAll("img").length, 0);
  } finally { delete globalThis.document; }
});

test("missing results have text but no bar, while zero accuracy has a real zero-width bar", () => {
  const {container} = dom();
  try {
    const data = fixture();
    for (const id of scoreGroups[0].benchmarks) data.rows[0].cells[id].mean = 0;
    data.rows[0].cells.imagenet_linear = {...data.rows[0].cells.imagenet_linear,
      status: "incomplete", mean: null, sd: null, n: 0, protocols: []};
    renderScores(data, container);
    const word = container.querySelector('[data-score="word"]');
    const visual = container.querySelector('[data-score="visual"]');
    assert.match(word.textContent, /0\.0%/);
    assert.equal(parseFloat(word.querySelector(".score-fill").style.width), 0);
    assert.match(visual.textContent, /Awaiting results/);
    assert.equal(visual.querySelector(".score-track"), null);
  } finally { delete globalThis.document; }
});

test("the chart renderer retains the last valid results on refresh failure", async () => {
  const {container, status} = dom();
  let available = true;
  const fetcher = async () => new Response(JSON.stringify(fixture()), {status: available ? 200 : 502});
  const controller = startBenchmarks({container, status, repository: fixture().results_repo, fetcher,
    renderer: renderScores, interval: 1000000});
  try {
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(status.hidden, true);
    const original = container.innerHTML;
    available = false;
    await controller.refresh();
    assert.equal(container.innerHTML, original);
    assert.match(status.textContent, /Live refresh is unavailable/);
  } finally { controller.stop(); delete globalThis.document; }
});


test("requested references remain unscored until their published rows arrive", () => {
  const {container} = dom();
  try {
    const data = fixture();
    data.rows[0].condition.dataset = "SAYCam-S";
    data.rows[0].condition.label = "BabyCL";
    data.rows[0].condition.regime = "continual";
    renderScores(data, container);
    assert.equal(container.querySelectorAll(".reference-pending").length, 6);
    assert.equal(container.querySelectorAll(".reference-pending .score-track").length, 0);
    assert.deepEqual([...container.querySelector('[data-score="word"]').querySelectorAll(".score-name")]
      .map(node => node.textContent), ["BabyCL", "BabyCL", "CVCL"]);
    for (const [id, label, regime] of [["cvcl", "Offline CVCL", "offline"], ["iid", "IID BabyCL", "IID"]]) {
      const row = structuredClone(data.rows[0]);
      row.id = row.condition.id = id;
      row.condition.label = label;
      row.condition.regime = regime;
      data.rows.push(row);
    }
    renderScores(data, container);
    assert.equal(container.querySelectorAll(".reference-pending").length, 0);
    assert.equal(container.querySelectorAll(".score-fill").length, 9);
    assert.equal(container.querySelectorAll('[data-result-id="iid"]').length, 3);
    assert.deepEqual([...container.querySelector('[data-score="word"]').querySelectorAll(".score-name")]
      .map(node => node.textContent), ["BabyCL", "BabyCL", "CVCL"]);
    assert.equal(container.querySelectorAll('.score-regime[data-regime="offline"]').length, 3);
    assert.equal(methodLabel(data.rows.find(row => row.id === "iid")), "BabyCL (Offline)");
  } finally { delete globalThis.document; }
});


test("incompatible and inapplicable tests do not promise a future score", () => {
  const {container} = dom();
  try {
    const data = fixture();
    data.schema_version = 2;
    const complete = structuredClone(data.rows[0]);
    complete.id = complete.condition.id = "complete";
    data.rows.push(complete);
    data.rows[0].cells.labeled_s_4afc = {...data.rows[0].cells.labeled_s_4afc,
      status: "incompatible", mean: null, sd: null};
    data.rows[0].cells.imagenet_linear = {...data.rows[0].cells.imagenet_linear,
      status: "not_applicable", n: 0, mean: null, sd: null, protocols: [], reason: "Unavailable category readout"};
    renderScores(data, container);
    assert.match(container.textContent, /Not comparable/);
    assert.match(container.textContent, /Not scored/);
    assert.doesNotMatch(container.textContent, /Awaiting results/);
    for (const id of ["word", "visual"]) {
      assert.equal(container.querySelector(`[data-score="${id}"] [data-result-id="${data.rows[0].id}"] .score-fill`), null);
    }
    assert.ok(container.querySelector(`[data-score="shape"] [data-result-id="${data.rows[0].id}"] .score-fill`));
  } finally { delete globalThis.document; }
});

test("a changed benchmark schema yields one chart notice, not pending model rows", () => {
  const {container} = dom();
  try {
    const data = fixture();
    data.columns = data.columns.filter(column => column.id !== "imagenet_linear");
    for (const row of data.rows) delete row.cells.imagenet_linear;
    renderScores(data, container);
    const visual = container.querySelector('[data-score="visual"]');
    assert.match(visual.textContent, /Score unavailable/);
    assert.equal(visual.querySelectorAll(".score-row").length, 0);
    assert.equal(container.querySelector('[data-score="word"]').querySelectorAll(".score-fill").length, 1);
  } finally { delete globalThis.document; }
});

test("word charts follow available scores when switching datasets and refreshing", () => {
  const {container} = dom();
  try {
    const data = fixture();
    data.schema_version = 2;
    const first = data.rows[0];
    first.condition.dataset = "SAYCam-S";
    for (const dataset of ["KrishnaCam", "Walking Tours", "ImageNet"]) {
      const row = structuredClone(first);
      row.id = row.condition.id = dataset;
      row.condition.dataset = dataset;
      for (const id of scoreGroups[0].benchmarks) {
        row.cells[id] = {...row.cells[id], status: "not_applicable", mean: null, sd: null,
          n: 0, protocols: [], reason: "Visual-only model"};
      }
      data.rows.push(row);
    }
    renderScores(data, container);
    const select = container.querySelector("select");
    for (const dataset of ["KrishnaCam", "Walking Tours", "ImageNet", "SAYCam-S"]) {
      for (const option of select.querySelectorAll("option")) option.selected = false;
      [...select.querySelectorAll("option")].find(option => option.value === dataset).selected = true;
      select.dispatchEvent(new document.defaultView.Event("change"));
      assert.equal(container.querySelectorAll('[data-score="word"]').length, dataset === "SAYCam-S" ? 1 : 0);
      assert.ok(container.querySelector('[data-score="visual"]'));
      assert.ok(container.querySelector('[data-score="shape"]'));
    }
    for (const status of ["incomplete", "incompatible"]) {
      first.cells.konkle_4afc = {...first.cells.konkle_4afc, status, mean: null, sd: null};
      renderScores(data, container);
      assert.equal(container.querySelector('[data-score="word"]'), null);
    }
    for (const id of scoreGroups[0].benchmarks) {
      first.cells[id] = {...first.cells[id], status: "complete", mean: 0, sd: 0};
    }
    renderScores(data, container);
    assert.equal(container.querySelector('[data-score="word"] .score-value').textContent, "0.0%");
  } finally { delete globalThis.document; }
});


test("charts separate regimes and sort scores descending with unscored rows last", () => {
  const {container} = dom();
  try {
    const data = fixture();
    const original = data.rows[0];
    data.rows = [
      ["offline-missing", "offline", null], ["reference", "supervised reference", 0.95],
      ["stream-low", "continual", 0.1], ["offline-low", "IID", 0.2],
      ["stream-missing", "streaming", null], ["stream-high", "streaming", 0.9],
      ["offline-high", "offline", 0.8], ["stream-zero", "continual", 0],
    ].map(([id, regime, mean]) => {
      const row = structuredClone(original);
      row.id = row.condition.id = id;
      row.condition.regime = regime;
      row.condition.label = id;
      for (const cell of Object.values(row.cells)) {
        Object.assign(cell, mean === null ? {status: "incomplete", mean: null, sd: null, n: 0, protocols: []} : {mean});
      }
      return row;
    });
    const before = structuredClone(data);
    renderScores(data, container);
    for (const chart of container.querySelectorAll("figure")) {
      assert.deepEqual([...chart.querySelectorAll(".score-regime")].map(block => block.dataset.regime),
        ["streaming", "offline", "reference"]);
      assert.deepEqual([...chart.querySelectorAll(".score-row")].map(row => row.dataset.resultId),
        ["stream-high", "stream-low", "stream-zero", "stream-missing", "offline-high", "offline-low", "offline-missing", "reference"]);
      assert.equal(chart.querySelector('[data-result-id="reference"]').dataset.regime, "reference");
      assert.equal(chart.querySelector('[data-result-id="reference"] .score-name').textContent, "reference");
      assert.doesNotMatch(chart.textContent, /\((Streaming|Offline|Reference)\)/);
    }
    assert.deepEqual(data, before);
    assert.equal(methodLabel(data.rows[1]), "reference (Reference)");
  } finally { delete globalThis.document; }
});

test("shape bias uses its own metric, direction and 50% no-preference line", () => {
  const {container} = dom();
  try {
    const data = fixture();
    const row = data.rows[0];
    row.cells.shape_bias.mean = 0.81;
    assert.deepEqual(aggregateScore(data, row, shapeBiasGroup), {status: "complete", value: 81});
    renderScores(data, container);
    const chart = container.querySelector('[data-score="shape"]');
    assert.equal(chart.querySelector(".score-value").textContent, "81.0%");
    assert.equal(parseFloat(chart.querySelector(".score-fill").style.width), 81);
    assert.equal(chart.querySelector(".score-baseline").style.left, "50%");
    assert.match(chart.textContent, /Dashed line: no preference \(50%\)/);
    assert.match(chart.textContent, /higher = more shape-biased, like children/);
    assert.doesNotMatch(chart.textContent, /Higher is better|chance/);
    for (const group of scoreGroups) assert.ok(Math.abs(aggregateScore(data, row, group).value - 20) < 1e-12);
    const column = data.columns.find(c => c.benchmark === "shape_bias");
    column.id = "shape_preference";
    row.cells.shape_preference = row.cells.shape_bias;
    delete row.cells.shape_bias;
    renderScores(data, container);
    assert.equal(container.querySelector('[data-score="shape"] .score-value').textContent, "81.0%");
  } finally { delete globalThis.document; }
});

test("shape-bias missing, incompatible, inapplicable and changed-schema results never become zero bars", () => {
  const {container} = dom();
  try {
    for (const status of ["incomplete", "incompatible", "not_applicable"]) {
      const data = fixture();
      data.schema_version = 2;
      data.rows[0].cells.shape_bias = {...data.rows[0].cells.shape_bias,
        status, mean: null, sd: null, n: 0, protocols: [],
        ...(status === "not_applicable" ? {reason: "Not supported"} : {})};
      renderScores(data, container);
      const chart = container.querySelector('[data-score="shape"]');
      assert.equal(chart.querySelector(".score-track"), null);
      assert.match(chart.textContent, status === "incomplete" ? /Awaiting results/ :
        status === "incompatible" ? /Not comparable/ : /No applicable results/);
    }
    for (const change of [
      data => { data.columns.find(c => c.id === "shape_bias").metric = "accuracy"; },
      data => { data.columns.find(c => c.id === "shape_bias").unit = "number"; },
      data => { data.columns.find(c => c.id === "shape_bias").direction = "min"; },
      data => {
        data.columns = data.columns.filter(c => c.id !== "shape_bias");
        delete data.rows[0].cells.shape_bias;
      },
      data => {
        data.columns.push({...data.columns.find(c => c.id === "shape_bias"), id: "duplicate"});
        data.rows[0].cells.duplicate = structuredClone(data.rows[0].cells.shape_bias);
      },
    ]) {
      const data = fixture();
      change(data);
      renderScores(data, container);
      const chart = container.querySelector('[data-score="shape"]');
      assert.match(chart.textContent, /Score unavailable/);
      assert.equal(chart.querySelector(".score-row"), null);
    }
  } finally { delete globalThis.document; }
});
