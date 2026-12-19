"use strict";

const byId = id => document.getElementById(id);
const fmt = (value, digits = 0) => Number.isFinite(value)
  ? value.toLocaleString("en-US", {minimumFractionDigits: digits, maximumFractionDigits: digits})
  : "—";
const unit = (value, suffix, digits = 0) => Number.isFinite(value) ? `${fmt(value, digits)}${suffix}` : "—";
const seconds = (value, digits = 0) => unit(value, " s", digits);
const pct = (value, digits = 1) => unit(value, "%", digits);
const percentPoints = fraction => Number.isFinite(fraction) ? fraction * 100 : null;
const range = (values, format) => values ? values.map(format).join(" to ") : "—";
const setText = (id, value) => { byId(id).textContent = value; };
const policies = {
  greedy: ["Greedy", "var(--baseline)"],
  batched: ["Batched Hungarian", "var(--blue)"],
  value_aware: ["Value-aware matching", "var(--purple)"],
  fluid_rebalance: ["Fluid rebalancing", "var(--green)"],
  lookahead_rebalance: ["Lookahead rebalancing", "var(--orange)"],
};
const regimeNames = {shortage: "Shortage", tight: "Tight", mid: "Mid-supply", abundant: "Abundant"};
const policyName = id => policies[id]?.[0] ?? DATA.labels[id] ?? id;
const color = id => policies[id]?.[1] ?? "var(--baseline)";
const regimes = DATA.regime_order.filter(id => DATA.studies[id]?.policies?.length);
const studyFor = id => DATA.studies[id];
const drawCount = study => study.n_draws_completed ?? study.n_bootstrap ?? 0;
const rowsFor = study => DATA.policy_order.map(id => study.policies.find(row => row.policy === id)).filter(Boolean);
const bestFor = study => study.best_policy ?? rowsFor(study)[0].policy;
const bestGain = regimes.flatMap(id => rowsFor(studyFor(id)).filter(row => row.policy !== "greedy")
  .map(row => ({regime: id, ...row})))
  .reduce((best, row) => !best || row.gain_vs_reference_pct > best.gain_vs_reference_pct ? row : best, null);
const state = {regime: bestGain?.regime ?? regimes[0], policy: null, metric: "wait"};

function html(tag, options = {}) {
  const node = document.createElement(tag);
  Object.assign(node, options);
  return node;
}

function svgElement(parent, tag, attributes) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  parent.append(node);
  return node;
}

function label(parent, x, y, value, anchor = "middle", className = "") {
  const node = svgElement(parent, "text", {x, y, "text-anchor": anchor, class: className});
  node.textContent = value;
}

function chart(id, title, width = 520, height = 206) {
  const host = byId(id);
  host.replaceChildren();
  const svg = svgElement(host, "svg", {viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": title});
  const tip = html("div", {className: "tooltip", hidden: true});
  tip.setAttribute("aria-hidden", "true");
  host.append(tip);
  function mark(parent, x, y, hitWidth, hitHeight, description, select) {
    const hit = svgElement(parent, "rect", {
      x, y, width: hitWidth, height: hitHeight, fill: "transparent", rx: 3, class: "mark",
      tabindex: 0, role: select ? "button" : "img", "aria-label": description,
    });
    const show = () => {
      tip.textContent = description;
      tip.hidden = false;
      const box = hit.getBoundingClientRect();
      const frame = host.getBoundingClientRect();
      const left = box.left + box.width / 2 - frame.left - tip.offsetWidth / 2;
      tip.style.left = `${Math.max(0, Math.min(left, frame.width - tip.offsetWidth))}px`;
      tip.style.top = `${Math.max(0, box.top - frame.top - tip.offsetHeight - 4)}px`;
    };
    hit.addEventListener("pointerenter", show);
    hit.addEventListener("pointerleave", () => { tip.hidden = true; });
    hit.addEventListener("focus", show);
    hit.addEventListener("blur", () => { tip.hidden = true; });
    if (select) {
      hit.dataset.select = "true";
      hit.addEventListener("click", select);
    } else {
      hit.addEventListener("click", show);
    }
    hit.addEventListener("keydown", event => {
      if (event.key === "Escape") tip.hidden = true;
      if (select && ["Enter", " "].includes(event.key)) {
        event.preventDefault();
        select();
      }
    });
    return hit;
  }
  const empty = () => {
    host.replaceChildren(html("p", {className: "empty", textContent: "No saved data for this chart."}));
  };
  return {svg, width, height, mark, empty};
}

function scale(min, max, start, end) {
  return value => start + (value - min) * (end - start) / (max - min);
}

function axisRange(values, includeZero = false) {
  const finite = values.filter(Number.isFinite);
  const lo = Math.min(...finite, includeZero ? 0 : Infinity);
  const hi = Math.max(...finite, includeZero ? 0 : -Infinity);
  if (!finite.length) return [0, 1];
  const rough = (hi - lo || Math.abs(hi) * 0.2 || 1) / 4;
  const base = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].find(n => n * base >= rough) * base;
  const start = Math.floor(lo / step) * step;
  const end = Math.ceil(hi / step) * step;
  return start === end ? [start - step, end + step] : [start, end];
}

const plot = {left: 43, right: 504, top: 14, bottom: 170};

function yAxis(c, min, max, format, bounds = plot) {
  const y = scale(min, max, bounds.bottom, bounds.top);
  for (let i = 0; i <= 4; i++) {
    const value = min + (max - min) * i / 4;
    svgElement(c.svg, "line", {x1: bounds.left, x2: bounds.right, y1: y(value), y2: y(value), stroke: "var(--grid)"});
    label(c.svg, bounds.left - 7, y(value) + 4, format(value), "end");
  }
  return y;
}

function line(svg, points, stroke, width = 2, extra = {}) {
  svgElement(svg, "polyline", {points: points.map(p => p.join(",")).join(" "), stroke, "stroke-width": width,
    "stroke-linejoin": "round", "stroke-linecap": "round", fill: "none", ...extra});
}

function circle(svg, cx, cy, fill, radius = 4) {
  svgElement(svg, "circle", {cx, cy, r: radius, fill, stroke: "white", "stroke-width": 1.2});
}

function renderHighlights() {
  const s = DATA.eda.summary;
  const median = DATA.validation.quantiles.find(q => q.quantile === 0.5);
  if (regimes.length > 1 && bestGain?.regime === "shortage" && bestGain.policy.endsWith("_rebalance")) {
    setText("brief-takeaway", "Rebalancing saves the most time in the driver shortage scenario.");
  }
  setText("stat-trips", fmt(s.trips));
  byId("error-stat").hidden = !median;
  if (median) setText("stat-error", seconds(Math.abs(median.simulated_wait - median.held_out_wait), 1));
  const cells = regimes.reduce((sum, id) => {
    const study = studyFor(id);
    return sum + drawCount(study) * (study.n_replications ?? 0) * rowsFor(study).length;
  }, 0);
  setText("stat-runs", fmt(cells));
  byId("runs-stat").hidden = !regimes.length;
}

const metrics = {
  gain: {
    title: "Wait reduction vs. greedy", format: value => pct(value),
    axis: value => pct(value, Number.isInteger(value) ? 0 : 1),
    data: (row, study) => [row.gain_vs_reference_pct, study.percent_intervals[row.policy]], zero: true,
  },
  wait: {
    title: "Mean rider wait", format: value => seconds(value),
    axis: value => seconds(value), data: row => [row.mean_wait_seconds, row.mean_wait_ci],
  },
  service: {
    title: "Riders served", format: value => pct(value),
    axis: value => pct(value, Number.isInteger(value) ? 0 : 1),
    data: row => [percentPoints(row.fraction_served), row.fraction_served_ci?.map(percentPoints)],
  },
};

function seriesDot(id) {
  const dot = html("span", {className: "dot"});
  dot.style.setProperty("--series", color(id));
  dot.setAttribute("aria-hidden", "true");
  return dot;
}

function renderPolicyChart(study) {
  const metric = metrics[state.metric];
  const rows = rowsFor(study).map(row => ({id: row.policy, point: metric.data(row, study)}));
  const [min, max] = axisRange(rows.flatMap(({point: [value, interval]}) => [value, ...(interval ?? [])]), metric.zero);
  const ticks = Array.from({length: 5}, (_, i) => min + i * (max - min) / 4);
  const x = scale(min, max, 0, 100);
  const frame = html("div", {className: "policy-chart"});
  setText("metric-title", metric.title);
  const anyIntervals = rows.some(row => row.id !== "greedy" && row.point[1]);
  setText("metric-note", anyIntervals ? "95% bootstrap intervals." : "");

  for (const {id, point: [value, interval]} of rows) {
    const button = html("button", {className: "policy-row", type: "button"});
    button.dataset.policy = id;
    const description = `${policyName(id)}, ${metric.format(value)}${interval ? `, interval ${range(interval, metric.format)}` : ""}`;
    button.title = description;
    button.setAttribute("aria-label", description);
    const name = html("span", {className: "policy-label"});
    name.append(seriesDot(id), policyName(id));
    const track = html("span", {className: "policy-track"});
    track.style.setProperty("--series", color(id));
    for (const tick of ticks) {
      const grid = html("span", {className: tick === 0 ? "tick reference" : "tick"});
      grid.style.left = `${x(tick)}%`;
      track.append(grid);
    }
    if (interval?.every(Number.isFinite)) {
      const band = html("span", {className: "policy-band"});
      band.style.left = `${x(interval[0])}%`;
      band.style.width = `${x(interval[1]) - x(interval[0])}%`;
      track.append(band);
    }
    if (Number.isFinite(value)) {
      const point = html("span", {className: "policy-point"});
      point.style.left = `${x(value)}%`;
      track.append(point);
    }
    button.append(name, track, html("span", {className: "policy-number", textContent: metric.format(value)}));
    button.addEventListener("click", () => selectPolicy(id));
    frame.append(button);
  }
  const axis = html("div", {className: "policy-axis"});
  const axisTrack = html("span", {className: "policy-track"});
  for (const tick of ticks) {
    const tickLabel = html("span", {className: "axis-label", textContent: metric.axis(tick)});
    tickLabel.style.left = `${x(tick)}%`;
    axisTrack.append(tickLabel);
  }
  axis.append(html("span"), axisTrack);
  frame.append(axis);
  byId("policy-chart").replaceChildren(frame);
}

function fleetWorth(study, id) {
  const worth = study.vehicles_worth?.[id];
  if (id === "greedy" || !study.cars_priceable || !worth) return "—";
  const prefix = worth.fraction_draws_lower_bound > 0 ? "≥ " : "";
  return `${prefix}${fmt(worth.vehicles_worth_mean)}`;
}

function renderInsight(study, row) {
  const id = row.policy;
  const greedy = rowsFor(study).find(p => p.policy === "greedy");
  const tied = study.indifference_set ?? [];
  const isTied = tied.length > 1 && tied.includes(id);
  const isBest = id === bestFor(study);
  const context = isTied ? "Tied for lowest wait" : isBest ? "Lowest mean wait" : "Selected policy";
  setText("focus-context", id === "greedy" ? "Greedy baseline" : context);
  setText("focus-title", policyName(id));
  const shareFirst = pct(percentPoints(row.probability_ranked_first), 0);
  setText("focus-note", shareFirst === "—" ? "" : `First in ${shareFirst} of resamples`);
  setText("focus-value", pct(row.gain_vs_reference_pct));
  const interval = study.percent_intervals[id];
  setText("focus-interval", interval && id !== "greedy"
    ? `95% interval ${range(interval, v => pct(v))}` : "At the same fleet size");
  setText("focus-wait", seconds(row.mean_wait_seconds));
  setText("focus-comparison", id === "greedy" ? "Reference wait" : `${seconds(greedy?.mean_wait_seconds)} with greedy`);
  setText("focus-service", pct(percentPoints(row.fraction_served)));
  const serviceDelta = percentPoints(row.fraction_served) - percentPoints(greedy?.fraction_served);
  const deltaLabel = Number.isFinite(row.fraction_served) && Number.isFinite(greedy?.fraction_served)
    ? `${serviceDelta > 0 ? "+" : ""}${fmt(serviceDelta, 1)} pts vs. greedy` : "";
  setText("focus-service-note", id === "greedy" ? "Reference service rate" : deltaLabel);

  const worth = fleetWorth(study, id);
  const bounded = study.vehicles_worth?.[id]?.fraction_draws_lower_bound > 0;
  let note = "To match this wait";
  if (id === "greedy") note = "Reference fleet";
  else if (!study.fleet_curve) note = "No fleet curve available";
  else if (!study.cars_priceable) note = "Greedy wait plateaus";
  else if (worth === "—") note = "Estimate unavailable";
  else if (bounded) {
    note = `Lower bound · ${fmt(study.fleet_curve.fleet_sizes.at(-1))} total tested`;
  }
  setText("focus-cars", worth);
  byId("focus-cars").classList.toggle("unavailable", worth === "—");
  setText("focus-cars-note", note);
}

function renderFleet(study, row) {
  const c = chart("fleet-chart", "Greedy mean wait by fleet size and selected policy wait");
  const curve = study.fleet_curve;
  if (!curve?.fleet_sizes.length) {
    setText("fleet-note", "Fleet-equivalence data is unavailable.");
    c.empty();
    return;
  }
  const sizes = curve.fleet_sizes;
  const values = curve.mean_wait_seconds;
  const target = row.policy === "greedy" ? null : row.mean_wait_seconds;
  const [min, max] = axisRange([...values, target]);
  const bounds = {...plot, left: 51, right: 495, top: 15};
  const y = yAxis(c, min, max, value => seconds(value), bounds);
  const x = sizes.length === 1 ? () => (bounds.left + bounds.right) / 2
    : scale(sizes[0], sizes.at(-1), bounds.left, bounds.right);
  const points = sizes.map((n, i) => [x(n), y(values[i])]);
  const baseline = x(study.fleet_size);
  svgElement(c.svg, "line", {x1: baseline, x2: baseline, y1: bounds.top, y2: bounds.bottom,
    stroke: "var(--baseline)", "stroke-dasharray": "3 3", opacity: 0.65});
  if (target !== null) {
    line(c.svg, [[bounds.left, y(target)], [bounds.right, y(target)]], color(row.policy), 1.8, {"stroke-dasharray": "5 4"});
  }
  line(c.svg, points, "var(--baseline)");
  points.forEach(([cx, cy], i) => {
    circle(c.svg, cx, cy, "var(--baseline)");
    c.mark(c.svg, cx - 12, cy - 12, 24, 24, `${fmt(sizes[i])} greedy cars · ${seconds(values[i], 1)} mean wait`);
    if (i === 0 || sizes[i] === study.fleet_size || i === sizes.length - 1) label(c.svg, cx, 190, fmt(sizes[i]));
  });
  let note = `Greedy tested up to ${fmt(sizes.at(-1))} cars.`;
  if (target !== null) {
    note = `Dashed line marks ${policyName(row.policy)} at ${seconds(target)}.`;
    if (target < Math.min(...values)) note += ` Below greedy’s best tested wait with up to ${fmt(sizes.at(-1))} cars.`;
  }
  setText("fleet-note", note);
}

function renderSupply() {
  const c = chart("supply-chart", "Wait reduction relative to greedy across supply scenarios");
  const studies = regimes.map(studyFor);
  const names = DATA.policy_order.filter(id => id !== "greedy" && studies.some(s => rowsFor(s).some(p => p.policy === id)));
  const bounds = {...plot, left: 47, right: 490};
  const [min, max] = axisRange(studies.flatMap(s => rowsFor(s).map(p => p.gain_vs_reference_pct)), true);
  const y = yAxis(c, min, max, value => pct(value, 0), bounds);
  const fleets = studies.map(s => s.fleet_size);
  const x = fleets.length === 1 ? () => (bounds.left + bounds.right) / 2
    : scale(fleets[0], fleets.at(-1), bounds.left, bounds.right);
  const current = x(studyFor(state.regime).fleet_size);
  svgElement(c.svg, "line", {x1: current, x2: current, y1: bounds.top, y2: bounds.bottom,
    stroke: "var(--orange)", "stroke-dasharray": "3 3", opacity: 0.45});
  fleets.forEach(fleet => label(c.svg, x(fleet), 190, fmt(fleet), "middle", x(fleet) === current ? "emphasis" : ""));
  const legend = [];
  for (const id of names) {
    const key = html("span");
    key.append(seriesDot(id), policyName(id));
    legend.push(key);
    const points = studies.flatMap((s, i) => {
      const row = rowsFor(s).find(p => p.policy === id);
      return row ? [{cx: x(s.fleet_size), cy: y(row.gain_vs_reference_pct), i, row}] : [];
    });
    line(c.svg, points.map(p => [p.cx, p.cy]), color(id));
    points.forEach(({cx, cy}) => circle(c.svg, cx, cy, color(id)));
  }
  // One target per fleet keeps nearly overlapping policy lines easy to inspect.
  fleets.forEach((fleet, i) => {
    const info = rowsFor(studies[i]).filter(p => p.policy !== "greedy")
      .map(p => `${policyName(p.policy)} ${pct(p.gain_vs_reference_pct)}`);
    const switchToFleet = () => {
      selectRegime(regimes[i]);
      byId("regimes").querySelector('[aria-pressed="true"]').focus();
    };
    c.mark(c.svg, x(fleet) - 16, bounds.top, 32, bounds.bottom - bounds.top,
      `${fmt(fleet)} cars · ${info.join(" · ")}`, switchToFleet);
  });
  byId("supply-legend").replaceChildren(...legend);
}

function renderTable(study) {
  const table = byId("policy-table");
  table.replaceChildren(...rowsFor(study).map(row => {
    const id = row.policy;
    const tr = html("tr");
    tr.dataset.policy = id;
    const th = html("th", {scope: "row"});
    const button = html("button", {type: "button", className: "table-policy"});
    button.append(seriesDot(id), policyName(id));
    button.addEventListener("click", () => selectPolicy(id));
    th.append(button);
    tr.append(th);
    const values = [
      [seconds(row.mean_wait_seconds), range(row.mean_wait_ci, v => seconds(v, 1))],
      [pct(row.gain_vs_reference_pct), range(study.percent_intervals[id], v => pct(v))],
      [pct(percentPoints(row.fraction_served)), range(row.fraction_served_ci, v => pct(percentPoints(v)))],
      [pct(percentPoints(row.probability_ranked_first), 0)],
      [fleetWorth(study, id)],
    ];
    for (const [textContent, interval] of values) {
      const cell = html("td", {textContent});
      if (interval && interval !== "—") cell.title = `95% interval ${interval}`;
      tr.append(cell);
    }
    return tr;
  }));
  const tied = study.indifference_set ?? [];
  const nominal = study.nominal_ranking?.[0];
  const ratio = study.variance_decomposition_reference_vs_best?.input_uncertainty_ratio;
  setText("table-context", tied.length > 1
    ? `Statistically tied at the top: ${tied.map(policyName).join(" and ")}.`
    : `${policyName(bestFor(study))} has the lowest mean wait across the bootstrap runs.`);
  setText("uncertainty-note", [
    nominal ? `Without resampling, ${policyName(nominal)} ranks first.` : "",
    Number.isFinite(ratio) ? `For the greedy-to-best wait difference, across-draw variance is ${fmt(ratio, 2)}× within-draw variance.` : "",
    study.cars_priceable ? "≥ marks a fleet estimate bounded by the tested range." : "",
  ].filter(Boolean).join(" "));
}

function selectPolicy(id) {
  state.policy = id;
  const study = studyFor(state.regime);
  const row = rowsFor(study).find(p => p.policy === id);
  for (const button of byId("policy-chart").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.policy === id));
  }
  for (const tr of byId("policy-table").rows) {
    const selected = tr.dataset.policy === id;
    tr.classList.toggle("selected", selected);
    tr.querySelector("button").setAttribute("aria-pressed", String(selected));
  }
  renderInsight(study, row);
  renderFleet(study, row);
}

function selectRegime(id) {
  state.regime = id;
  setText("fleet-context", id === "shortage" ? "Shortage scenario below calibrated supply" : "Within calibrated supply range");
  for (const button of byId("regimes").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.regime === id));
  }
  const study = studyFor(id);
  renderPolicyChart(study);
  renderSupply();
  renderTable(study);
  selectPolicy(bestFor(study));
}

function saveCSV() {
  const study = studyFor(state.regime);
  const header = [
    "fleet_size", "policy", "completed_draws", "replications_per_draw", "mean_wait_seconds",
    "wait_ci_low", "wait_ci_high", "wait_reduction_percent", "reduction_ci_low", "reduction_ci_high",
    "riders_served_fraction", "service_ci_low", "service_ci_high", "fraction_ranked_first",
    "extra_greedy_cars", "fleet_lower_bound_draw_fraction",
  ];
  const rows = rowsFor(study).map(row => {
    const worth = study.cars_priceable && row.policy !== "greedy" ? study.vehicles_worth?.[row.policy] : null;
    return [
      study.fleet_size, policyName(row.policy), drawCount(study), study.n_replications, row.mean_wait_seconds,
      ...(row.mean_wait_ci ?? ["", ""]), row.gain_vs_reference_pct, ...(study.percent_intervals[row.policy] ?? ["", ""]),
      row.fraction_served, ...(row.fraction_served_ci ?? ["", ""]), row.probability_ranked_first,
      worth?.vehicles_worth_mean, worth?.fraction_draws_lower_bound,
    ];
  });
  const body = [header, ...rows].map(row => row.map(value => `"${String(value ?? "").replaceAll('"', '""')}"`).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([body], {type: "text/csv;charset=utf-8"}));
  const link = html("a", {href: url, download: `dispatch-${state.regime}-${study.fleet_size}.csv`});
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function setupBenchmark() {
  byId("study-content").hidden = !regimes.length;
  byId("study-empty").hidden = !!regimes.length;
  byId("policy-details").hidden = !regimes.length;
  byId("print-brief").hidden = !regimes.length;
  if (!regimes.length) return;
  for (const id of regimes) {
    const button = html("button", {type: "button"});
    button.dataset.regime = id;
    button.append(html("strong", {textContent: `${fmt(studyFor(id).fleet_size)} cars`}),
      html("span", {textContent: regimeNames[id]}));
    button.addEventListener("click", () => selectRegime(id));
    byId("regimes").append(button);
  }
  byId("metrics").addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    state.metric = button.dataset.metric;
    for (const control of byId("metrics").querySelectorAll("button")) {
      control.setAttribute("aria-pressed", String(control === button));
    }
    renderPolicyChart(studyFor(state.regime));
    selectPolicy(state.policy);
  });
  byId("csv").addEventListener("click", saveCSV);
  byId("print-brief").addEventListener("click", () => window.print());
  selectRegime(state.regime);
}

function validationBadge(labelText, value, threshold, passes, comparison) {
  const badge = html("p");
  badge.append(`${labelText} `, html("b", {textContent: fmt(value, 3)}),
    ` (target ${comparison} ${fmt(threshold, 2)}) `,
    html("span", {className: passes ? "status-pass" : "status-fail", textContent: passes ? "Pass" : "Outside target"}));
  return badge;
}

function renderValidation() {
  const v = DATA.validation;
  const waitThreshold = v.wait_ks_threshold ?? 0.10;
  const cosineThreshold = v.hour_of_day_cosine_threshold ?? 0.90;
  const counts = [v.held_out_trips && `${fmt(v.held_out_trips)} observed trips`,
    v.simulated_completed && `${fmt(v.simulated_completed)} simulated completions`].filter(Boolean);
  setText("validation-context", ["Ten calibration weekdays, four held-out weekdays", ...counts].join(" · "));
  byId("validation-summary").append(
    validationBadge("Wait-time KS", v.wait_ks_distance, waitThreshold, v.wait_ks_pass ?? v.wait_ks_distance <= waitThreshold, "≤"),
    validationBadge("Hourly trip shape (cosine)", v.hour_of_day_cosine, cosineThreshold,
      v.hour_of_day_cosine_pass ?? v.hour_of_day_cosine >= cosineThreshold, "≥"),
  );
  const approach = byId("quantile-metrics").querySelector('[data-metric="approach"]');
  approach.hidden = !v.quantiles.some(q => Number.isFinite(q.held_out_approach));
  byId("quantile-metrics").addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    for (const control of byId("quantile-metrics").querySelectorAll("button")) {
      control.setAttribute("aria-pressed", String(control === button));
    }
    renderQuantiles(button.dataset.metric);
  });
  renderQuantiles("wait");
  renderCalibration(waitThreshold);
}

function renderQuantiles(metric) {
  const c = chart("quantile-chart", "Observed and simulated quantiles in seconds");
  const q = DATA.validation.quantiles;
  if (!q.length) { c.empty(); return; }
  const rows = q.map(r => [
    `p${Math.round(r.quantile * 100)}`, r[`held_out_${metric}`], r[`simulated_${metric}`],
  ]);
  const [, max] = axisRange(rows.flatMap(row => row.slice(1)), true);
  const y = yAxis(c, 0, max, v => seconds(v));
  const width = (plot.right - plot.left) / rows.length;
  rows.forEach(([percentile, real, simulated], i) => {
    const x = plot.left + width * (i + 0.5);
    line(c.svg, [[x - 6, y(real)], [x + 6, y(simulated)]], "var(--baseline)", 1);
    circle(c.svg, x - 6, y(real), "var(--blue)", 5);
    circle(c.svg, x + 6, y(simulated), "var(--orange)", 5);
    label(c.svg, x, 190, percentile, "middle", percentile === "p50" ? "emphasis" : "");
    c.mark(c.svg, x - width / 2, plot.top, width, plot.bottom - plot.top,
      `${percentile} · observed ${seconds(real, 1)} · simulated ${seconds(simulated, 1)}`);
  });
  const median = rows.find(row => row[0] === "p50");
  setText("quantile-note", median ? `Median ${metric} was ${seconds(median[1], 1)} observed and ${seconds(median[2], 1)} simulated.` : "");
}

function renderCalibration(threshold) {
  const c = chart("calibration-chart", "Calibration wait KS distances by fleet and same-zone pickup time", 520, 220);
  const rows = DATA.validation.grid;
  if (!rows.length) { c.empty(); return; }
  const uniqueSorted = values => [...new Set(values)].sort((a, b) => a - b);
  const fleets = uniqueSorted(rows.map(r => r.fleet_size));
  const pickup = uniqueSorted(rows.map(r => r.intra_zone_median_seconds));
  const best = rows.reduce((min, row) => row.ks_distance < min.ks_distance ? row : min);
  const left = 49, top = 7, width = 457 / fleets.length, height = 174 / pickup.length;
  const ramp = ["#e8edf7", "#cedaee", "#a9bfdf", "#708fbd", "#41669d", "#264979"];
  rows.forEach(row => {
    const x = left + fleets.indexOf(row.fleet_size) * width;
    const y = top + pickup.indexOf(row.intra_zone_median_seconds) * height;
    const step = Math.floor((1 - Math.min(1, row.ks_distance)) * (ramp.length - 0.001));
    const rect = svgElement(c.svg, "rect", {x: x + 1, y: y + 1, width: width - 2, height: height - 2, rx: 3, fill: ramp[step]});
    if (row.ks_distance <= threshold) {
      rect.setAttribute("stroke", row === best ? "var(--orange)" : "#fff");
      rect.setAttribute("stroke-width", row === best ? "2.5" : "1.2");
    }
    const value = svgElement(c.svg, "text", {x: x + width / 2, y: y + height / 2 + 3.5, "text-anchor": "middle",
      style: `fill:${step >= 4 ? "#fff" : "var(--ink)"};font-size:10px`});
    value.textContent = fmt(row.ks_distance, 2);
    c.mark(c.svg, x, y, width, height,
      `${fmt(row.fleet_size)} cars · ${seconds(row.intra_zone_median_seconds)} pickup · KS ${fmt(row.ks_distance, 3)}`);
  });
  pickup.forEach((time, i) => label(c.svg, left - 5, top + (i + 0.5) * height + 4, seconds(time), "end"));
  fleets.forEach((fleet, i) => label(c.svg, left + (i + .5) * width, 196, `${fmt(fleet / 1000, Number.isInteger(fleet / 1000) ? 0 : 1)}k`));
  label(c.svg, left + fleets.length * width / 2, 214, "Fleet size");
  setText("calibration-note", `Darker cells fit better. The outlined minimum is ${fmt(best.fleet_size)} cars at ${seconds(best.intra_zone_median_seconds)} same-zone pickup.`);
}

function renderDemand() {
  const c = chart("demand-chart", "Mean and range of requests per 15 minutes");
  const rows = DATA.eda.demand;
  if (!rows.length) { c.empty(); return; }
  const [, max] = axisRange(rows.map(row => row.max), true);
  const y = yAxis(c, 0, max, value => fmt(value));
  const width = (plot.right - plot.left) / rows.length;
  const x = i => plot.left + width * (i + 0.5);
  const limits = rows.map((row, i) => [x(i), y(row.max)]).concat(rows.map((row, i) => [x(i), y(row.min)]).reverse());
  svgElement(c.svg, "polygon", {points: limits.map(pair => pair.join(",")).join(" "), fill: "#e0e8fc"});
  line(c.svg, rows.map((row, i) => [x(i), y(row.mean)]), "var(--blue)", 2.5);
  rows.forEach((row, i) => {
    if (i % 4 === 0) label(c.svg, x(i), 190, row.slot);
    c.mark(c.svg, x(i) - width / 2, plot.top, width, plot.bottom - plot.top,
      `${row.slot} · mean ${fmt(row.mean)} requests · range ${fmt(row.min)} to ${fmt(row.max)}`);
  });
}

function renderComponents() {
  const c = chart("components-chart", "Hourly mean wait split into driver approach and rider boarding");
  const rows = DATA.eda.components;
  if (!rows.length) { c.empty(); return; }
  const [, max] = axisRange(rows.map(row => row.wait), true);
  const y = yAxis(c, 0, max, value => seconds(value));
  const width = (plot.right - plot.left) / rows.length;
  rows.forEach((row, i) => {
    const cx = plot.left + width * (i + 0.5);
    const x = cx - width * 0.27;
    svgElement(c.svg, "rect", {x, y: y(row.approach), width: width * 0.54, height: y(0) - y(row.approach), fill: "var(--blue)"});
    svgElement(c.svg, "rect", {x, y: y(row.wait), width: width * 0.54, height: y(row.approach) - y(row.wait), fill: "var(--orange)"});
    label(c.svg, cx, y(row.wait) - 5, seconds(row.wait), "middle", "emphasis");
    label(c.svg, cx, 190, `${row.hour}:00`);
    c.mark(c.svg, cx - width / 2, plot.top, width, plot.bottom - plot.top,
      `${row.hour}:00 · ${seconds(row.wait)} total · ${seconds(row.approach)} approach · ${seconds(row.boarding)} boarding`);
  });
}

const tripSummary = DATA.eda.summary;
setText("trip-context", tripSummary.days
  ? `${fmt(tripSummary.trips)} completed Uber trips across ${tripSummary.days} January weekdays, noon to 6 pm local time.`
  : "Observed Uber trips in the Manhattan study window.");
renderHighlights();
setupBenchmark();
renderValidation();
renderDemand();
renderComponents();

const links = [...document.querySelectorAll(".topbar nav a")];
const navSections = links.map(link => byId(link.hash.slice(1)));
const topbar = document.querySelector(".topbar");
let navFrame = null;
function markVisibleSection() {
  navFrame = null;
  const threshold = topbar.getBoundingClientRect().bottom + 28;
  const atBottom = window.scrollY > 0 && window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
  const current = (atBottom ? navSections.at(-1) : navSections.findLast(section => section.getBoundingClientRect().top <= threshold)) ?? navSections[0];
  for (const link of links) {
    if (link.hash === `#${current.id}`) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
function queueNavUpdate() {
  if (navFrame === null) navFrame = requestAnimationFrame(markVisibleSection);
}
function openAnchorDetails() {
  const target = byId(window.location.hash.slice(1));
  const disclosure = target?.closest("details");
  if (disclosure) disclosure.open = true;
  queueNavUpdate();
}
window.addEventListener("scroll", queueNavUpdate, {passive: true});
window.addEventListener("resize", queueNavUpdate);
window.addEventListener("hashchange", openAnchorDetails);
openAnchorDetails();
