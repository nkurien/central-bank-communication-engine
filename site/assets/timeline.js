import { bootstrapChrome, el, fmtDate, fmtSigned, loadJson, runBadge, svgEl } from "./common.js";

bootstrapChrome();

const SCORERS = [
  { key: "llm", label: "Language model (Qwen3)", color: "var(--hawk)", width: 2.3 },
  { key: "encoder", label: "Fine-tuned classifier", color: "var(--dove)", width: 2.0 },
  { key: "hand_list_v1", label: "Central bank word list", color: "var(--amber)", width: 1.5 },
  { key: "finbert", label: "FinBERT", color: "var(--plum)", width: 1.5 },
];

// Author-selected FOMC target-rate episodes (zero lower bound lasted Dec 2008 – Dec 2015).
const REGIMES = [
  { label: "2001 Cuts", start: "2001-01-01", end: "2001-12-31" },
  { label: "2008–15 ZLB", start: "2008-12-16", end: "2015-12-16" },
  { label: "COVID", start: "2020-03-01", end: "2022-02-28" },
  { label: "2022–23 Hikes", start: "2022-03-16", end: "2023-07-26" },
];

const TOPIC_LABELS = {
  inflation: "Inflation",
  labour: "Labour market",
  forward_guidance: "Forward guidance",
  growth: "Growth & activity",
  balance_sheet: "Balance sheet",
  financial_stability: "Financial stability",
  other: "Other / procedural",
};

function dateToMs(iso) {
  return Date.parse(`${iso}T12:00:00Z`);
}

function rollingAverage(items, key, windowSize) {
  const out = [];
  for (let i = 0; i < items.length; i++) {
    let sum = 0;
    let count = 0;
    for (let j = Math.max(0, i - windowSize + 1); j <= i; j++) {
      const v = items[j].scores[key];
      if (v !== undefined && v !== null) {
        sum += v;
        count += 1;
      }
    }
    out.push(count > 0 ? sum / count : null);
  }
  return out;
}

function buildTable(captionId, captionText, headers, rows) {
  const table = el("table", { class: "data-table" });
  headers.forEach((h, i) => table.style.setProperty(`--label-${i + 1}`, JSON.stringify(h.label)));
  table.append(
    el("caption", { id: captionId, text: captionText }),
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        headers.map((h) => el("th", { scope: "col", class: h.num ? "num" : "", text: h.label }))
      )
    ),
    el(
      "tbody",
      {},
      rows.map((cells) =>
        el(
          "tr",
          {},
          cells.map((cell, idx) =>
            idx === 0
              ? el("th", { scope: "row", text: cell })
              : el("td", { class: headers[idx].num ? "num mono" : "", text: cell })
          )
        )
      )
    )
  );
  return el(
    "div",
    { class: "table-wrapper", tabindex: "0", role: "region", "aria-labelledby": captionId },
    table
  );
}

function renderTimelineChart(container, readout, statements, activeScorers, smoothing) {
  container.replaceChildren();
  const W = 940;
  const H = 376;
  const M = { top: 34, right: 24, bottom: 38, left: 48 };
  const plotW = W - M.left - M.right;
  const plotH = H - M.top - M.bottom;

  const times = statements.map((s) => dateToMs(s.date));
  const minT = times[0];
  const maxT = times[times.length - 1];
  const xScale = (t) => M.left + ((t - minT) / (maxT - minT)) * plotW;
  const yScale = (v) => M.top + ((1 - v) / 2) * plotH;

  const svg = svgEl("svg", {
    class: "chart-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    tabindex: "0",
    "aria-label":
      "FOMC statement stance timeline from 1999 to 2026. Use left and right arrow keys to step through meetings.",
  });

  // Regime bands (labels sit above plot area so they never collide with lines or HAWKISH label)
  for (const reg of REGIMES) {
    const x1 = Math.max(M.left, xScale(dateToMs(reg.start)));
    const x2 = Math.min(M.left + plotW, xScale(dateToMs(reg.end)));
    if (x2 <= x1) continue;
    svg.append(
      svgEl("rect", {
        x: x1,
        y: M.top,
        width: x2 - x1,
        height: plotH,
        fill: "var(--recess)",
        opacity: "0.75",
      }),
      svgEl("text", {
        x: (x1 + x2) / 2,
        y: M.top - 10,
        "text-anchor": "middle",
        fill: "var(--muted)",
        "font-family": "var(--font-mono)",
        "font-size": "10",
        text: reg.label,
      })
    );
  }

  for (const tick of [-1, -0.5, 0, 0.5, 1]) {
    const y = yScale(tick);
    svg.append(
      svgEl("line", {
        x1: M.left,
        x2: M.left + plotW,
        y1: y,
        y2: y,
        stroke: tick === 0 ? "var(--rule-strong)" : "var(--rule)",
        "stroke-width": tick === 0 ? "1.2" : "1",
        "stroke-dasharray": tick === 0 ? "none" : "2,3",
      }),
      svgEl("text", {
        x: M.left - 8,
        y: y + 4,
        "text-anchor": "end",
        fill: "var(--muted)",
        "font-family": "var(--font-mono)",
        "font-size": "10.5",
        text: tick > 0 ? `+${tick.toFixed(1)}` : tick.toFixed(1),
      })
    );
  }

  svg.append(
    svgEl("text", {
      x: M.left + 6,
      y: M.top + 14,
      fill: "var(--hawk)",
      "font-family": "var(--font-mono)",
      "font-size": "10",
      "font-weight": "600",
      text: "HAWKISH (+1)",
    }),
    svgEl("text", {
      x: M.left + 6,
      y: M.top + plotH - 6,
      fill: "var(--dove)",
      "font-family": "var(--font-mono)",
      "font-size": "10",
      "font-weight": "600",
      text: "DOVISH (-1)",
    })
  );

  for (let yr = 2000; yr <= 2026; yr += 2) {
    const x = xScale(dateToMs(`${yr}-01-01`));
    if (x < M.left || x > M.left + plotW) continue;
    svg.append(
      svgEl("line", {
        x1: x,
        x2: x,
        y1: M.top + plotH,
        y2: M.top + plotH + 5,
        stroke: "var(--rule-strong)",
      }),
      svgEl("text", {
        x,
        y: M.top + plotH + 20,
        "text-anchor": "middle",
        fill: "var(--muted)",
        "font-family": "var(--font-mono)",
        "font-size": "10.5",
        text: String(yr),
      })
    );
  }

  // Compute plotted series once so the hover/focus marker sits directly on the visible line.
  const plottedByKey = new Map();
  for (const sc of SCORERS) {
    if (!activeScorers.has(sc.key)) continue;
    const vals =
      smoothing > 1
        ? rollingAverage(statements, sc.key, smoothing)
        : statements.map((s) => s.scores[sc.key] ?? null);
    plottedByKey.set(sc.key, vals);
    let d = "";
    vals.forEach((v, i) => {
      if (v === null) return;
      const cmd = d === "" ? "M" : "L";
      d += `${cmd}${xScale(times[i]).toFixed(1)},${yScale(v).toFixed(1)} `;
    });
    svg.append(
      svgEl("path", {
        d: d.trim(),
        fill: "none",
        stroke: sc.color,
        "stroke-width": sc.width,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
      })
    );
  }

  const primaryKey = activeScorers.has("llm") ? "llm" : [...activeScorers][0] || "llm";
  const primaryScorer = SCORERS.find((s) => s.key === primaryKey) || SCORERS[0];

  const guide = svgEl("line", {
    x1: -10,
    x2: -10,
    y1: M.top,
    y2: M.top + plotH,
    stroke: "var(--ink)",
    "stroke-width": "1",
    "stroke-dasharray": "3,3",
    visibility: "hidden",
  });
  const marker = svgEl("circle", {
    cx: -10,
    cy: -10,
    r: "4.5",
    fill: primaryScorer.color,
    stroke: "var(--surface)",
    "stroke-width": "1.5",
    visibility: "hidden",
  });
  svg.append(guide, marker);

  function showStatement(idx) {
    const s = statements[idx];
    const x = xScale(times[idx]);
    const plottedVals = plottedByKey.get(primaryKey);
    const plottedY = plottedVals ? plottedVals[idx] : s.scores[primaryKey] ?? 0;

    guide.setAttribute("x1", x);
    guide.setAttribute("x2", x);
    guide.setAttribute("visibility", "visible");
    marker.setAttribute("cx", x);
    marker.setAttribute("cy", yScale(plottedY ?? 0));
    marker.setAttribute("visibility", "visible");

    const smoothBit =
      smoothing > 1 ? [` · ${smoothing}-mtg avg `, el("strong", { text: fmtSigned(plottedY, 2) })] : [];

    readout.replaceChildren(
      el("span", {}, [
        el("strong", { text: fmtDate(s.date) }),
        " · This meeting: AI ",
        el("strong", { text: fmtSigned(s.scores.llm, 2) }),
        ` (${fmtSigned(s.diffs.llm, 2)}) · Classifier `,
        el("strong", { text: fmtSigned(s.scores.encoder, 2) }),
        ...smoothBit,
        " · 2Y yield ",
        el("strong", { text: fmtSigned(s.yield_change_2y_bps, 1, " bps") }),
      ]),
      el("a", {
        href: `redline.html?doc=${encodeURIComponent(s.doc_id)}`,
        class: "run-badge",
        text: "See wording changes →",
      })
    );
  }

  const hit = svgEl("rect", {
    x: M.left,
    y: M.top,
    width: plotW,
    height: plotH,
    fill: "transparent",
    cursor: "crosshair",
  });

  function nearestIndex(clientX) {
    const rect = svg.getBoundingClientRect();
    const svgX = ((clientX - rect.left) / rect.width) * W;
    const t = minT + ((svgX - M.left) / plotW) * (maxT - minT);
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < times.length; i++) {
      const dist = Math.abs(times[i] - t);
      if (dist < bestDist) {
        bestDist = dist;
        best = i;
      }
    }
    return best;
  }

  let selectedIdx = statements.length - 1;
  hit.addEventListener("pointermove", (ev) => {
    if (ev.pointerType === "touch") return;
    selectedIdx = nearestIndex(ev.clientX);
    showStatement(selectedIdx);
  });
  // Clicking or tapping selects the meeting in the readout instead of navigating away,
  // so touch users can inspect any point and follow the explicit redline link when ready.
  hit.addEventListener("pointerdown", (ev) => {
    selectedIdx = nearestIndex(ev.clientX);
    showStatement(selectedIdx);
  });
  svg.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowLeft" && selectedIdx > 0) {
      ev.preventDefault();
      selectedIdx -= 1;
      showStatement(selectedIdx);
    } else if (ev.key === "ArrowRight" && selectedIdx < statements.length - 1) {
      ev.preventDefault();
      selectedIdx += 1;
      showStatement(selectedIdx);
    } else if (ev.key === "Home") {
      ev.preventDefault();
      selectedIdx = 0;
      showStatement(selectedIdx);
    } else if (ev.key === "End") {
      ev.preventDefault();
      selectedIdx = statements.length - 1;
      showStatement(selectedIdx);
    }
  });

  svg.append(hit);
  container.append(svg);
  showStatement(selectedIdx);
}

function renderTopicChart(container, topics) {
  container.replaceChildren();
  const W = 760;
  const rowH = 38;
  const M = { top: 20, right: 135, bottom: 26, left: 165 };
  const H = M.top + M.bottom + topics.length * rowH;
  const plotW = W - M.left - M.right;
  const xScale = (v) => M.left + ((v + 0.65) / 1.3) * plotW;
  const zeroX = xScale(0);

  const svg = svgEl("svg", {
    class: "chart-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": "Average language-model stance by policy topic",
  });

  for (const tick of [-0.5, -0.25, 0, 0.25, 0.5]) {
    const x = xScale(tick);
    svg.append(
      svgEl("line", {
        x1: x,
        x2: x,
        y1: M.top,
        y2: H - M.bottom,
        stroke: tick === 0 ? "var(--rule-strong)" : "var(--rule)",
        "stroke-dasharray": tick === 0 ? "none" : "2,3",
      }),
      svgEl("text", {
        x,
        y: H - 6,
        "text-anchor": "middle",
        fill: "var(--muted)",
        "font-family": "var(--font-mono)",
        "font-size": "10.5",
        text: tick > 0 ? `+${tick.toFixed(2)}` : tick.toFixed(2),
      })
    );
  }

  topics.forEach((t, i) => {
    const y = M.top + i * rowH + 8;
    const barH = 20;
    const xVal = xScale(t.mean_stance);
    const barX = Math.min(zeroX, xVal);
    const barW = Math.max(2, Math.abs(xVal - zeroX));
    const fill =
      t.mean_stance > 0.02
        ? "var(--hawk)"
        : t.mean_stance < -0.02
          ? "var(--dove)"
          : "var(--neutral)";
    const labelSuffix =
      t.n_unique !== undefined
        ? `${fmtSigned(t.mean_stance, 2)} (n=${t.n_sentences}, ${t.n_unique} uniq)`
        : `${fmtSigned(t.mean_stance, 2)} (n=${t.n_sentences})`;

    svg.append(
      svgEl("text", {
        x: M.left - 10,
        y: y + 14,
        "text-anchor": "end",
        fill: "var(--ink)",
        "font-size": "12.5",
        text: TOPIC_LABELS[t.topic] || t.topic,
      }),
      svgEl("rect", {
        x: barX,
        y,
        width: barW,
        height: barH,
        fill,
        rx: "1",
      }),
      svgEl("text", {
        x: t.mean_stance >= 0 ? xVal + 8 : xVal - 8,
        y: y + 14,
        "text-anchor": t.mean_stance >= 0 ? "start" : "end",
        fill: "var(--muted)",
        "font-family": "var(--font-mono)",
        "font-size": "10.5",
        text: labelSuffix,
      })
    );
  });

  container.append(svg);
}

async function init() {
  const [manifest, timeline, evidence] = await Promise.all([
    loadJson("data/manifest.json"),
    loadJson("data/timeline.json"),
    loadJson("data/evidence.json"),
  ]);

  // Populate homepage headline stats dynamically from exported JSON (zero hardcoded numbers).
  document.getElementById("stat-count").textContent = String(manifest.statement_count);
  document.getElementById("stat-span").textContent =
    `${manifest.first_date.slice(0, 4)}–${manifest.last_date.slice(0, 4)} · ` +
    `${(manifest.total_sentences || 0).toLocaleString()} sentences (${(manifest.unique_sentences || 0).toLocaleString()} unique)`;

  const testScorers = evidence.test_eval.metrics.scorers;
  const encF1 = testScorers.encoder.macro_f1;
  const llmF1 = testScorers.llm.macro_f1;
  document.getElementById("stat-f1").textContent = `${encF1.toFixed(2)} / ${llmF1.toFixed(2)}`;
  document.getElementById("stat-f1-note").textContent =
    `Classifier (${encF1.toFixed(3)}) vs. local AI (${llmF1.toFixed(3)}) across ${evidence.test_eval.metrics.n_year_clusters} unseen years`;

  const llmDgs2 = evidence.event_study.metrics.results.llm.DGS2.primary;
  const excludesZero = llmDgs2.ci_low_bps > 0 || llmDgs2.ci_high_bps < 0;
  document.getElementById("stat-yield").textContent = excludesZero ? "Signal found" : "None found";
  document.getElementById("stat-yield-note").textContent =
    `${fmtSigned(llmDgs2.beta_bps, 1, " bps")} per full tone shift ` +
    `(95% range ${fmtSigned(llmDgs2.ci_low_bps, 1)} to ${fmtSigned(llmDgs2.ci_high_bps, 1)}, p = ${llmDgs2.perm_p_value.toFixed(2)})`;

  if (evidence.leakage) {
    const lk = evidence.leakage.metrics;
    const nPost = lk.pre_post_cutoff.event_study.post_cutoff.llm.DGS2.n;
    const nMask = lk.masking_ablation.n_sampled;
    const nProbe = lk.memorisation_probe.groups.post_cutoff_statements.n;
    document.getElementById("stat-leak").textContent = "No sign found";
    document.getElementById("stat-leak-note").textContent =
      `Small-sample checks (n = ${nPost} / ${nMask} / ${nProbe}); cannot rule out exposure`;
  }

  const timelineMeta = document.getElementById("timeline-meta");
  timelineMeta.replaceChildren(
    el("span", { text: `${timeline.statements.length} statements` }),
    runBadge(timeline.run_ids.llm, "AI run"),
    runBadge(timeline.run_ids.baselines, "Baselines")
  );

  const topicMeta = document.getElementById("topic-meta");
  const totalSents = timeline.topic_summary.reduce((a, b) => a + b.n_sentences, 0);
  const uniqSents = timeline.unique_sentences || manifest.unique_sentences;
  topicMeta.replaceChildren(
    el("span", {
      text: `${totalSents.toLocaleString()} sentences (${uniqSents ? uniqSents.toLocaleString() : "?"} unique)`,
    }),
    runBadge(timeline.run_ids.llm, "Run")
  );

  const activeScorers = new Set(["llm", "encoder", "finbert"]);
  let smoothing = 4;

  const chartEl = document.getElementById("timeline-chart");
  const readoutEl = document.getElementById("timeline-readout");
  const scorerBar = document.getElementById("scorer-toggles");
  const smoothBar = document.getElementById("smooth-toggles");

  function redraw() {
    renderTimelineChart(chartEl, readoutEl, timeline.statements, activeScorers, smoothing);
  }

  for (const sc of SCORERS) {
    const btn = el(
      "button",
      {
        type: "button",
        class: "chip",
        "aria-pressed": String(activeScorers.has(sc.key)),
        onClick: () => {
          if (activeScorers.has(sc.key) && activeScorers.size > 1) {
            activeScorers.delete(sc.key);
          } else {
            activeScorers.add(sc.key);
          }
          btn.setAttribute("aria-pressed", String(activeScorers.has(sc.key)));
          redraw();
        },
      },
      [el("span", { class: "swatch", style: `background:${sc.color}` }), sc.label]
    );
    scorerBar.append(btn);
  }

  for (const opt of [
    { label: "4-meeting avg", val: 4 },
    { label: "Per meeting", val: 1 },
  ]) {
    const btn = el("button", {
      type: "button",
      class: "chip",
      "aria-pressed": String(smoothing === opt.val),
      text: opt.label,
      onClick: () => {
        smoothing = opt.val;
        for (const child of smoothBar.children) {
          child.setAttribute("aria-pressed", String(child === btn));
        }
        redraw();
      },
    });
    smoothBar.append(btn);
  }

  redraw();
  renderTopicChart(document.getElementById("topic-chart"), timeline.topic_summary);

  // Screen-reader and keyboard accessible tables below both charts.
  document.getElementById("timeline-table").replaceChildren(
    buildTable(
      "annual-table-caption",
      "Annual average FOMC statement tone by model (1999–2026)",
      [
        { label: "Year" },
        { label: "Meetings", num: true },
        { label: "Language model", num: true },
        { label: "Classifier", num: true },
        { label: "Word list", num: true },
        { label: "FinBERT", num: true },
      ],
      timeline.annual.map((a) => [
        String(a.year),
        String(a.n),
        fmtSigned(a.scores.llm, 2),
        fmtSigned(a.scores.encoder, 2),
        fmtSigned(a.scores.hand_list_v1, 2),
        fmtSigned(a.scores.finbert, 2),
      ])
    )
  );

  document.getElementById("topic-table").replaceChildren(
    buildTable(
      "topic-table-caption",
      "Language-model average stance by policy topic (all sentences vs. unique texts)",
      [
        { label: "Topic" },
        { label: "All sentences", num: true },
        { label: "Unique texts", num: true },
        { label: "Mean (all)", num: true },
        { label: "Mean (unique)", num: true },
      ],
      timeline.topic_summary.map((t) => [
        TOPIC_LABELS[t.topic] || t.topic,
        String(t.n_sentences),
        t.n_unique !== undefined ? String(t.n_unique) : "—",
        fmtSigned(t.mean_stance, 2),
        t.mean_stance_unique !== undefined ? fmtSigned(t.mean_stance_unique, 2) : "—",
      ])
    )
  );
}

init().catch((err) => {
  document.getElementById("timeline-chart").textContent = `Could not load timeline data: ${err.message}`;
});
