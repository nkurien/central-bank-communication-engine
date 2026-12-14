import { bootstrapChrome, el, fmtDate, fmtSigned, loadJson, runBadge, svgEl } from "./common.js";

bootstrapChrome();

const SCORERS = [
  { key: "llm", label: "Language model (Qwen3)", color: "var(--hawk)", width: 2.3 },
  { key: "encoder", label: "Fine-tuned classifier", color: "var(--dove)", width: 2.0 },
  { key: "hand_list_v1", label: "Central bank word list", color: "var(--amber)", width: 1.5 },
  { key: "finbert", label: "FinBERT", color: "var(--plum)", width: 1.5 },
];

const REGIMES = [
  { label: "2001 Cuts", start: "2001-01-01", end: "2001-12-31" },
  { label: "GFC & ZLB", start: "2008-01-01", end: "2010-12-31" },
  { label: "COVID", start: "2020-02-01", end: "2021-11-30" },
  { label: "525bp Hikes", start: "2022-03-01", end: "2023-08-31" },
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

function renderTimelineChart(container, readout, statements, activeScorers, smoothing) {
  container.replaceChildren();
  const W = 940;
  const H = 370;
  const M = { top: 28, right: 24, bottom: 38, left: 48 };
  const plotW = W - M.left - M.right;
  const plotH = H - M.top - M.bottom;

  const times = statements.map((s) => dateToMs(s.date));
  const minT = times[0];
  const maxT = times[times.length - 1];
  const xScale = (t) => M.left + ((t - minT) / (maxT - minT)) * plotW;
  const yScale = (v) => M.top + ((1 - v) / 2) * plotH; // [-1, +1]

  const svg = svgEl("svg", {
    class: "chart-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": "FOMC statement stance timeline from 1999 to 2026",
  });

  // Regime bands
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
        y: M.top + 14,
        "text-anchor": "middle",
        fill: "var(--muted)",
        "font-family": "var(--font-mono)",
        "font-size": "10",
        text: reg.label,
      })
    );
  }

  // Horizontal grid & Y axis ticks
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

  // Direction labels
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

  // X axis years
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

  // Series lines
  for (const sc of SCORERS) {
    if (!activeScorers.has(sc.key)) continue;
    const vals =
      smoothing > 1
        ? rollingAverage(statements, sc.key, smoothing)
        : statements.map((s) => s.scores[sc.key] ?? null);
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

  // Interactive hover crosshair & clickable meeting hits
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
    fill: "var(--hawk)",
    stroke: "var(--surface)",
    "stroke-width": "1.5",
    visibility: "hidden",
  });
  svg.append(guide, marker);

  function showStatement(idx) {
    const s = statements[idx];
    const x = xScale(times[idx]);
    const primaryKey = activeScorers.has("llm")
      ? "llm"
      : [...activeScorers][0] || "llm";
    const yVal = s.scores[primaryKey] ?? 0;
    guide.setAttribute("x1", x);
    guide.setAttribute("x2", x);
    guide.setAttribute("visibility", "visible");
    marker.setAttribute("cx", x);
    marker.setAttribute("cy", yScale(yVal));
    marker.setAttribute("visibility", "visible");

    readout.replaceChildren(
      el("span", {}, [
        el("strong", { text: fmtDate(s.date) }),
        ` · Language model `,
        el("strong", { text: fmtSigned(s.scores.llm, 2) }),
        ` (change ${fmtSigned(s.diffs.llm, 2)}) · Classifier `,
        el("strong", { text: fmtSigned(s.scores.encoder, 2) }),
        ` · 2-year yield `,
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
    selectedIdx = nearestIndex(ev.clientX);
    showStatement(selectedIdx);
  });
  hit.addEventListener("click", (ev) => {
    const idx = nearestIndex(ev.clientX);
    window.location.href = `redline.html?doc=${encodeURIComponent(statements[idx].doc_id)}`;
  });
  svg.append(hit);
  container.append(svg);
  showStatement(selectedIdx);
}

function renderTopicChart(container, topics) {
  container.replaceChildren();
  const W = 760;
  const rowH = 38;
  const M = { top: 20, right: 80, bottom: 26, left: 165 };
  const H = M.top + M.bottom + topics.length * rowH;
  const plotW = W - M.left - M.right;
  const xScale = (v) => M.left + ((v + 0.65) / 1.3) * plotW;
  const zeroX = xScale(0);

  const svg = svgEl("svg", {
    class: "chart-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": "Average LLM stance by policy topic",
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
        "font-size": "11",
        text: `${fmtSigned(t.mean_stance, 2)} (n=${t.n_sentences})`,
      })
    );
  });

  container.append(svg);
}

async function init() {
  const [manifest, timeline] = await Promise.all([
    loadJson("data/manifest.json"),
    loadJson("data/timeline.json"),
  ]);

  document.getElementById("stat-count").textContent = String(manifest.statement_count);
  document.getElementById("stat-span").textContent = `${manifest.first_date.slice(0, 4)}–${manifest.last_date.slice(0, 4)}`;

  const timelineMeta = document.getElementById("timeline-meta");
  timelineMeta.replaceChildren(
    el("span", { text: `${timeline.statements.length} statements` }),
    runBadge(timeline.run_ids.llm, "AI run"),
    runBadge(timeline.run_ids.baselines, "Baselines")
  );

  const topicMeta = document.getElementById("topic-meta");
  const totalSents = timeline.topic_summary.reduce((a, b) => a + b.n_sentences, 0);
  topicMeta.replaceChildren(
    el("span", { text: `${totalSents.toLocaleString()} sentences` }),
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
}

init().catch((err) => {
  document.getElementById("timeline-chart").textContent = `Could not load timeline data: ${err.message}`;
});
