import { bootstrapChrome, el, fmtSigned, loadJson, runBadge, svgEl } from "./common.js";

bootstrapChrome();

const SCORER_NAMES = {
  llm: "Language model (Qwen3)",
  encoder: "Fine-tuned classifier",
  hand_list_v1: "Central bank word list",
  finbert: "FinBERT",
  lm_tone: "Loughran–McDonald",
  majority: "Always neutral",
};

function renderForestPlot(container, rows, { minX, maxX, zeroLine = true, unit = "bps" }) {
  container.replaceChildren();
  const W = 780;
  const rowH = 38;
  const M = { top: 24, right: 155, bottom: 32, left: 195 };
  const H = M.top + M.bottom + rows.length * rowH;
  const plotW = W - M.left - M.right;
  const xScale = (v) => M.left + ((v - minX) / (maxX - minX)) * plotW;

  const svg = svgEl("svg", {
    class: "chart-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": "Forest plot with 95% confidence intervals",
  });

  const step = (maxX - minX) <= 1 ? 0.2 : 10;
  const firstTick = Math.ceil(minX / step) * step;
  for (let t = firstTick; t <= maxX + 1e-9; t += step) {
    const val = Math.round(t * 100) / 100;
    const x = xScale(val);
    const isZero = zeroLine && Math.abs(val) < 1e-6;
    svg.append(
      svgEl("line", {
        x1: x,
        x2: x,
        y1: M.top,
        y2: H - M.bottom,
        stroke: isZero ? "var(--rule-strong)" : "var(--rule)",
        "stroke-width": isZero ? "1.4" : "1",
        "stroke-dasharray": isZero ? "none" : "2,3",
      }),
      svgEl("text", {
        x,
        y: H - 10,
        "text-anchor": "middle",
        fill: "var(--muted)",
        "font-family": "var(--font-mono)",
        "font-size": "10.5",
        text: unit === "bps" ? (val > 0 ? `+${val}` : String(val)) : val.toFixed(1),
      })
    );
  }

  rows.forEach((r, i) => {
    const y = M.top + i * rowH + rowH / 2;
    const xLo = xScale(Math.max(minX, r.low));
    const xHi = xScale(Math.min(maxX, r.high));
    const xEst = xScale(r.estimate);
    const excludesZero = zeroLine && (r.low > 0 || r.high < 0);
    const color = r.color || (excludesZero ? "var(--hawk)" : "var(--dove)");

    svg.append(
      svgEl("text", {
        x: M.left - 12,
        y: y + 4,
        "text-anchor": "end",
        fill: "var(--ink)",
        "font-size": "12.5",
        text: r.label,
      }),
      svgEl("line", {
        x1: xLo,
        x2: xHi,
        y1: y,
        y2: y,
        stroke: color,
        "stroke-width": "2.2",
      }),
      svgEl("line", {
        x1: xLo,
        x2: xLo,
        y1: y - 5,
        y2: y + 5,
        stroke: color,
        "stroke-width": "1.6",
      }),
      svgEl("line", {
        x1: xHi,
        x2: xHi,
        y1: y - 5,
        y2: y + 5,
        stroke: color,
        "stroke-width": "1.6",
      }),
      svgEl("circle", {
        cx: xEst,
        cy: y,
        r: "4.5",
        fill: color,
      }),
      svgEl("text", {
        x: M.left + plotW + 12,
        y: y + 4,
        fill: "var(--muted)",
        "font-family": "var(--font-mono)",
        "font-size": "11",
        text: r.valueText,
      })
    );
  });

  container.append(svg);
}

function buildResponsiveTable(captionId, captionText, headers, rows) {
  const table = el("table", { class: "data-table" });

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
              : el("td", {
                  class: headers[idx].num ? "num mono" : "",
                  "data-label": headers[idx].label,
                  text: cell,
                })
          )
        )
      )
    )
  );

  return el(
    "div",
    {
      class: "table-wrapper",
      tabindex: "0",
      role: "region",
      "aria-labelledby": captionId,
    },
    table
  );
}

async function init() {
  const data = await loadJson("data/evidence.json");
  const ev = data.event_study;
  const test = data.test_eval;
  const leak = data.leakage;

  // --- 1. Event Study Forest Plot & Table ---
  const evMeta = document.getElementById("event-study-meta");
  const nEvents = ev.metrics.results.llm?.DGS2?.primary?.n ?? 227;
  evMeta.replaceChildren(
    el("span", { text: `${nEvents} meeting changes (1999–2026)` }),
    runBadge(ev.run_id)
  );

  let selectedSeries = "DGS2";
  let selectedWindow = "primary";

  const seriesToggles = document.getElementById("series-toggles");
  const windowToggles = document.getElementById("window-toggles");
  const evHeadingEl = document.getElementById("event-heading");
  const evChartEl = document.getElementById("event-study-chart");
  const evTableEl = document.getElementById("event-study-table");
  const calloutEl = document.getElementById("null-callout");

  const SERIES_NAMES = { DGS2: "2-year yields", DGS10: "10-year yields" };
  const WINDOW_NAMES = {
    primary: "all years (1999–2026)",
    minute: "2016–2026 (minute timestamps, post hoc)",
    day: "1999–2015 (date-only releases)",
  };

  // Compute callout & nominal p < 0.05 list dynamically from evidence.json so nothing can go stale.
  function renderCallout() {
    const results = ev.metrics.results;
    const order = ["llm", "encoder", "hand_list_v1", "finbert", "lm_tone"];
    const presentDgs2 = order.filter((sc) => results[sc]?.DGS2?.primary);
    const llmFull = results.llm?.DGS2?.primary;
    const allCross2y =
      presentDgs2.length > 0 &&
      presentDgs2.every((sc) => {
        const p = results[sc].DGS2.primary;
        return p.ci_low_bps <= 0 && p.ci_high_bps >= 0;
      });

    let totalTests = 0;
    const nominalHits = [];
    for (const sKey of ["DGS2", "DGS10"]) {
      for (const wKey of ["primary", "minute", "day"]) {
        for (const sc of order) {
          const blk = results[sc]?.[sKey];
          const st = wKey === "primary" ? blk?.primary : blk?.by_precision?.[wKey];
          if (!st) continue;
          totalTests += 1;
          if (st.perm_p_value < 0.05) {
            nominalHits.push({
              series: SERIES_NAMES[sKey],
              window: wKey === "primary" ? "all years" : wKey === "minute" ? "2016–2026" : "1999–2015",
              scorer: SCORER_NAMES[sc] || sc,
              beta: st.beta_bps,
              p: st.perm_p_value,
            });
          }
        }
      }
    }
    nominalHits.sort((a, b) => a.p - b.p);
    const minP = nominalHits.length > 0 ? nominalHits[0].p : null;
    const bonf = minP !== null ? Math.min(1, minP * totalTests) : null;
    const expectedChance = (totalTests * 0.05).toFixed(1);

    const leadText = llmFull
      ? `Across ${llmFull.n} meeting-to-meeting changes, ${
          allCross2y
            ? `all ${presentDgs2.length} 95% intervals on 2-year yields cross zero`
            : "results vary across models"
        } (language model: ${fmtSigned(llmFull.beta_bps, 1, " bps")}, 95% range ${fmtSigned(llmFull.ci_low_bps, 1)} to ${fmtSigned(llmFull.ci_high_bps, 1)}, p = ${llmFull.perm_p_value.toFixed(2)}).`
      : "No full-sample event study rows available.";

    const children = [
      el("h2", {
        class: "null-callout-title",
        text: allCross2y
          ? "Short answer: no reliable link across the full 1999–2026 record."
          : "Primary 2-year Treasury yield event study summary.",
      }),
      el("p", { text: leadText }),
    ];

    if (nominalHits.length > 0) {
      children.push(
        el("p", {
          class: "callout-sub",
          text: `Across ${totalTests} exploratory comparisons (2 maturities × 3 windows × ${presentDgs2.length} models, split post hoc at 2016 where exact release timestamps begin), ${nominalHits.length} cells have nominal permutation p < 0.05:`,
        }),
        el(
          "ul",
          {},
          nominalHits.map((h) =>
            el("li", {
              text: `${h.scorer} on ${h.series}, ${h.window}: ${fmtSigned(h.beta, 1, " bps")} (p = ${h.p.toFixed(3)})`,
            })
          )
        ),
        el("p", {
          text: `With ${totalTests} tests, about ${expectedChance} false positives are expected by chance at p < 0.05, and even p = ${minP.toFixed(3)} does not survive multiple-testing correction (~${bonf.toFixed(2)} Bonferroni-adjusted).`,
        })
      );
    }
    calloutEl.replaceChildren(...children);
  }

  function buildEventTitle(sKey, wKey, rows) {
    const sLabel = SERIES_NAMES[sKey] || sKey;
    const wLabel = WINDOW_NAMES[wKey] || wKey;
    const clearCi = rows.filter((r) => r.low > 0 || r.high < 0);
    const nomP = rows.filter((r) => r.p < 0.05);

    if (clearCi.length === 0 && nomP.length === 0) {
      const allPos = rows.every((r) => r.estimate > 0);
      return allPos
        ? `On ${sLabel} (${wLabel}), every model leans positive, but all ${rows.length} intervals cross zero.`
        : `On ${sLabel} (${wLabel}), all ${rows.length} 95% confidence intervals cross zero.`;
    }
    if (clearCi.length > 0) {
      const desc = clearCi
        .map((r) => `${r.label} (${fmtSigned(r.estimate, 1, " bps")}, p = ${r.p.toFixed(3)})`)
        .join(" and ");
      const rest = rows.length - clearCi.length;
      return `On ${sLabel} (${wLabel}), ${desc} ${clearCi.length === 1 ? "excludes" : "exclude"} zero; the other ${rest} cross zero.`;
    }
    const desc = nomP
      .map((r) => `${r.label} (${fmtSigned(r.estimate, 1, " bps")}, p = ${r.p.toFixed(3)})`)
      .join(" and ");
    return `On ${sLabel} (${wLabel}), all ${rows.length} 95% intervals cross zero; nominal permutation p < 0.05 for ${desc}.`;
  }

  function renderEventStudy() {
    const order = ["llm", "encoder", "hand_list_v1", "finbert", "lm_tone"];
    const plotRows = [];
    const tableRows = [];

    for (const sc of order) {
      const block = ev.metrics.results[sc]?.[selectedSeries];
      if (!block) continue;
      const stats =
        selectedWindow === "primary"
          ? block.primary
          : block.by_precision?.[selectedWindow];
      if (!stats) continue;

      plotRows.push({
        label: SCORER_NAMES[sc] || sc,
        estimate: stats.beta_bps,
        low: stats.ci_low_bps,
        high: stats.ci_high_bps,
        p: stats.perm_p_value,
        valueText: `${fmtSigned(stats.beta_bps, 2)} bps (p=${stats.perm_p_value.toFixed(3)})`,
      });

      const pre = block.pre_release_placebo;
      const ne = block.non_event_placebo;
      tableRows.push([
        SCORER_NAMES[sc] || sc,
        String(stats.n),
        fmtSigned(stats.beta_bps, 2),
        `[${fmtSigned(stats.ci_low_bps, 2)}, ${fmtSigned(stats.ci_high_bps, 2)}]`,
        stats.perm_p_value.toFixed(3),
        stats.r_squared.toFixed(3),
        selectedWindow === "primary" && pre
          ? `${fmtSigned(pre.beta_bps, 2)} (p=${pre.perm_p_value.toFixed(2)})`
          : "—",
        selectedWindow === "primary" && ne ? ne.p_value.toFixed(3) : "—",
      ]);
    }

    evHeadingEl.textContent = buildEventTitle(selectedSeries, selectedWindow, plotRows);
    const bound = selectedWindow === "primary" ? 15 : 30;
    renderForestPlot(evChartEl, plotRows, { minX: -bound, maxX: bound, zeroLine: true, unit: "bps" });

    const seriesLabel = selectedSeries === "DGS2" ? "2-year Treasury yield" : "10-year Treasury yield";
    evTableEl.replaceChildren(
      buildResponsiveTable(
        "event-study-caption",
        `${seriesLabel}: daily move in basis points per +1.0 tone shift`,
        [
          { label: "Model" },
          { label: "Meetings", num: true },
          { label: "Move (bps)", num: true },
          { label: "95% range", num: true },
          { label: "p-value", num: true },
          { label: "R²", num: true },
          { label: "Day before", num: true },
          { label: "Random day p", num: true },
        ],
        tableRows
      )
    );
  }

  for (const s of [
    { key: "DGS2", label: "2-year Treasury" },
    { key: "DGS10", label: "10-year Treasury" },
  ]) {
    const btn = el("button", {
      type: "button",
      class: "chip",
      "aria-pressed": String(selectedSeries === s.key),
      text: s.label,
      onClick: () => {
        selectedSeries = s.key;
        for (const c of seriesToggles.children) c.setAttribute("aria-pressed", String(c === btn));
        renderEventStudy();
      },
    });
    seriesToggles.append(btn);
  }

  for (const w of [
    { key: "primary", label: "All years (1999–2026)" },
    { key: "minute", label: "2016–2026 only (89 meetings)" },
    { key: "day", label: "1999–2015 only (138 meetings)" },
  ]) {
    const btn = el("button", {
      type: "button",
      class: "chip",
      "aria-pressed": String(selectedWindow === w.key),
      text: w.label,
      onClick: () => {
        selectedWindow = w.key;
        for (const c of windowToggles.children) c.setAttribute("aria-pressed", String(c === btn));
        renderEventStudy();
      },
    });
    windowToggles.append(btn);
  }

  renderCallout();
  renderEventStudy();

  // --- 2. Held-out Test Benchmark ---
  const benchMeta = document.getElementById("benchmark-meta");
  benchMeta.replaceChildren(
    el("span", {
      text: `${test.metrics.n_sentences} unseen sentences across ${test.metrics.n_year_clusters} held-out years`,
    }),
    runBadge(test.run_id)
  );

  const ranked = Object.entries(test.metrics.scorers).sort((a, b) => b[1].macro_f1 - a[1].macro_f1);
  renderForestPlot(
    document.getElementById("benchmark-chart"),
    ranked.map(([k, v]) => ({
      label: SCORER_NAMES[k] || k,
      estimate: v.macro_f1,
      low: v.ci_low,
      high: v.ci_high,
      color: k === "llm" ? "var(--hawk)" : k === "encoder" ? "var(--dove)" : "var(--neutral)",
      valueText: `${v.macro_f1.toFixed(3)} [${v.ci_low.toFixed(3)}, ${v.ci_high.toFixed(3)}]`,
    })),
    { minX: 0.15, maxX: 0.75, zeroLine: false, unit: "f1" }
  );

  document.getElementById("benchmark-table").replaceChildren(
    buildResponsiveTable(
      "benchmark-caption",
      "Held-out sentence accuracy (unseen years: 1998, 2002, 2006, 2010, 2014, 2018, 2022)",
      [
        { label: "Model" },
        { label: "Macro-F1", num: true },
        { label: "95% range", num: true },
        { label: "Hawkish F1", num: true },
        { label: "Neutral F1", num: true },
        { label: "Dovish F1", num: true },
      ],
      ranked.map(([k, v]) => [
        SCORER_NAMES[k] || k,
        v.macro_f1.toFixed(3),
        `[${v.ci_low.toFixed(3)}, ${v.ci_high.toFixed(3)}]`,
        v.per_class.hawkish.f1.toFixed(3),
        v.per_class.neutral.f1.toFixed(3),
        v.per_class.dovish.f1.toFixed(3),
      ])
    )
  );

  // --- 3. Leakage Diagnostics ---
  if (leak) {
    const lkMeta = document.getElementById("leakage-meta");
    lkMeta.replaceChildren(
      el("span", { text: `Cutoff ${leak.metrics.pre_post_cutoff.cutoff}` }),
      runBadge(leak.run_id)
    );

    const cp = leak.metrics.pre_post_cutoff;
    const ma = leak.metrics.masking_ablation;
    const mp = leak.metrics.memorisation_probe;

    document.getElementById("leakage-grid").replaceChildren(
      el("div", { class: "info-card" }, [
        el("h3", { text: "1. Before vs. after the training cutoff" }),
        el("p", {
          class: "figure-subtitle",
          text: "Qwen3 was released in April 2025, so statements from May 2025 onward could not be in its training data.",
        }),
        el("ul", {}, [
          el("li", {
            text: `Before May 2025 (${cp.llm_vs_encoder_agreement.pre_cutoff.n.toLocaleString()} sentences): agrees with the 2019 classifier ${(cp.llm_vs_encoder_agreement.pre_cutoff.agreement * 100).toFixed(1)}% of the time.`,
          }),
          el("li", {
            text: `After May 2025 (${cp.llm_vs_encoder_agreement.post_cutoff.n} unseen sentences): agrees ${(cp.llm_vs_encoder_agreement.post_cutoff.agreement * 100).toFixed(1)}% of the time, with no drop after the cutoff.`,
          }),
          el("li", {
            text: `Yield slope after May 2025 (${cp.event_study.post_cutoff.llm.DGS2.n} meetings): ${fmtSigned(cp.event_study.post_cutoff.llm.DGS2.beta_bps, 1, " bps")} (too few meetings for a tight interval, but same direction).`,
          }),
        ]),
      ]),
      el("div", { class: "info-card" }, [
        el("h3", { text: "2. Hiding dates, crises, and rate figures" }),
        el("p", {
          class: "figure-subtitle",
          text: `We blanked out years, event names like COVID-19, and exact interest-rate numbers in ${ma.n_sampled} sentences.`,
        }),
        el("ul", {}, [
          el("li", {
            text: `Language model kept the exact same label ${(ma.llm.agreement * 100).toFixed(1)}% of the time (only ${(ma.llm.flip_rate * 100).toFixed(1)}% flipped).`,
          }),
          el("li", {
            text: `The 2019 classifier kept the same label ${(ma.encoder_control.agreement * 100).toFixed(1)}% of the time, making the language model less sensitive to dates and numbers.`,
          }),
        ]),
      ]),
      el("div", { class: "info-card" }, [
        el("h3", { text: "3. Asking it to finish sentences from memory" }),
        el("p", {
          class: "figure-subtitle",
          text: "Given the first half of a sentence and asked for the next eight words (25 sentences per group).",
        }),
        el("ul", {}, [
          el("li", {
            text: `Exact first-4-word match rate: 0% across all three groups (older statements, 2023 labelled data, and unseen 2025–2026 statements).`,
          }),
          el("li", {
            text: `Any-position 4-gram match rate: ${(mp.groups.pre_cutoff_statements.exact_4gram_rate * 100).toFixed(0)}% on older statements, ${(mp.groups.tdw_dev.exact_4gram_rate * 100).toFixed(0)}% on labelled data, and ${(mp.groups.post_cutoff_statements.exact_4gram_rate * 100).toFixed(0)}% on unseen 2025–2026 statements.`,
          }),
          el("li", {
            text: `Token overlap on older statements (${(mp.groups.pre_cutoff_statements.mean_token_f1 * 100).toFixed(0)}%) was lower than on unseen 2025–2026 statements (${(mp.groups.post_cutoff_statements.mean_token_f1 * 100).toFixed(0)}%), consistent with formulaic Fed phrasing rather than excess recall.`,
          }),
        ]),
      ])
    );
  }
}

init().catch((err) => {
  document.getElementById("event-study-chart").textContent = `Could not load evidence: ${err.message}`;
});
