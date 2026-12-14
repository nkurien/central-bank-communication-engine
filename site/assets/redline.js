import { bootstrapChrome, el, fmtDate, fmtSigned, loadJson, runBadge } from "./common.js";

bootstrapChrome();

const KIND_LABELS = {
  added: "Added",
  removed: "Removed",
  modified: "Edited",
  unchanged: "Unchanged",
};

const TOPIC_LABELS = {
  inflation: "Inflation",
  labour: "Jobs",
  forward_guidance: "Rate guidance",
  growth: "Growth",
  balance_sheet: "Balance sheet",
  financial_stability: "Financial stability",
  other: "Procedural",
};

const ICONIC_DATES = [
  { label: "Latest", date: null },
  { label: "2024 rate cut", date: "2024-09-18" },
  { label: "2022 first hike", date: "2022-03-16" },
  { label: "2020 COVID cut", date: "2020-03-15" },
  { label: "2008 zero rates", date: "2008-12-16" },
];

function pillForStance(stance, prefix = "") {
  if (!stance) return null;
  return el("span", {
    class: `pill pill-${stance}`,
    text: prefix ? `${prefix}: ${stance}` : stance,
  });
}

function renderSentenceCard(item) {
  const meta = el("div", { class: "sentence-meta" }, [
    el("span", { class: "pill", text: KIND_LABELS[item.kind] || item.kind }),
  ]);

  if (item.llm) {
    meta.append(
      pillForStance(item.llm.stance),
      el("span", { class: "pill", text: TOPIC_LABELS[item.llm.topic] || item.llm.topic })
    );
  } else if (item.prev_llm) {
    meta.append(
      pillForStance(item.prev_llm.stance, "Was"),
      el("span", { class: "pill", text: TOPIC_LABELS[item.prev_llm.topic] || item.prev_llm.topic })
    );
  }

  if (item.encoder_stance && (!item.llm || item.encoder_stance !== item.llm.stance)) {
    meta.append(pillForStance(item.encoder_stance, "Classifier"));
  }

  const body = el("p", { class: "sentence-body" });
  if (item.kind === "modified" && item.spans.length > 0) {
    for (const span of item.spans) {
      if (span.op === "delete") body.append(el("del", { text: span.text }));
      else if (span.op === "insert") body.append(el("ins", { text: span.text }));
      else body.append(document.createTextNode(span.text));
    }
  } else if (item.kind === "removed") {
    body.append(el("del", { text: item.prev_text || "" }));
  } else if (item.kind === "added") {
    body.append(el("ins", { text: item.curr_text || "" }));
  } else {
    body.textContent = item.curr_text || "";
  }

  const children = [meta, body];
  if (item.llm?.evidence) {
    children.push(
      el("p", { class: "evidence-quote", text: `Evidence: "${item.llm.evidence}"` })
    );
  }

  return el("article", { class: `sentence-card kind-${item.kind}` }, children);
}

async function init() {
  const data = await loadJson("data/redlines.json");
  const statements = data.statements;
  const byId = new Map(statements.map((s, i) => [s.doc_id, i]));

  const metaBar = document.getElementById("redline-meta");
  metaBar.replaceChildren(
    el("span", { text: `${statements.length} statements` }),
    runBadge(data.run_ids.llm, "AI run")
  );

  const select = document.getElementById("meeting-select");
  for (let i = statements.length - 1; i >= 0; i--) {
    const s = statements[i];
    const diffStr = fmtSigned(s.diffs.llm, 2);
    select.append(
      el("option", {
        value: String(i),
        text: `${fmtDate(s.date)}  ·  tone ${fmtSigned(s.scores.llm, 2)} (${diffStr})`,
      })
    );
  }

  const params = new URLSearchParams(window.location.search);
  const requested = params.get("doc");
  let currentIdx = requested && byId.has(requested) ? byId.get(requested) : statements.length - 1;
  let changesOnly = false;

  const prevBtn = document.getElementById("prev-btn");
  const nextBtn = document.getElementById("next-btn");
  const filterBar = document.getElementById("filter-toggles");
  const jumpsBar = document.getElementById("iconic-jumps");
  const summaryEl = document.getElementById("release-summary");
  const listEl = document.getElementById("redline-list");

  function render() {
    const s = statements[currentIdx];
    select.value = String(currentIdx);
    prevBtn.disabled = currentIdx === 0;
    nextBtn.disabled = currentIdx === statements.length - 1;

    const url = new URL(window.location.href);
    url.searchParams.set("doc", s.doc_id);
    window.history.replaceState({}, "", url);

    summaryEl.replaceChildren(
      el("div", { class: "stat-block" }, [
        el("p", { class: "stat-label", text: "Meeting date" }),
        el("p", { class: "stat-value", text: fmtDate(s.date) }),
        el("p", {
          class: "stat-note",
          text: s.prev_date ? `Compared with ${fmtDate(s.prev_date)}` : "First statement in archive",
        }),
      ]),
      el("div", { class: "stat-block" }, [
        el("p", { class: "stat-label", text: "Statement tone" }),
        el("p", { class: "stat-value", text: fmtSigned(s.scores.llm, 2) }),
        el("p", {
          class: "stat-note",
          text: `Change ${fmtSigned(s.diffs.llm, 2)} · Classifier ${fmtSigned(s.scores.encoder, 2)}`,
        }),
      ]),
      el("div", { class: "stat-block" }, [
        el("p", { class: "stat-label", text: "Same-day bond move" }),
        el("p", { class: "stat-value", text: fmtSigned(s.yield_change_2y_bps, 1, " bps") }),
        el("p", {
          class: "stat-note",
          text: `2-year Treasury · 10-year ${fmtSigned(s.yield_change_10y_bps, 1, " bps")}`,
        }),
      ]),
      el("div", { class: "stat-block" }, [
        el("p", { class: "stat-label", text: "Edits vs. prior" }),
        el("p", {
          class: "stat-value",
          text: `${s.counts.added} added · ${s.counts.modified} edited`,
        }),
        el("p", { class: "stat-note" }, [
          `${s.counts.removed} cut · ${s.counts.unchanged} kept · `,
          el("a", {
            href: s.source_url,
            target: "_blank",
            rel: "noopener noreferrer",
            text: "Original Fed release ↗",
          }),
        ]),
      ])
    );

    const visible = changesOnly ? s.items.filter((i) => i.kind !== "unchanged") : s.items;
    if (visible.length === 0) {
      listEl.replaceChildren(
        el("p", {
          class: "lead",
          text: "No sentence-level text changes from the previous statement.",
        })
      );
    } else {
      listEl.replaceChildren(...visible.map(renderSentenceCard));
    }
  }

  select.addEventListener("change", () => {
    currentIdx = Number(select.value);
    render();
  });
  prevBtn.addEventListener("click", () => {
    if (currentIdx > 0) {
      currentIdx -= 1;
      render();
    }
  });
  nextBtn.addEventListener("click", () => {
    if (currentIdx < statements.length - 1) {
      currentIdx += 1;
      render();
    }
  });

  for (const opt of [
    { label: "All sentences", val: false },
    { label: "Changes only", val: true },
  ]) {
    const btn = el("button", {
      type: "button",
      class: "chip",
      "aria-pressed": String(changesOnly === opt.val),
      text: opt.label,
      onClick: () => {
        changesOnly = opt.val;
        for (const child of filterBar.children) {
          child.setAttribute("aria-pressed", String(child === btn));
        }
        render();
      },
    });
    filterBar.append(btn);
  }

  for (const jump of ICONIC_DATES) {
    const idx =
      jump.date === null
        ? statements.length - 1
        : statements.findIndex((s) => s.date === jump.date);
    if (idx < 0) continue;
    jumpsBar.append(
      el("button", {
        type: "button",
        class: "chip",
        text: jump.label,
        onClick: () => {
          currentIdx = idx;
          render();
        },
      })
    );
  }

  render();
}

init().catch((err) => {
  document.getElementById("redline-list").textContent = `Could not load redlines: ${err.message}`;
});
