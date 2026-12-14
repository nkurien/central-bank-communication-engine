import { bootstrapChrome, el, loadJson } from "./common.js";

bootstrapChrome();

const ROLE_LABELS = {
  dev_eval: "Prompt development (dev split)",
  dev_calibration: "DEV calibration check (ECE & reliability bins)",
  test_eval: "Held-out accuracy test (7 unseen years)",
  baseline_statement_scores: "Statement scoring (4 baseline models)",
  llm_statement_scores: "Statement scoring (local Qwen3)",
  event_study: "Treasury yield event study (5 models)",
  leakage_tests: "Memorisation and cutoff checks",
};

async function init() {
  const manifest = await loadJson("data/manifest.json");
  const targetRun = decodeURIComponent(window.location.hash.replace(/^#/, ""));

  const table = el("table", { class: "data-table" });
  const headers = [
    { label: "Run ID" },
    { label: "Stage" },
    { label: "Git SHA" },
    { label: "Config hash" },
    { label: "Recorded (UTC)" },
  ];

  table.append(
    el("caption", {
      id: "run-ledger-caption",
      text: `Recorded runs backing every chart on this site (exported ${manifest.generated_at.slice(0, 10)})`,
    }),
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        headers.map((h) => el("th", { scope: "col", text: h.label }))
      )
    ),
    el(
      "tbody",
      {},
      manifest.runs.map((r) => {
        const isHit = targetRun && r.run_id === targetRun;
        return el("tr", { id: r.run_id, class: isHit ? "is-highlighted" : "" }, [
          el("th", { scope: "row", class: "mono", text: r.run_id }),
          el("td", { "data-label": "Stage", text: ROLE_LABELS[r.role] || r.role }),
          el("td", { "data-label": "Git SHA", class: "mono", text: r.git_sha.slice(0, 10) }),
          el("td", {
            "data-label": "Config hash",
            class: "mono",
            text: r.config_hash.slice(0, 14),
          }),
          el("td", {
            "data-label": "Recorded (UTC)",
            class: "mono",
            text: r.started_at.slice(0, 19).replace("T", " "),
          }),
        ]);
      })
    )
  );

  const wrapper = el(
    "div",
    {
      class: "table-wrapper",
      tabindex: "0",
      role: "region",
      "aria-labelledby": "run-ledger-caption",
    },
    table
  );
  document.getElementById("run-ledger").replaceChildren(wrapper);

  if (targetRun) {
    document.getElementById(targetRun)?.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

init().catch((err) => {
  document.getElementById("run-ledger").textContent = `Could not load run ledger: ${err.message}`;
});
