/* Shared UI primitives: responsive popover navbar (with zero-dependency fallback),
   two-state theme toggle, and safe DOM/SVG helpers. */

const HAS_NATIVE_POPOVER = Object.hasOwn(HTMLElement.prototype, "popover");

const STORAGE_KEY = "color-scheme";
const darkMedia = window.matchMedia("(prefers-color-scheme: dark)");

function getMetaScheme() {
  return document.querySelector('meta[name="color-scheme"]');
}

function getStoredScheme() {
  try {
    const val = localStorage.getItem(STORAGE_KEY);
    return val === "light" || val === "dark" ? val : null;
  } catch {
    return null;
  }
}

function applyScheme(value) {
  const meta = getMetaScheme();
  if (meta) {
    meta.content = value ?? "light dark";
  }
}

export function initThemeToggle() {
  const btn = document.querySelector(".theme-toggle");
  if (!btn) return;

  btn.addEventListener("click", () => {
    const system = darkMedia.matches ? "dark" : "light";
    const rendered = getStoredScheme() ?? system;
    const target = rendered === "dark" ? "light" : "dark";
    try {
      if (target === system) {
        localStorage.removeItem(STORAGE_KEY);
        applyScheme(null);
      } else {
        localStorage.setItem(STORAGE_KEY, target);
        applyScheme(target);
      }
    } catch {
      applyScheme(target === system ? null : target);
    }
  });

  window.addEventListener("storage", (event) => {
    if (event.key === STORAGE_KEY) {
      applyScheme(getStoredScheme());
    }
  });
}

export function initNavbar() {
  const header = document.querySelector(".site-header");
  const inner = header?.querySelector(".header-inner");
  const menu = header?.querySelector(".site-menu");
  const trigger = header?.querySelector(".menu-button");
  if (!header || !inner || !menu) return;

  // Lightweight self-hosted fallback for browsers without native Popover API.
  if (!HAS_NATIVE_POPOVER && trigger) {
    trigger.setAttribute("aria-expanded", "false");
    trigger.addEventListener("click", () => {
      const open = menu.classList.toggle("is-open");
      trigger.setAttribute("aria-expanded", String(open));
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && menu.classList.contains("is-open")) {
        menu.classList.remove("is-open");
        trigger.setAttribute("aria-expanded", "false");
        trigger.focus();
      }
    });
  }

  let lastCollapsedWidth = 0;

  function updateLayout() {
    const wasWide = header.classList.contains("is-wide");
    const width = header.clientWidth;
    if (!wasWide && width <= lastCollapsedWidth) {
      return;
    }

    let wasOpen = false;
    try {
      wasOpen = HAS_NATIVE_POPOVER
        ? !wasWide && menu.matches(":popover-open")
        : !wasWide && menu.classList.contains("is-open");
    } catch {
      wasOpen = false;
    }

    header.classList.add("is-measuring", "is-wide");
    menu.removeAttribute("popover");
    menu.classList.remove("is-open");
    const fits = inner.scrollWidth <= inner.clientWidth + 1;

    if (fits) {
      lastCollapsedWidth = 0;
    } else {
      header.classList.remove("is-wide");
      if (HAS_NATIVE_POPOVER) {
        menu.setAttribute("popover", "auto");
        if (wasOpen && typeof menu.showPopover === "function") {
          try {
            menu.showPopover();
          } catch {
            // ignore if unavailable
          }
        }
      } else if (wasOpen) {
        menu.classList.add("is-open");
      }
      lastCollapsedWidth = width;
    }

    requestAnimationFrame(() => header.classList.remove("is-measuring"));
  }

  const ro = new ResizeObserver(() => updateLayout());
  ro.observe(header);
  ro.observe(menu);
  updateLayout();
}

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, val] of Object.entries(attrs)) {
    if (val === null || val === undefined || val === false) continue;
    if (key === "class") node.className = val;
    else if (key === "text") node.textContent = String(val);
    else if (key.startsWith("on") && typeof val === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), val);
    } else {
      node.setAttribute(key, String(val));
    }
  }
  const items = Array.isArray(children) ? children : [children];
  for (const child of items) {
    if (child === null || child === undefined || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

export function svgEl(tag, attrs = {}, children = []) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, val] of Object.entries(attrs)) {
    if (val === null || val === undefined) continue;
    if (key === "text") node.textContent = String(val);
    else node.setAttribute(key, String(val));
  }
  const items = Array.isArray(children) ? children : [children];
  for (const child of items) {
    if (child === null || child === undefined) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

export function runBadge(runId, label) {
  if (!runId) return null;
  const sha = runId.slice(-7);
  return el("a", {
    class: "run-badge",
    href: `method.html#${encodeURIComponent(runId)}`,
    title: `Inspect full run ${runId} in Method`,
    text: label ? `${label} (${sha})` : `Run ${sha}`,
  });
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function fmtDate(iso) {
  if (!iso || iso.length < 10) return iso || "—";
  const [y, m, d] = iso.slice(0, 10).split("-");
  const month = MONTHS[Number(m) - 1];
  return month ? `${Number(d)} ${month} ${y}` : iso;
}

export function fmtSigned(val, digits = 2, suffix = "") {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  const sign = val > 0 ? "+" : "";
  return `${sign}${Number(val).toFixed(digits)}${suffix}`;
}

export async function loadJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`Failed to load ${path}: HTTP ${res.status}`);
  return res.json();
}

export function bootstrapChrome() {
  initThemeToggle();
  initNavbar();
}
