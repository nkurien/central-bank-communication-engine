try {
  var s = localStorage.getItem("color-scheme");
  if (s === "light" || s === "dark") {
    document.querySelector('meta[name="color-scheme"]').content = s;
  }
} catch (e) {}
