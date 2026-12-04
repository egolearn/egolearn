(function () {
  var header = document.querySelector(".site-header");
  var menuBtn = header.querySelector(".menu-btn");
  var nav = document.getElementById("site-nav");
  function closeMenu() {
    header.classList.remove("open");
    menuBtn.setAttribute("aria-expanded", "false");
    menuBtn.setAttribute("aria-label", "Menu");
    document.removeEventListener("click", outside);
  }
  function outside(e) { if (!nav.contains(e.target) && !menuBtn.contains(e.target)) closeMenu(); }
  menuBtn.addEventListener("click", function () {
    if (header.classList.contains("open")) { closeMenu(); return; }
    header.classList.add("open");
    menuBtn.setAttribute("aria-expanded", "true");
    menuBtn.setAttribute("aria-label", "Close menu");
    setTimeout(function () { document.addEventListener("click", outside); }, 0);
  });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape" && header.classList.contains("open")) { closeMenu(); menuBtn.focus(); } });
  nav.querySelectorAll("a").forEach(function (a) { a.addEventListener("click", closeMenu); });
  var root = document.documentElement;
  document.getElementById("theme").addEventListener("click", function () {
    var dark = root.dataset.theme ? root.dataset.theme === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
  });
})();
