(function () {
  function getCookie(name) {
    const m = document.cookie.match(new RegExp("(^| )" + name + "=([^;]+)"));
    return m ? decodeURIComponent(m[2]) : "";
  }

  window.apiFetch = async function (url, opts) {
    const options = Object.assign({ headers: {} }, opts || {});
    const method = (options.method || "GET").toUpperCase();
    if (["POST", "PUT", "PATCH", "DELETE"].includes(method)) {
      options.headers["X-CSRF-Token"] = getCookie("edgecause_csrf");
      if (!(options.body instanceof FormData) && !options.headers["Content-Type"]) {
        options.headers["Content-Type"] = "application/json";
      }
    }
    const resp = await fetch(url, options);
    const ct = resp.headers.get("content-type") || "";
    const data = ct.includes("application/json") ? await resp.json() : await resp.text();
    if (!resp.ok) {
      const msg = (data && data.detail) ? data.detail : ("Request failed (" + resp.status + ")");
      throw new Error(msg);
    }
    return data;
  };

  // Sidebar collapse & mobile drawer
  const sidebar = document.getElementById("sidebar");
  const toggleBtn = document.getElementById("sidebarToggle");
  const mobileBtn = document.getElementById("mobileMenuBtn");
  if (sidebar && localStorage.getItem("edgecause_sidebar") === "collapsed" && window.innerWidth > 768) {
    sidebar.classList.add("collapsed");
  }
  function handleSidebarToggle() {
    if (!sidebar) return;
    if (window.innerWidth <= 768) {
      sidebar.classList.toggle("mobile-open");
    } else {
      sidebar.classList.toggle("collapsed");
      localStorage.setItem("edgecause_sidebar", sidebar.classList.contains("collapsed") ? "collapsed" : "open");
    }
  }
  if (toggleBtn) toggleBtn.addEventListener("click", handleSidebarToggle);
  if (mobileBtn) mobileBtn.addEventListener("click", handleSidebarToggle);

  // 3-mode Theme (system / light / dark)
  const mqDark = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  function applyThemePref(pref) {
    const resolved = pref === "system" ? (mqDark && mqDark.matches ? "dark" : "light") : pref;
    document.documentElement.setAttribute("data-theme", resolved);
    document.documentElement.setAttribute("data-theme-pref", pref);
  }
  const initialPref = document.documentElement.getAttribute("data-theme-pref") || "system";
  applyThemePref(initialPref);
  if (mqDark && mqDark.addEventListener) {
    mqDark.addEventListener("change", () => {
      if ((document.documentElement.getAttribute("data-theme-pref") || "system") === "system") {
        applyThemePref("system");
      }
    });
  }

  const themeSelect = document.getElementById("themeSelect");
  if (themeSelect) {
    themeSelect.addEventListener("change", async () => {
      const pref = themeSelect.value;
      applyThemePref(pref);
      try {
        await window.apiFetch("/auth/theme", { method: "POST", body: JSON.stringify({ theme: pref }) });
      } catch (_) {}
    });
  }

  const logoutBtn = document.getElementById("logoutBtn");
  if (logoutBtn) {
    logoutBtn.addEventListener("click", async () => {
      try { await window.apiFetch("/auth/logout", { method: "POST" }); } catch (_) {}
      window.location.href = "/login";
    });
  }

  document.querySelectorAll("[data-tabs]").forEach(container => {
    const btns = container.querySelectorAll(".tab-btn");
    const panes = container.querySelectorAll(".tab-pane");
    btns.forEach(btn => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-tab");
        btns.forEach(b => b.classList.remove("active"));
        panes.forEach(p => p.classList.remove("active"));
        btn.classList.add("active");
        const pane = container.querySelector('[data-pane="' + target + '"]');
        if (pane) pane.classList.add("active");
      });
    });
  });
})();
