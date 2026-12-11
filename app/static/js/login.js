(function () {
  const themeSel = document.getElementById("loginThemeSelect");
  const mqDark = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  function applyLoginTheme(pref) {
    const resolved = pref === "system" ? (mqDark && mqDark.matches ? "dark" : "light") : pref;
    document.documentElement.setAttribute("data-theme", resolved);
    document.documentElement.setAttribute("data-theme-pref", pref);
  }
  const savedPref = localStorage.getItem("edgecause_login_theme") || "system";
  if (themeSel) {
    themeSel.value = savedPref;
    themeSel.addEventListener("change", () => {
      const p = themeSel.value;
      localStorage.setItem("edgecause_login_theme", p);
      applyLoginTheme(p);
    });
  }
  applyLoginTheme(savedPref);
  if (mqDark && mqDark.addEventListener) {
    mqDark.addEventListener("change", () => {
      if ((localStorage.getItem("edgecause_login_theme") || "system") === "system") {
        applyLoginTheme("system");
      }
    });
  }

  const loginForm = document.getElementById("loginForm");
  const regForm = document.getElementById("registerForm");
  const tabSignIn = document.getElementById("tabSignIn");
  const tabSignUp = document.getElementById("tabSignUp");

  const identInput = document.getElementById("identifier");
  const pwInput = document.getElementById("password");
  const rememberInput = document.getElementById("rememberSession");
  const toggleBtn = document.getElementById("pwToggle");
  const submitBtn = document.getElementById("signInBtn");
  const sendOtpBtn = document.getElementById("sendOtpBtn");
  const signUpBtn = document.getElementById("signUpBtn");
  const backStep1Btn = document.getElementById("backStep1Btn");
  const regStep1 = document.getElementById("regStep1");
  const regStep2 = document.getElementById("regStep2");
  const otpNotice = document.getElementById("otpNotice");
  const errBox = document.getElementById("loginError");

  function showError(msg) {
    errBox.textContent = msg;
    errBox.classList.add("visible");
  }
  function clearError() {
    errBox.classList.remove("visible");
  }
  function extractError(data, fallback) {
    if (!data || !data.detail) return fallback;
    if (Array.isArray(data.detail)) return data.detail.map(x => x.msg).join(" ");
    return String(data.detail);
  }

  if (tabSignIn && tabSignUp) {
    tabSignIn.addEventListener("click", () => {
      clearError();
      tabSignIn.classList.add("active");
      tabSignUp.classList.remove("active");
      loginForm.classList.remove("hidden");
      regForm.classList.add("hidden");
    });
    tabSignUp.addEventListener("click", () => {
      clearError();
      tabSignUp.classList.add("active");
      tabSignIn.classList.remove("active");
      regForm.classList.remove("hidden");
      loginForm.classList.add("hidden");
    });
  }

  if (toggleBtn && pwInput) {
    toggleBtn.addEventListener("click", () => {
      const isPw = pwInput.type === "password";
      pwInput.type = isPw ? "text" : "password";
      toggleBtn.textContent = isPw ? "Hide" : "Show";
    });
  }

  if (loginForm) {
    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearError();

      const identifier = identInput.value.trim();
      const password = pwInput.value;
      if (!identifier || !password) {
        showError("Please enter both your email/username and password.");
        return;
      }

      submitBtn.disabled = true;
      submitBtn.textContent = "Signing in...";

      try {
        const resp = await fetch("/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            identifier,
            password,
            remember_session: Boolean(rememberInput && rememberInput.checked),
          }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          showError(extractError(data, "Invalid credentials or account unavailable."));
          submitBtn.disabled = false;
          submitBtn.textContent = "Sign In to Workspace";
          return;
        }
        window.location.href = "/overview";
      } catch (err) {
        showError("Network error while signing in.");
        submitBtn.disabled = false;
        submitBtn.textContent = "Sign In to Workspace";
      }
    });
  }

  if (sendOtpBtn) {
    sendOtpBtn.addEventListener("click", async () => {
      clearError();
      const username = document.getElementById("regUsername").value.trim();
      const email = document.getElementById("regEmail").value.trim();
      const phone_number = document.getElementById("regPhone").value.trim();
      const password = document.getElementById("regPassword").value;

      if (!username || !email || !password) {
        showError("Username, email, and password are required.");
        return;
      }

      sendOtpBtn.disabled = true;
      sendOtpBtn.textContent = "Sending OTP...";

      try {
        const resp = await fetch("/auth/register/request-otp", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username, email, phone_number, password }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          showError(extractError(data, "Could not send verification OTP."));
          sendOtpBtn.disabled = false;
          sendOtpBtn.textContent = "Send Verification OTP";
          return;
        }
        regStep1.classList.add("hidden");
        regStep2.classList.remove("hidden");
        otpNotice.textContent = data.dev_otp_preview
          ? `${data.message} (Dev OTP: ${data.dev_otp_preview})`
          : data.message;
      } catch (err) {
        showError("Network error while requesting OTP.");
      } finally {
        sendOtpBtn.disabled = false;
        sendOtpBtn.textContent = "Send Verification OTP";
      }
    });
  }

  if (backStep1Btn) {
    backStep1Btn.addEventListener("click", () => {
      clearError();
      regStep2.classList.add("hidden");
      regStep1.classList.remove("hidden");
    });
  }

  if (regForm) {
    regForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearError();

      const username = document.getElementById("regUsername").value.trim();
      const email = document.getElementById("regEmail").value.trim();
      const phone_number = document.getElementById("regPhone").value.trim();
      const password = document.getElementById("regPassword").value;
      const otp_code = document.getElementById("regOtpCode").value.trim();

      if (!otp_code || otp_code.length !== 6) {
        showError("Enter the 6-digit verification OTP.");
        return;
      }

      signUpBtn.disabled = true;
      signUpBtn.textContent = "Verifying OTP...";

      try {
        const resp = await fetch("/auth/register/verify-otp", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username, email, phone_number, password, otp_code }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          showError(extractError(data, "OTP verification failed."));
          signUpBtn.disabled = false;
          signUpBtn.textContent = "Verify OTP & Create Account";
          return;
        }
        window.location.href = "/overview";
      } catch (err) {
        showError("Network error while verifying OTP.");
        signUpBtn.disabled = false;
        signUpBtn.textContent = "Verify OTP & Create Account";
      }
    });
  }
})();
