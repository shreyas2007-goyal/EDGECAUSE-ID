(function () {
  const page = document.body.getAttribute("data-page");
  if (!page) return;

  function setStatus(id, msg, isErr) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = msg;
    el.className = "alert " + (isErr ? "alert-error" : "alert-success");
    el.classList.remove("hidden");
  }

  // OVERVIEW & RESEARCH DASHBOARD: preview signal chart
  if (page === "overview" || page === "dashboard") {
    const canvas = document.getElementById("overviewSignalCanvas");
    if (canvas && canvas.dataset.signal) {
      const sig = JSON.parse(canvas.dataset.signal);
      window.EdgeCharts.drawTimeSeries(canvas, sig.slice(0, 3), ["Acc X", "Acc Y", "Acc Z"]);
    }
    document.querySelectorAll("[data-quick-action]").forEach(btn => {
      btn.addEventListener("click", async () => {
        const act = btn.getAttribute("data-quick-action");
        btn.disabled = true;
        try {
          if (act === "init-dataset") {
            await window.apiFetch("/api/datasets/import", { method: "POST" });
            window.location.reload();
          } else if (act === "train-model") {
            await window.apiFetch("/api/models/train", { method: "POST", body: JSON.stringify({ epochs: 5 }) });
            window.location.reload();
          }
        } catch (e) {
          alert(e.message);
          btn.disabled = false;
        }
      });
    });
  }

  // DATASET MANAGER
  if (page === "datasets") {
    const dsSelect = document.getElementById("datasetSelect");
    const sampleSelect = document.getElementById("sampleSelect");
    const canvas = document.getElementById("datasetSampleCanvas");
    const importBtn = document.getElementById("importDefaultBtn");
    const uploadForm = document.getElementById("uploadZipForm");
    const trainBtn = document.getElementById("trainModelBtn");

    async function loadSamplePreview() {
      if (!dsSelect || !sampleSelect || !sampleSelect.value) return;
      try {
        const d = await window.apiFetch(`/api/datasets/${dsSelect.value}/sample/${sampleSelect.value}`);
        document.getElementById("sampleMeta").textContent =
          `Sample ${d.sample_id} | Subject ${d.subject_id} | Split: ${d.split} | Activity: ${d.label_name}`;
        window.EdgeCharts.drawTimeSeries(canvas, d.signal.slice(0, 3), ["Acc X", "Acc Y", "Acc Z"]);
      } catch (e) {
        setStatus("datasetStatus", e.message, true);
      }
    }

    if (sampleSelect) sampleSelect.addEventListener("change", loadSamplePreview);
    if (sampleSelect && sampleSelect.value) loadSamplePreview();

    if (importBtn) {
      importBtn.addEventListener("click", async () => {
        importBtn.disabled = true;
        try {
          const r = await window.apiFetch("/api/datasets/import", { method: "POST" });
          setStatus("datasetStatus", `Loaded dataset ${r.name} (${r.num_samples} windows).`, false);
          setTimeout(() => window.location.reload(), 600);
        } catch (e) {
          setStatus("datasetStatus", e.message, true);
          importBtn.disabled = false;
        }
      });
    }

    if (uploadForm) {
      uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const fileIn = document.getElementById("haptZipFile");
        if (!fileIn.files.length) return setStatus("datasetStatus", "Select a .zip archive first.", true);
        const fd = new FormData();
        fd.append("file", fileIn.files[0]);
        try {
          const r = await window.apiFetch("/api/datasets/import", { method: "POST", body: fd });
          setStatus("datasetStatus", `Uploaded ${r.name} (${r.num_samples} windows).`, false);
          setTimeout(() => window.location.reload(), 600);
        } catch (err) {
          setStatus("datasetStatus", err.message, true);
        }
      });
    }

    if (trainBtn) {
      trainBtn.addEventListener("click", async () => {
        trainBtn.disabled = true;
        trainBtn.textContent = "Training 1D CNN...";
        try {
          const r = await window.apiFetch("/api/models/train", {
            method: "POST",
            body: JSON.stringify({ dataset_id: dsSelect ? Number(dsSelect.value) : null, epochs: 6 }),
          });
          setStatus("datasetStatus", `Trained ${r.version} | Test Acc: ${r.test_accuracy} | Macro F1: ${r.macro_f1}`, false);
          trainBtn.disabled = false;
          trainBtn.textContent = "Train 1D CNN Model";
        } catch (e) {
          setStatus("datasetStatus", e.message, true);
          trainBtn.disabled = false;
          trainBtn.textContent = "Train 1D CNN Model";
        }
      });
    }
  }

  // FAULT INJECTION LAB
  if (page === "fault_lab") {
    const stageSel = document.getElementById("faultStage");
    const typeSel = document.getElementById("faultType");
    const form = document.getElementById("faultLabForm");
    const catalog = form && form.dataset.catalog ? JSON.parse(form.dataset.catalog) : {};

    function populateTypes() {
      const opts = catalog[stageSel.value] || ["none"];
      typeSel.innerHTML = opts.map(t => `<option value="${t}">${t}</option>`).join("");
    }
    if (stageSel && typeSel) {
      stageSel.addEventListener("change", populateTypes);
      populateTypes();
    }

    if (form) {
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const btn = document.getElementById("runFaultBtn");
        btn.disabled = true;
        btn.textContent = "Running pipeline...";
        try {
          const payload = {
            sample_id: document.getElementById("faultSample").value,
            stage: stageSel.value,
            fault_type: typeSel.value,
            severity: Number(document.getElementById("faultSeverity").value),
            start_pos: Number(document.getElementById("faultStart").value),
            duration: Number(document.getElementById("faultDuration").value),
            seed: Number(document.getElementById("faultSeed").value),
            observability_level: document.getElementById("faultObsLevel").value,
          };
          const r = await window.apiFetch("/api/experiments", { method: "POST", body: JSON.stringify(payload) });
          setStatus("faultStatus", `Experiment ${r.experiment_code} completed. Clean: ${r.clean_prediction} -> Faulty: ${r.faulty_prediction}`, false);
          document.getElementById("faultResultBox").classList.remove("hidden");
          document.getElementById("resExpCode").textContent = r.experiment_code;
          document.getElementById("resCleanPred").textContent = r.clean_prediction;
          document.getElementById("resFaultyPred").textContent = `${r.faulty_prediction} (conf=${r.faulty_confidence})`;
          document.getElementById("resHashes").textContent = `in=${r.input_hash.slice(0, 14)}... | out=${r.output_hash.slice(0, 14)}...`;
          document.getElementById("resTraceLink").href = `/pipeline-trace?run_id=${r.faulty_run_id}`;
          const tr = await window.apiFetch(`/api/runs/${r.faulty_run_id}/trace?level=L3`);
          if (tr.signals && tr.signals.raw_sensor && tr.signals.sensor_output) {
            window.EdgeCharts.drawTimeSeries(document.getElementById("faultCompareCanvas"), [tr.signals.raw_sensor[0], tr.signals.sensor_output[0]], ["Original Ch0", "Modified Ch0"]);
          }
        } catch (err) {
          setStatus("faultStatus", err.message, true);
        } finally {
          btn.disabled = false;
          btn.textContent = "Inject Fault & Run Pipeline";
        }
      });
    }
  }

  // PIPELINE TRACE EXPLORER
  if (page === "pipeline_trace") {
    const runSel = document.getElementById("traceRunSelect");
    const lvlSel = document.getElementById("traceLevelSelect");
    const loadBtn = document.getElementById("loadTraceBtn");

    async function loadTrace() {
      if (!runSel || !runSel.value) return;
      try {
        const d = await window.apiFetch(`/api/runs/${runSel.value}/trace?level=${lvlSel.value}`);
        document.getElementById("traceSummary").textContent =
          `Run #${d.run_id} (${d.run_type}) | Level: ${d.observability_level} | Prediction: ${d.predicted_label} (${d.confidence}) | Latency: ${d.total_latency_ms} ms`;
        const timeline = document.getElementById("traceTimeline");
        timeline.innerHTML = [1, 2, 3, 4].map(ord => {
          const t = d.traces.find(x => x.stage_order === ord);
          if (!t) return `<div class="stage-box"><h4>Stage ${ord}</h4><p>Hidden at ${d.observability_level}</p></div>`;
          return `<div class="stage-box"><h4>${t.stage_order}. ${t.stage_name}</h4><p>Shape: ${t.input_shape} -> ${t.output_shape}</p><p>Duration: ${t.duration_ms} ms</p><p>Hash: ${t.data_hash.slice(0, 12)}...</p></div>`;
        }).join("");

        document.getElementById("rawJsonPre").textContent = JSON.stringify(d.traces, null, 2);
        if (d.signals && d.signals.sensor_output) {
          window.EdgeCharts.drawTimeSeries(document.getElementById("traceRawCanvas"), d.signals.sensor_output.slice(0, 3), ["Acc X", "Acc Y", "Acc Z"]);
        }
        if (d.signals && d.signals.preprocessed_output) {
          window.EdgeCharts.drawTimeSeries(document.getElementById("tracePrepCanvas"), d.signals.preprocessed_output.slice(0, 3), ["Norm X", "Norm Y", "Norm Z"]);
        }
      } catch (e) {
        setStatus("traceStatus", e.message, true);
      }
    }
    if (loadBtn) loadBtn.addEventListener("click", loadTrace);
    if (runSel && runSel.value) loadTrace();
  }

  // DIAGNOSIS ENGINE
  if (page === "diagnosis") {
    const form = document.getElementById("diagnosisForm");
    if (form) {
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const runId = document.getElementById("diagRunId").value;
        const method = document.getElementById("diagMethod").value;
        const lvl = document.getElementById("diagLevel").value;
        try {
          const r = await window.apiFetch(`/api/runs/${runId}/diagnose`, {
            method: "POST",
            body: JSON.stringify({ method, observability_level: lvl }),
          });
          document.getElementById("diagResultPanel").classList.remove("hidden");
          document.getElementById("diagStageOut").textContent = `${r.predicted_stage} (${r.status})`;
          document.getElementById("diagConfOut").textContent = `Confidence: ${r.confidence} | Abstained: ${r.abstained}`;
          document.getElementById("diagEvidenceList").innerHTML = r.supporting_evidence.map(x => `<li>${x}</li>`).join("");
          document.getElementById("diagMissingList").innerHTML = r.missing_observations.length
            ? r.missing_observations.map(x => `<li>${x}</li>`).join("")
            : "<li>None (full observability)</li>";
          document.getElementById("diagRankedBody").innerHTML = r.ranked_causes
            .map(c => `<tr><td>${c.stage}</td><td>${c.probability}</td></tr>`).join("");
        } catch (err) {
          setStatus("diagStatus", err.message, true);
        }
      });
    }
  }

  // IDENTIFIABILITY ANALYSIS
  if (page === "identifiability") {
    const pairBtn = document.getElementById("runMatchedPairBtn");
    const ablBtn = document.getElementById("runAblationBtn");

    if (pairBtn) {
      pairBtn.addEventListener("click", async () => {
        pairBtn.disabled = true;
        try {
          const sampleId = document.getElementById("pairSampleId").value || null;
          const r = await window.apiFetch("/api/identifiability/matched-pair", {
            method: "POST",
            body: JSON.stringify({ sample_id: sampleId }),
          });
          document.getElementById("matchedPairResult").classList.remove("hidden");
          document.getElementById("pairNote").textContent = r.identifiability_note;
          document.getElementById("pairMetrics").textContent =
            `Max Abs Diff: ${r.max_abs_diff} | L2 Diff: ${r.l2_diff} | Equivalent: ${r.model_inputs_equivalent}`;
          document.getElementById("pairTableBody").innerHTML = `
            <tr><td>Scenario A (SENSOR)</td><td>${r.scenario_a.predicted_label}</td><td>${r.scenario_a.sensor_hash}</td><td>${r.scenario_a.model_input_hash}</td><td>${r.scenario_a.s1_ch0_zero_fraction}</td></tr>
            <tr><td>Scenario B (PREPROCESSING)</td><td>${r.scenario_b.predicted_label}</td><td>${r.scenario_b.sensor_hash}</td><td>${r.scenario_b.model_input_hash}</td><td>${r.scenario_b.s1_ch0_zero_fraction}</td></tr>
          `;
        } catch (e) {
          setStatus("identStatus", e.message, true);
        } finally {
          pairBtn.disabled = false;
        }
      });
    }

    if (ablBtn) {
      ablBtn.addEventListener("click", async () => {
        ablBtn.disabled = true;
        ablBtn.textContent = "Running L0-L3 ablation...";
        try {
          const method = document.getElementById("ablationMethod").value;
          const r = await window.apiFetch("/api/identifiability/ablation", {
            method: "POST",
            body: JSON.stringify({ method, num_samples: 4 }),
          });
          document.getElementById("ablationResult").classList.remove("hidden");
          document.getElementById("ablationTableBody").innerHTML = r.levels.map(l => `
            <tr>
              <td><strong>${l.level}</strong></td>
              <td>${l.attribution_accuracy}</td>
              <td>${l.macro_f1}</td>
              <td>${l.diagnostic_coverage}</td>
              <td>${l.false_certain_rate}</td>
              <td>${l.selective_risk}</td>
              <td>${l.diag_overhead_ms} ms</td>
            </tr>
          `).join("");
          window.EdgeCharts.drawBarChart(
            document.getElementById("ablationCanvas"),
            r.levels.map(l => ({ label: l.level, value: l.attribution_accuracy, color: "#168C91" }))
          );
        } catch (e) {
          setStatus("identStatus", e.message, true);
        } finally {
          ablBtn.disabled = false;
          ablBtn.textContent = "Run L0-L3 Ablation Study";
        }
      });
    }
  }

  // COUNTERFACTUAL REPLAY
  if (page === "replay") {
    const form = document.getElementById("replayForm");
    if (form) {
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const runId = document.getElementById("replayRunId").value;
        const action = document.getElementById("replayAction").value;
        try {
          const r = await window.apiFetch(`/api/runs/${runId}/replay`, {
            method: "POST",
            body: JSON.stringify({ repair_action: action }),
          });
          document.getElementById("replayResult").classList.remove("hidden");
          document.getElementById("replayBefore").textContent = `${r.before_prediction} (${r.before_confidence})`;
          document.getElementById("replayAfter").textContent = `${r.after_prediction} (${r.after_confidence})`;
          document.getElementById("replayTruth").textContent = r.ground_truth_label;
          document.getElementById("replayStatusBadge").textContent = r.recovery_status;
          document.getElementById("replaySummary").textContent = r.evidence_summary;
        } catch (err) {
          setStatus("replayErr", err.message, true);
        }
      });
    }
  }

  // EXPERIMENTS LIST
  if (page === "experiments") {
    document.querySelectorAll("[data-delete-exp]").forEach(btn => {
      btn.addEventListener("click", async () => {
        const id = btn.getAttribute("data-delete-exp");
        if (!confirm("Delete this experiment and its traces?")) return;
        try {
          await window.apiFetch(`/api/experiments/${id}`, { method: "DELETE" });
          window.location.reload();
        } catch (e) {
          alert(e.message);
        }
      });
    });
  }

  // BENCHMARK
  if (page === "benchmark") {
    const canvas = document.getElementById("benchmarkChart");
    if (canvas && canvas.dataset.methods) {
      const methods = JSON.parse(canvas.dataset.methods);
      const items = methods
        .filter(m => m.evaluated)
        .map(m => ({ label: m.method, value: m.attribution_accuracy || 0, color: "#356FC5" }));
      window.EdgeCharts.drawBarChart(canvas, items);
    }
  }

  // SETTINGS & PROFILE DASHBOARD
  if (page === "settings") {
    const profileForm = document.getElementById("profileUpdateForm");
    if (profileForm) {
      profileForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        try {
          await window.apiFetch("/auth/profile", {
            method: "POST",
            body: JSON.stringify({
              full_name: document.getElementById("profFullName").value,
              title_role: document.getElementById("profTitle").value,
              organization: document.getElementById("profOrg").value,
              phone_number: document.getElementById("profPhone").value,
              bio: document.getElementById("profBio").value,
            }),
          });
          setStatus("settingsStatus", "Profile details saved.", false);
          setTimeout(() => window.location.reload(), 500);
        } catch (err) {
          setStatus("settingsStatus", err.message, true);
        }
      });
    }

    const avatarForm = document.getElementById("avatarUploadForm");
    if (avatarForm) {
      avatarForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const fileIn = document.getElementById("avatarFileInput");
        if (!fileIn.files.length) return setStatus("settingsStatus", "Select an image file first.", true);
        const fd = new FormData();
        fd.append("file", fileIn.files[0]);
        try {
          await window.apiFetch("/auth/profile/avatar", { method: "POST", body: fd });
          setStatus("settingsStatus", "Profile photo updated.", false);
          setTimeout(() => window.location.reload(), 500);
        } catch (err) {
          setStatus("settingsStatus", err.message, true);
        }
      });
    }

    const pwForm = document.getElementById("changePwForm");
    if (pwForm) {
      pwForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        try {
          await window.apiFetch("/auth/password/change", {
            method: "POST",
            body: JSON.stringify({
              current_password: document.getElementById("curPw").value,
              new_password: document.getElementById("newPw").value,
            }),
          });
          setStatus("settingsStatus", "Password updated. Redirecting to login...", false);
          setTimeout(() => { window.location.href = "/login"; }, 900);
        } catch (err) {
          setStatus("settingsStatus", err.message, true);
        }
      });
    }
  }

  // ADMIN USER MANAGEMENT
  if (page === "admin") {
    const createForm = document.getElementById("createUserForm");
    if (createForm) {
      createForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        try {
          await window.apiFetch("/api/admin/users", {
            method: "POST",
            body: JSON.stringify({
              username: document.getElementById("newUsername").value,
              email: document.getElementById("newEmail").value,
              full_name: document.getElementById("newFullName").value,
              password: document.getElementById("newUserPw").value,
              role: document.getElementById("newUserRole").value,
            }),
          });
          window.location.reload();
        } catch (err) {
          setStatus("adminStatus", err.message, true);
        }
      });
    }
    document.querySelectorAll("[data-toggle-user]").forEach(btn => {
      btn.addEventListener("click", async () => {
        const uid = btn.getAttribute("data-toggle-user");
        const active = btn.getAttribute("data-active") === "true";
        try {
          await window.apiFetch(`/api/admin/users/${uid}`, {
            method: "PATCH",
            body: JSON.stringify({ is_active: !active }),
          });
          window.location.reload();
        } catch (err) {
          setStatus("adminStatus", err.message, true);
        }
      });
    });
    document.querySelectorAll("[data-revoke-user]").forEach(btn => {
      btn.addEventListener("click", async () => {
        const uid = btn.getAttribute("data-revoke-user");
        try {
          const r = await window.apiFetch(`/api/admin/users/${uid}/revoke-sessions`, { method: "POST" });
          setStatus("adminStatus", `Revoked ${r.revoked_count} active session(s).`, false);
        } catch (err) {
          setStatus("adminStatus", err.message, true);
        }
      });
    });
  }

  // KNOWLEDGE RAG ASSISTANT
  if (page === "assistant") {
    const uploadForm = document.getElementById("ragUploadForm");
    const askForm = document.getElementById("ragAskForm");
    const qInput = document.getElementById("ragQuestionInput");
    const historyBox = document.getElementById("ragHistoryBox");
    const clearBtn = document.getElementById("clearRagHistoryBtn");

    if (uploadForm) {
      uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const fileIn = document.getElementById("ragFileInput");
        if (!fileIn.files.length) return setStatus("ragStatus", "Select a .txt, .md, .csv, or .json file first.", true);
        const fd = new FormData();
        fd.append("file", fileIn.files[0]);
        try {
          const r = await window.apiFetch("/api/assistant/upload", { method: "POST", body: fd });
          setStatus("ragStatus", `Indexed ${r.filename} (${r.chunks} chunks).`, false);
          setTimeout(() => window.location.reload(), 500);
        } catch (err) {
          setStatus("ragStatus", err.message, true);
        }
      });
    }

    document.querySelectorAll("[data-delete-rag]").forEach(btn => {
      btn.addEventListener("click", async () => {
        const fname = btn.getAttribute("data-delete-rag");
        if (!confirm(`Delete uploaded file '${fname}'?`)) return;
        try {
          await window.apiFetch(`/api/assistant/docs/${encodeURIComponent(fname)}`, { method: "DELETE" });
          window.location.reload();
        } catch (err) {
          setStatus("ragStatus", err.message, true);
        }
      });
    });

    if (clearBtn && historyBox) {
      clearBtn.addEventListener("click", () => {
        historyBox.innerHTML = '<div class="empty-state" id="ragEmptyHistory">History cleared. Ask a question above.</div>';
      });
    }

    async function runAsk(question) {
      try {
        const r = await window.apiFetch("/api/assistant/ask", {
          method: "POST",
          body: JSON.stringify({ question }),
        });
        const emptyHint = document.getElementById("ragEmptyHistory");
        if (emptyHint) emptyHint.remove();

        const card = document.createElement("div");
        card.className = "stage-box";
        const qEl = document.createElement("div");
        qEl.style.fontWeight = "600";
        qEl.style.marginBottom = "6px";
        qEl.textContent = "Q: " + question;

        const aEl = document.createElement("div");
        aEl.className = "alert alert-success";
        aEl.style.whiteSpace = "pre-wrap";
        aEl.style.marginBottom = "8px";
        aEl.textContent = r.answer;

        card.appendChild(qEl);
        card.appendChild(aEl);

        if (r.matches && r.matches.length) {
          const srcTitle = document.createElement("div");
          srcTitle.style.fontSize = "11.5px";
          srcTitle.style.color = "var(--muted)";
          srcTitle.textContent = "Sources: " + r.matches.map(m => `${m.source} (${m.score})`).join(" • ");
          card.appendChild(srcTitle);
        }
        historyBox.prepend(card);
        qInput.value = "";
      } catch (err) {
        setStatus("ragStatus", err.message, true);
      }
    }

    if (askForm) {
      askForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const q = qInput.value.trim();
        if (q) await runAsk(q);
      });
    }

    document.querySelectorAll("[data-rag-prompt]").forEach(btn => {
      btn.addEventListener("click", async () => {
        const q = btn.getAttribute("data-rag-prompt");
        qInput.value = q;
        await runAsk(q);
      });
    });
  }
})();
