const $ = (id) => document.getElementById(id);
const API = window.location.origin;

const logEl = $("log");
const form = $("analyzeForm");
const input = $("urlInput");
const button = $("analyzeBtn");

function log(message) {
  const stamp = new Date().toLocaleTimeString();
  logEl.textContent += `\n[${stamp}] ${message}`;
  logEl.scrollTop = logEl.scrollHeight;
}

function fmtNumber(v) {
  if (v === null || v === undefined || v === "" || Number.isNaN(Number(v))) return "—";
  const n = Number(v);
  if (Math.abs(n) >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (Math.abs(n) >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return n.toLocaleString();
}

function titleCase(value) {
  return String(value || "—").replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
}

function setStep(index, state, text) {
  const steps = document.querySelectorAll("#steps .step");
  const step = steps[index];
  if (!step) return;
  step.classList.remove("running", "done", "error");
  if (state) step.classList.add(state);
  const status = step.querySelector("em");
  if (status) status.textContent = text || titleCase(state || "idle");
}

function resetSteps() {
  document.querySelectorAll("#steps .step").forEach(step => {
    step.classList.remove("running", "done", "error");
    step.querySelector("em").textContent = "Idle";
  });
}

function setProfile(profile = {}) {
  $("name").textContent = profile.name || "No profile name";
  $("handle").textContent = profile.screen_name ? `@${profile.screen_name}` : "@username";
  $("bio").textContent = profile.description || "No public biography extracted.";
  $("followers").textContent = fmtNumber(profile.followers_count);
  $("following").textContent = fmtNumber(profile.friends_count);
  $("posts").textContent = fmtNumber(profile.statuses_count);

  const avatar = $("avatar");
  if (profile.profile_image_url) {
    avatar.src = profile.profile_image_url;
    avatar.style.display = "block";
    avatar.onerror = () => { avatar.style.display = "none"; };
  } else {
    avatar.removeAttribute("src");
    avatar.style.display = "none";
  }

  $("verified").style.display = profile.verified ? "grid" : "none";
}

function setEvidence(profile = {}, scraping = {}) {
  const fields = [
    ["Platform", profile.platform],
    ["Profile URL", profile.profile_url],
    ["Name", profile.name],
    ["Username", profile.screen_name],
    ["Bio", profile.description],
    ["Followers", fmtNumber(profile.followers_count)],
    ["Following", fmtNumber(profile.friends_count)],
    ["Posts", fmtNumber(profile.statuses_count)],
    ["Location", profile.location],
    ["Verified", profile.verified === null || profile.verified === undefined ? "Unknown" : profile.verified ? "Yes" : "No"],
    ["Profile Image", profile.profile_image_url ? "Available" : "Missing"],
    ["Scraping Source", scraping.source],
    ["Evidence Score", scraping.evidence_score],
    ["Requests Status", scraping.requests_status],
    ["Playwright Status", scraping.playwright_status],
  ];

  $("fieldCount").textContent = `${fields.filter(([, v]) => v !== null && v !== undefined && v !== "").length} fields`;
  $("evidenceList").innerHTML = fields.map(([label, value]) =>
    `<div class="evidence-item"><span>${escapeHtml(label)}</span><b>${escapeHtml(value === null || value === undefined || value === "" ? "—" : String(value))}</b></div>`
  ).join("");
}

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;","\"":"&quot;"}[c]));
}

function updateResult(data) {
  const profile = data.profile || data.profile_evidence || {};
  const scraping = data.scraping || {};
  const tier1 = data.tier1 || {};
  const tier2 = data.tier2 || {};
  const quality = data.data_quality || {};

  $("platform").textContent = titleCase(data.platform || profile.platform);
  $("username").textContent = data.username ? `@${data.username}` : "—";
  $("score").textContent = scraping.evidence_score !== undefined ? `${scraping.evidence_score}/100` : "—";
  $("quality").textContent = quality.quality ? `Data quality: ${quality.quality}` : scraping.status || "—";
  $("fakeProb").textContent = tier1.fake_probability != null ? `${(Number(tier1.fake_probability) * 100).toFixed(1)}%` : "—";
  $("tier1State").textContent = tier1.status === "success" ? `${tier1.feature_count || 42} features` : (tier1.status || "Not executed");
  $("decision").textContent = titleCase(data.final_decision || data.decision);
  $("decisionSub").textContent = data.final_reason || data.reason || "—";
  $("sourceBadge").textContent = scraping.source ? titleCase(scraping.source) : "—";
  $("runState").textContent = scraping.status ? titleCase(scraping.status) : "Complete";

  const probability = Math.max(0, Math.min(1, Number(tier1.fake_probability || 0)));
  $("gaugeValue").textContent = `${(probability * 100).toFixed(0)}%`;
  $("gaugeFill").style.borderTopColor = probability >= 0.5 ? "#ff6674" : "#57d68d";
  $("gaugeFill").style.borderRightColor = probability >= 0.75 ? "#ff6674" : "#57d68d";
  $("gaugeFill").style.transform = `rotate(${(-45 + probability * 360)}deg)`;

  $("xgbOut").textContent = tier1.prediction ? `${tier1.prediction} · ${(Number(tier1.fake_probability || 0) * 100).toFixed(1)}%` : "—";
  $("geminiOut").textContent = tier2.required ? (tier2.status === "success" ? `${tier2.assessment || "Assessment"} · ${tier2.confidence != null ? (Number(tier2.confidence) * 100).toFixed(0) + "%" : "—"}` : (tier2.status || "Unavailable")) : "Not required";

  setProfile(profile);
  setEvidence(profile, scraping);

  const escalation = data.tier2_required ? "Escalated" : "Not required";
  setStep(0, "done", "Done");
  setStep(1, scraping.status === "SCRAPING_SUCCESS" ? "done" : "error", scraping.status === "SCRAPING_SUCCESS" ? "Done" : "Failed");
  setStep(2, scraping.evidence_score >= 50 ? "done" : "error", scraping.evidence_score >= 50 ? "Done" : "Low");
  setStep(3, tier1.status === "success" ? "done" : "error", tier1.status === "success" ? "Done" : "Error");
  setStep(4, tier2.required ? (tier2.status === "success" ? "done" : "error") : "done", escalation);
  setStep(5, "done", "Complete");
}

async function checkHealth() {
  try {
    const res = await fetch(`${API}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    $("systemDot").className = "dot online";
    $("systemStatus").textContent = "System Ready";
    $("systemSub").textContent = "Python API online";
    log("[API] Python backend online.");
  } catch (err) {
    $("systemDot").className = "dot offline";
    $("systemStatus").textContent = "Backend Offline";
    $("systemSub").textContent = "Start backendapi.py";
    log(`[API] Health check failed: ${err.message}`);
  }
}

async function analyze(url) {
  if (!url) return;
  button.disabled = true;
  button.textContent = "Analyzing...";
  resetSteps();
  setStep(0, "running", "Running");
  $("runState").textContent = "Running";
  log(`[REQUEST] Analyze ${url}`);

  try {
    setStep(0, "done", "Done");
    setStep(1, "running", "Scraping");
    log("[SCRAPER] Collecting public evidence with requests/playwright...");

    const response = await fetch(`${API}/api/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url })
    });

    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);

    log(`[SCRAPER] ${data.scraping?.status || "completed"}`);
    log(`[EVIDENCE] Score: ${data.scraping?.evidence_score ?? "—"}/100`);
    setStep(1, data.scraping?.status === "SCRAPING_SUCCESS" ? "done" : "error", data.scraping?.status === "SCRAPING_SUCCESS" ? "Done" : "Failed");
    setStep(2, "running", "Scoring");
    await new Promise(r => setTimeout(r, 150));
    setStep(2, (data.scraping?.evidence_score || 0) >= 50 ? "done" : "error", (data.scraping?.evidence_score || 0) >= 50 ? "Done" : "Low");
    setStep(3, "running", "Predicting");
    await new Promise(r => setTimeout(r, 150));
    setStep(3, data.tier1?.status === "success" ? "done" : "error", data.tier1?.status === "success" ? "Done" : "Error");
    log(`[TIER-1] ${data.tier1?.prediction || "not executed"} / P(fake) ${data.tier1?.fake_probability != null ? (Number(data.tier1.fake_probability) * 100).toFixed(1) + "%" : "—"}`);
    setStep(4, "running", data.tier2_required ? "Escalating" : "Skipping");
    await new Promise(r => setTimeout(r, 150));
    setStep(4, data.tier2_required ? (data.tier2?.status === "success" ? "done" : "error") : "done", data.tier2_required ? (data.tier2?.status === "success" ? "Done" : "Unavailable") : "Not required");
    setStep(5, "done", "Complete");

    updateResult(data);
    log(`[FINAL] ${data.final_decision || data.decision} — ${data.final_reason || data.reason || ""}`);
    $("runState").textContent = "Complete";
  } catch (err) {
    log(`[ERROR] ${err.message}`);
    setStep(1, "error", "Error");
    $("runState").textContent = "Error";
    $("decision").textContent = "ERROR";
    $("decisionSub").textContent = err.message;
  } finally {
    button.disabled = false;
    button.textContent = "Analyze Profile";
  }
}

form.addEventListener("submit", e => {
  e.preventDefault();
  analyze(input.value.trim());
});

document.querySelectorAll(".quick button").forEach(btn => {
  btn.addEventListener("click", () => {
    input.value = btn.dataset.url;
    analyze(btn.dataset.url);
  });
});

$("clearLog").addEventListener("click", () => {
  logEl.textContent = "[SYSTEM] Audit log cleared.";
});

$("themeBtn").addEventListener("click", () => {
  document.documentElement.classList.toggle("light");
  localStorage.setItem("socialshield-theme", document.documentElement.classList.contains("light") ? "light" : "dark");
});
if (localStorage.getItem("socialshield-theme") === "light") document.documentElement.classList.add("light");

checkHealth();
