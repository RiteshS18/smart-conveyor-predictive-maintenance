/**
 * CONCRETE-VISION 3DCP — Inline Quality Monitoring & Closed-Loop Remediation
 * Real-time WebSocket Telemetry, Defect Simulation & Computer Vision Pipeline.
 */

// Helper selectors
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

// State
let ws = null;
let activeDefect = "optimal";
let activeOverlay = "raw";
let currentScore = 96.4;
let machineRunning = true;

// Circumferences for SVG donuts
const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 40;   // r = 40 -> ~251.32
const DONUT_CIRCUMFERENCE = 2 * Math.PI * 38;   // r = 38 -> ~238.76

async function api(path, method = "GET", body) {
  try {
    const res = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
    return await res.json();
  } catch (e) {
    console.error("API error:", path, e);
    return null;
  }
}

// -------------------------------------------------------------
// Quality Telemetry & Texture Breakdown Rendering
// -------------------------------------------------------------
function updateTelemetryUI(data) {
  if (!data) return;

  const score = data.astm_c1922_score ?? 96.4;
  const isPass = data.spec_status === "PASS";

  // Score text & gauge
  const scoreEl = $("#telemetry-score");
  if (scoreEl) scoreEl.textContent = score.toFixed(1);

  const gaugeBar = $("#gauge-bar");
  if (gaugeBar) {
    const offset = GAUGE_CIRCUMFERENCE * (1 - Math.min(100, Math.max(0, score)) / 100);
    gaugeBar.style.strokeDashoffset = offset;
    gaugeBar.style.stroke = isPass ? "#10b981" : "#ef4444";
  }

  // Spec status badge
  const specBadge = $("#spec-status-badge");
  if (specBadge) {
    specBadge.textContent = isPass ? "SPEC: PASS" : "SPEC: FAIL";
    specBadge.className = `spec-badge ${isPass ? "pass" : "fail"}`;
  }

  // Metric 1: Thickness
  const thickVal = data.layer_thickness ?? 6.39;
  const thickOk = data.thickness_status === "IN-SPEC";
  const elThick = $("#val-thickness");
  const badgeThick = $("#badge-thickness");
  if (elThick) elThick.textContent = thickVal.toFixed(2);
  if (badgeThick) {
    badgeThick.textContent = thickOk ? "IN-SPEC" : "OUT-OF-SPEC";
    badgeThick.className = `metric-tag ${thickOk ? "in-spec" : "out-spec"}`;
  }

  // Metric 2: Orientation
  const orientVal = data.orientation_deg ?? -0.3;
  const orientOk = data.orientation_status === "IN-SPEC";
  const elOrient = $("#val-orientation");
  const badgeOrient = $("#badge-orientation");
  if (elOrient) elOrient.textContent = orientVal.toFixed(1);
  if (badgeOrient) {
    badgeOrient.textContent = orientOk ? "IN-SPEC" : "OUT-OF-SPEC";
    badgeOrient.className = `metric-tag ${orientOk ? "in-spec" : "out-spec"}`;
  }

  // Metric 3: Curvature
  const curvVal = data.curvature_k ?? -0.0087;
  const curvOk = data.curvature_status === "IN-SPEC";
  const elCurv = $("#val-curvature");
  const badgeCurv = $("#badge-curvature");
  if (elCurv) elCurv.textContent = curvVal.toFixed(4);
  if (badgeCurv) {
    badgeCurv.textContent = curvOk ? "IN-SPEC" : "OUT-OF-SPEC";
    badgeCurv.className = `metric-tag ${curvOk ? "in-spec" : "out-spec"}`;
  }

  // Metric 4: Clearance
  const clearVal = data.nozzle_clearance ?? 5.80;
  const clearOk = data.clearance_status === "IN-SPEC";
  const elClear = $("#val-clearance");
  const badgeClear = $("#badge-clearance");
  if (elClear) elClear.textContent = clearVal.toFixed(2);
  if (badgeClear) {
    badgeClear.textContent = clearOk ? "IN-SPEC" : "OUT-OF-SPEC";
    badgeClear.className = `metric-tag ${clearOk ? "in-spec" : "out-spec"}`;
  }

  // Material Texture Breakdown Donut & Percentages
  const breakdown = data.texture_breakdown || { good: 96, fluid: 2, dry: 2, tearing: 0 };
  const pGood = Math.round(breakdown.good ?? 0);
  const pFluid = Math.round(breakdown.fluid ?? 0);
  const pDry = Math.round(breakdown.dry ?? 0);
  const pTearing = Math.round(breakdown.tearing ?? 0);

  if ($("#pct-good")) $("#pct-good").textContent = `${pGood}%`;
  if ($("#pct-fluid")) $("#pct-fluid").textContent = `${pFluid}%`;
  if ($("#pct-dry")) $("#pct-dry").textContent = `${pDry}%`;
  if ($("#pct-tearing")) $("#pct-tearing").textContent = `${pTearing}%`;

  // Update SVG Donut segments
  updateTextureDonut([
    { id: "arc-good", pct: pGood },
    { id: "arc-fluid", pct: pFluid },
    { id: "arc-dry", pct: pDry },
    { id: "arc-tearing", pct: pTearing },
  ]);
}

function updateTextureDonut(slices) {
  let accumulatedOffset = 0;
  slices.forEach((slice) => {
    const el = $(`#${slice.id}`);
    if (!el) return;
    const length = (slice.pct / 100) * DONUT_CIRCUMFERENCE;
    el.setAttribute("stroke-dasharray", `${length} ${DONUT_CIRCUMFERENCE}`);
    el.setAttribute("stroke-dashoffset", `${-accumulatedOffset}`);
    accumulatedOffset += length;
  });
}

function updateMotorUI(running) {
  machineRunning = running;
  const pill = $("#motor-status-pill");
  const diagMotor = $("#diag-motor-state");
  const diagTag = $("#diag-interlock-tag");

  if (pill) {
    if (running) {
      pill.className = "motor-badge";
      pill.innerHTML = `<span class="led-dot led-green"></span>MOTOR: RUNNING (EXTRUDING)`;
    } else {
      pill.className = "motor-badge stopped";
      pill.innerHTML = `<span class="led-dot led-red"></span>MOTOR: STOPPED (E-STOP / HALTED)`;
    }
  }

  if (diagMotor) {
    diagMotor.textContent = running ? "ACTIVE (ON)" : "HALTED (E-STOP TRIP)";
    diagMotor.style.color = running ? "#10b981" : "#ef4444";
  }
  if (diagTag) {
    diagTag.textContent = running ? "INTERLOCK: ARMED_SAFE" : "INTERLOCK: EMERGENCY_STOPPED";
    diagTag.className = `metric-tag ${running ? "in-spec" : "out-spec"}`;
  }
}

// -------------------------------------------------------------
// Defect Simulation Controls
// -------------------------------------------------------------
function setupDefectButtons() {
  const group = $("#sim-btn-group");
  if (!group) return;

  group.addEventListener("click", async (e) => {
    const btn = e.target.closest(".sim-btn");
    if (!btn) return;
    const defect = btn.getAttribute("data-defect");
    if (!defect) return;

    // Show temporary pipeline spinner to simulate processing
    const spinner = $("#cv-spinner");
    if (spinner) {
      spinner.classList.remove("hidden");
      setTimeout(() => spinner.classList.add("hidden"), 350);
    }

    // Update active button state
    $$(".sim-btn", group).forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeDefect = defect;

    // Call API
    const res = await api("/api/defect/simulate", "POST", { defect });
    if (res && res.telemetry) {
      updateTelemetryUI(res.telemetry);
    }
  });
}

// -------------------------------------------------------------
// Computer Vision Overlays Tabs
// -------------------------------------------------------------
function setupOverlayTabs() {
  const container = $("#overlay-tabs");
  if (!container) return;

  container.addEventListener("click", async (e) => {
    const btn = e.target.closest(".ov-btn");
    if (!btn) return;
    const overlay = btn.getAttribute("data-overlay");
    if (!overlay) return;

    $$(".ov-btn", container).forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeOverlay = overlay;

    await api("/api/overlay/set", "POST", { overlay });
  });
}

// -------------------------------------------------------------
// Hover Telemetry HUD on Video Canvas
// -------------------------------------------------------------
function setupHoverTelemetry() {
  const container = $("#video-container");
  const img = $("#feed");
  if (!container || !img) return;

  container.addEventListener("mousemove", (e) => {
    const rect = img.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height, e.clientY - rect.top));

    // Scale to native 960x540 frame
    const scaleX = 960 / (rect.width || 1);
    const scaleY = 540 / (rect.height || 1);
    const frameX = Math.round(x * scaleX);
    const frameY = Math.round(y * scaleY);

    if ($("#hud-coords")) {
      $("#hud-coords").textContent = `X: ${frameX}, Y: ${frameY}`;
    }

    // Telemetry updates based on current simulated defect
    let thick = "6.39 mm";
    let angle = "-0.3°";
    let cls = "Good";
    let col = "#10b981";

    if (activeDefect === "slump") {
      thick = "8.90 mm";
      angle = "-4.8°";
      cls = "Fluid";
      col = "#00d2ff";
    } else if (activeDefect === "tearing") {
      thick = "4.10 mm";
      angle = "+8.4°";
      cls = "Tearing";
      col = "#ef4444";
    } else if (activeDefect === "dry") {
      thick = "5.10 mm";
      angle = "+1.2°";
      cls = "Dry";
      col = "#f59e0b";
    } else if (activeDefect === "z_drift") {
      thick = "3.40 mm";
      angle = "+12.3°";
      cls = "Z-Drift";
      col = "#c084fc";
    }

    if ($("#hud-thickness")) $("#hud-thickness").textContent = thick;
    if ($("#hud-angle")) $("#hud-angle").textContent = angle;
    if ($("#hud-class")) {
      const hudCls = $("#hud-class");
      hudCls.textContent = cls;
      hudCls.style.color = col;
    }
  });
}

// -------------------------------------------------------------
// Safety & Emergency Stop Controls
// -------------------------------------------------------------
function setupSafetyControls() {
  const btnEstop = $("#btn-quick-estop");
  const btnReset = $("#btn-quick-reset");

  if (btnEstop) {
    btnEstop.addEventListener("click", async () => {
      await api("/api/safety/emergency-stop", "POST", { trigger: "DASHBOARD_E_STOP_CLICK" });
      updateMotorUI(false);
    });
  }

  if (btnReset) {
    btnReset.addEventListener("click", async () => {
      // Call reset API
      const res = await api("/api/safety/reset", "POST");
      updateMotorUI(true);

      // Reset defect button back to Optimal (Good)
      activeDefect = "optimal";
      const group = $("#sim-btn-group");
      if (group) {
        $$(".sim-btn", group).forEach((b) => b.classList.remove("active"));
        const optBtn = $(".sim-btn.opt", group);
        if (optBtn) optBtn.classList.add("active");
      }

      // Re-fetch clean telemetry
      const tel = await api("/api/concrete_telemetry");
      if (tel) updateTelemetryUI(tel);
    });
  }
}

// -------------------------------------------------------------
// Diagnostic Modal & Secondary Features
// -------------------------------------------------------------
function setupDiagnosticModal() {
  const modal = $("#diag-modal");
  const btnOpen = $("#btn-diagnostic");
  const btnClose = $("#btn-close-diag");
  const btnCloseBottom = $("#btn-close-diag-bottom");
  const btnExportPdf = $("#btn-export-pdf");
  const btnLiveStream = $("#btn-live-stream");

  if (btnOpen && modal) btnOpen.onclick = () => modal.classList.remove("hidden");
  if (btnClose && modal) btnClose.onclick = () => modal.classList.add("hidden");
  if (btnCloseBottom && modal) btnCloseBottom.onclick = () => modal.classList.add("hidden");

  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) modal.classList.add("hidden");
    });
  }

  if (btnExportPdf) {
    btnExportPdf.onclick = () => window.print();
  }

  if (btnLiveStream) {
    btnLiveStream.onclick = () => {
      const feed = $("#feed");
      if (feed) feed.src = "/video_feed?t=" + Date.now();
    };
  }

  // Camera connect & Presets
  const btnConnect = $("#btn-connect-cam");
  const btnResetCam = $("#btn-reset-cam");
  const inputUrl = $("#stream-url-input");
  const statusBox = $("#stream-connect-status");

  // Wire preset buttons
  $$(".btn-preset-pill").forEach((btn) => {
    btn.onclick = () => {
      const tgt = btn.getAttribute("data-target");
      if (inputUrl && tgt) {
        inputUrl.value = tgt;
        if (btnConnect) btnConnect.click();
      }
    };
  });

  if (btnConnect && inputUrl) {
    btnConnect.onclick = async () => {
      const url = inputUrl.value.trim();
      if (!url) return;

      btnConnect.disabled = true;
      const originalText = btnConnect.textContent;
      btnConnect.textContent = "Connecting...";

      if (statusBox) {
        statusBox.style.display = "block";
        statusBox.style.background = "rgba(14, 165, 233, 0.15)";
        statusBox.style.border = "1px solid rgba(14, 165, 233, 0.4)";
        statusBox.style.color = "#38bdf8";
        statusBox.textContent = `Connecting to stream "${url}"...`;
      }

      const res = await api("/api/stream/connect", "POST", { url });
      btnConnect.disabled = false;
      btnConnect.textContent = originalText;

      const feed = $("#feed");
      if (feed) feed.src = "/video_feed?t=" + Date.now();

      if (res && res.connected) {
        if (statusBox) {
          statusBox.style.background = "rgba(16, 185, 129, 0.15)";
          statusBox.style.border = "1px solid rgba(16, 185, 129, 0.4)";
          statusBox.style.color = "#34d399";
          const resText = res.frame_size ? `${res.frame_size[0]}x${res.frame_size[1]}` : "";
          statusBox.textContent = `✅ Successfully Connected: ${res.cam_name || url} (${resText} @ ${res.fps} FPS)`;
        }
      } else {
        if (statusBox) {
          statusBox.style.background = "rgba(239, 68, 68, 0.15)";
          statusBox.style.border = "1px solid rgba(239, 68, 68, 0.4)";
          statusBox.style.color = "#f87171";
          statusBox.textContent = `❌ Connection Error: ${res ? res.last_error : "Failed to connect to stream."}`;
        }
      }

      // Sync the subbar status badge and select element
      if (window._syncCameraStatus) {
        await window._syncCameraStatus();
      }
    };
  }

  if (btnResetCam) {
    btnResetCam.onclick = async () => {
      if (inputUrl) inputUrl.value = "sim";
      if (btnConnect) btnConnect.click();
    };
  }
}

// -------------------------------------------------------------
// Live WebSocket Telemetry Loop
// -------------------------------------------------------------
function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${location.host}/ws/live`;

  try {
    ws = new WebSocket(wsUrl);

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.concrete_vision) {
          updateTelemetryUI(data.concrete_vision);
        }
        if (data.safety) {
          updateMotorUI(Boolean(data.safety.machine_running));
          const distEl = $("#diag-radar-dist");
          const radarTag = $("#diag-radar-tag");
          if (distEl && data.safety.distance_cm != null) {
            distEl.textContent = `${Number(data.safety.distance_cm).toFixed(1)} cm`;
          }
          if (radarTag) {
            const breach = Boolean(data.safety.human_detected) || data.safety.interlock_state === "EMERGENCY_STOPPED";
            radarTag.textContent = breach ? "PERIMETER BREACH" : "PERIMETER CLEAR";
            radarTag.className = `metric-tag ${breach ? "out-spec" : "in-spec"}`;
          }
        }
        if (data.sensors) {
          const tempEl = $("#diag-temp");
          const tempTag = $("#diag-temp-tag");
          if (tempEl && data.sensors.temperature != null) {
            const t = Number(data.sensors.temperature);
            tempEl.innerHTML = `${t.toFixed(1)} <small>°C</small>`;
            if (tempTag) {
              const high = t >= 65.0;
              tempTag.textContent = high ? "ELEVATED" : "NOMINAL";
              tempTag.className = `metric-tag ${high ? "out-spec" : "in-spec"}`;
            }
          }
          const vibEl = $("#diag-vib");
          const vibTag = $("#diag-vib-tag");
          if (vibEl && data.sensors.vibration != null) {
            const v = Number(data.sensors.vibration);
            vibEl.innerHTML = `${v.toFixed(2)} <small>m/s²</small>`;
            if (vibTag) {
              const high = v >= 5.0;
              vibTag.textContent = high ? "HIGH VIBRATION" : "STEADY";
              vibTag.className = `metric-tag ${high ? "out-spec" : "in-spec"}`;
            }
          }
        }
      } catch (err) {
        console.error("WS parse error:", err);
      }
    };

    ws.onclose = () => {
      setTimeout(connectWebSocket, 2000);
    };

    ws.onerror = () => {
      if (ws) ws.close();
    };
  } catch (e) {
    console.error("WS connection error:", e);
    setTimeout(connectWebSocket, 3000);
  }
}

// -------------------------------------------------------------
// Camera Source Switcher & Device Detection
// -------------------------------------------------------------
async function setupCameraSourceControls() {
  const select = $("#cam-source-select");
  const badge = $("#cam-badge");
  const badgeText = $("#cam-badge-text");
  const badgeLed = $("#cam-led");
  const feedImg = $("#feed");

  async function syncCameraStatus() {
    const st = await api("/api/stream/status");
    if (!st) return;

    if (badgeText) {
      badgeText.textContent = (st.cam_name || "LIVE CAM").toUpperCase();
    }

    if (badge) {
      badge.className = `cam-badge ${st.url === "sim" ? "sim-mode" : (st.connected ? "" : "offline")}`;
    }

    if (badgeLed) {
      badgeLed.className = `led-dot ${st.connected ? "led-green" : "led-red"}`;
    }

    const info = $("#viewport-info");
    if (info && st.frame_size) {
      info.textContent = `${st.cam_name || "Cam"} | ${st.frame_size[0]}x${st.frame_size[1]} | ${st.fps || 30} FPS`;
    }
  }

  window._syncCameraStatus = syncCameraStatus;

  // Populate available physical cameras
  try {
    const devData = await api("/api/stream/devices");
    if (devData && devData.devices && devData.devices.length > 0 && select) {
      const currentVal = select.value;
      select.innerHTML = "";
      devData.devices.forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.id;
        opt.textContent = d.name;
        select.appendChild(opt);
      });
      // Add Sample Video File option
      const fileOpt = document.createElement("option");
      fileOpt.value = "test_belt.avi";
      fileOpt.textContent = "🎞️ Video: test_belt.avi";
      select.appendChild(fileOpt);

      // Add Custom URL option
      const ipOpt = document.createElement("option");
      ipOpt.value = "http";
      ipOpt.textContent = "🌐 Paste Custom Stream URL...";
      select.appendChild(ipOpt);

      // Restore value or default to 3DCP live feed ("sim")
      const hasCurrent = [...select.options].some((o) => o.value === currentVal);
      if (hasCurrent && currentVal !== "0") {
        select.value = currentVal;
      } else {
        select.value = "sim";
      }
    }
  } catch (err) {
    console.warn("Could not scan devices:", err);
  }

  // Switch camera when user selects option
  if (select) {
    select.addEventListener("change", async () => {
      let val = select.value;
      if (val === "http") {
        const modal = $("#diag-modal");
        if (modal) {
          modal.classList.remove("hidden");
          const input = $("#stream-url-input");
          if (input) {
            input.focus();
            input.select();
          }
          return;
        }
        const url = prompt("Paste Stream URL (e.g. http://192.168.1.10:8080/video or test_belt.avi):", "http://192.168.1.10:8080/video");
        if (!url) {
          select.value = "sim";
          return;
        }
        val = url.trim();
      }

      await api("/api/stream/connect", "POST", { url: val });
      if (feedImg) {
        feedImg.src = "/video_feed?t=" + Date.now();
      }
      setTimeout(syncCameraStatus, 500);
  }

  await syncCameraStatus();
  setInterval(syncCameraStatus, 4000);
}

// -------------------------------------------------------------
// Initialization
// -------------------------------------------------------------
window.addEventListener("DOMContentLoaded", async () => {
  setupCameraSourceControls();
  setupDefectButtons();
  setupOverlayTabs();
  setupHoverTelemetry();
  setupSafetyControls();
  setupDiagnosticModal();

  // Initial fetch of nominal telemetry and sync active UI buttons
  const initialData = await api("/api/concrete_telemetry");
  if (initialData) {
    updateTelemetryUI(initialData);
    if (initialData.active_defect) {
      activeDefect = initialData.active_defect;
      $$("#sim-btn-group .sim-btn").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-defect") === activeDefect);
      });
    }
    if (initialData.overlay_mode) {
      activeOverlay = initialData.overlay_mode;
      $$("#overlay-tabs .ov-btn").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-overlay") === activeOverlay);
      });
    }
  }

  // Default clean state
  updateMotorUI(true);

  // Auto-recover image feed if stream hiccups
  const feedImg = $("#feed");
  if (feedImg) {
    feedImg.onerror = () => {
      console.warn("Feed stream connection dropped, reconnecting...");
      setTimeout(() => {
        feedImg.src = "/video_feed?t=" + Date.now();
      }, 800);
    };
  }

  // Connect live WebSocket stream
  connectWebSocket();
});
