(() => {
  "use strict";

  const VIEW_MODE = document.body.dataset.view || "ai";
  const STEP_METERS = { coarse: 0.06, medium: 0.025, fine: 0.008 };
  const ROT_DEG = { coarse: 20.0, medium: 8.0, fine: 3.0 };

  let latestState = null;
  let frameTick = 0;

  // ---------------- VIEW MODE INITIALIZATION ----------------
  const aiViewport = document.getElementById("ai-viewport");
  const mentorDrawer = document.getElementById("mentor-drawer");
  const evalDashboard = document.getElementById("eval-dashboard");

  if (VIEW_MODE === "eval") {
    aiViewport.classList.add("hidden");
    mentorDrawer.classList.add("hidden");
    evalDashboard.classList.remove("hidden");
    startResearcherEvalLoop();
    return;
  }

  if (VIEW_MODE === "mentor") {
    mentorDrawer.classList.remove("hidden");
    initMentorControls();
  }

  // ---------------- HELPERS (STRICTLY AI-CHANNEL SAFE) ----------------
  function radToDeg(r) {
    return (r * 180.0) / Math.PI;
  }

  function fmtSigned(v, dec) {
    const n = Number(v || 0);
    return (n >= 0 ? "+" : "") + n.toFixed(dec);
  }

  function isHumanControlActive() {
    if (VIEW_MODE !== "mentor" || !latestState) return false;
    return latestState.cockpit_status && latestState.cockpit_status.owner === "human";
  }

  async function postJson(url, payload) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (data && data.state) {
      applyAiState(data.state);
      refreshCameraImages();
    }
    return { status: resp.status, data };
  }

  async function submitCockpitAction(cmd, source, hotkey) {
    const endpoint = isHumanControlActive() ? "/v1/human/action" : "/v1/ai/action";
    const body = Object.assign({}, cmd, {
      source: source || "ui_click",
      hotkey: hotkey || null,
    });
    if (!isHumanControlActive() && latestState && latestState.cockpit_status) {
      body.expected_lease_id = latestState.cockpit_status.lease_id;
    }
    return postJson(endpoint, body);
  }

  function refreshCameraImages() {
    frameTick += 1;
    const t = `${Date.now()}_${frameTick}`;
    document.getElementById("img-head").src = `/v1/ai/camera/head.jpg?t=${t}`;
    const sideImg = document.getElementById("img-side");
    if (sideImg) sideImg.src = `/v1/ai/camera/side.jpg?t=${t}`;
    document.getElementById("img-wrist").src = `/v1/ai/camera/wrist.jpg?t=${t}`;
    document.getElementById("img-roi").src = `/v1/ai/camera/roi.jpg?t=${t}`;
  }

  function applyAiState(state) {
    latestState = state;
    const p = state.proprioception || {};
    const cs = state.cockpit_status || {};
    const exp = state.experience || {};
    const wp = state.watchpoint_roi || {};

    // Header
    document.getElementById("hud-task-name").textContent = (p.task_name || "unknown").toUpperCase();
    document.getElementById("hud-step-count").textContent = String(p.step_count || 0).padStart(3, "0");
    document.getElementById("hud-step-scale").textContent = (cs.step_scale || "medium").toUpperCase();
    document.getElementById("hud-speed-mode").textContent = (cs.speed_mode || "normal").toUpperCase();
    document.getElementById("hud-lease-id").textContent = `#${cs.lease_id || 1}`;

    const badgeEl = document.getElementById("hud-status-badge");
    const badge = cs.status_badge || "READY";
    badgeEl.textContent = badge;
    badgeEl.className = "badge";
    if (badge === "MOVING") badgeEl.classList.add("badge-moving");
    else if (badge === "HUMAN_TAKEOVER") badgeEl.classList.add("badge-human");
    else if (badge === "ESTOP" || badge === "E_STOP") badgeEl.classList.add("badge-estop");

    // Highlight active scale & speed buttons
    document.querySelectorAll(".scale-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.scale === cs.step_scale);
    });
    document.querySelectorAll(".speed-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.speed === cs.speed_mode);
    });

    // Watchpoint ROI overlay (pure pixel space)
    const wpCam = wp.camera || "wrist";
    const wpZoom = Number(wp.zoom || 2.5).toFixed(1);
    document.getElementById("roi-meta-tag").textContent = `${wpCam.toUpperCase()} ${wpZoom}x`;
    const headBox = document.getElementById("roi-box-head");
    const sideBox = document.getElementById("roi-box-side");
    const wristBox = document.getElementById("roi-box-wrist");
    headBox.classList.add("hidden");
    if (sideBox) sideBox.classList.add("hidden");
    wristBox.classList.add("hidden");
    if (Array.isArray(wp.norm_box) && wp.norm_box.length === 4) {
      const targetOverlay = wpCam === "head" ? headBox : (wpCam === "side" && sideBox ? sideBox : wristBox);
      const [u0, v0, u1, v1] = wp.norm_box;
      targetOverlay.style.left = `${u0 * 100}%`;
      targetOverlay.style.top = `${v0 * 100}%`;
      targetOverlay.style.width = `${(u1 - u0) * 100}%`;
      targetOverlay.style.height = `${(v1 - v0) * 100}%`;
      targetOverlay.classList.remove("hidden");
    }

    // Reference Alert / Mandatory Mentor Rules (active ExperienceCard + steps + recent human demo)
    const cards = exp.cards || [];
    const primary = cards.length > 0 ? cards[0] : null;
    const precImg = document.getElementById("img-precursor");
    const precPh = document.getElementById("precursor-placeholder");
    const stepsList = document.getElementById("alert-steps-list");
    const recStrip = document.getElementById("alert-rec-strip");
    const secRule = document.getElementById("alert-secondary-rule");
    if (primary) {
      const spdTag = (primary.recommended_speed || "slow").toUpperCase();
      const sclTag = (primary.recommended_step_scale || "fine").toUpperCase();
      const isFailAvoid = Boolean(primary.is_failure_avoidance || String(primary.condition_tag || "").startsWith("failure_avoidance"));
      const xferTag = primary.transferred_from ? ` · TRANSFER ← ${primary.transferred_from}` : "";
      const avoidBadge = isFailAvoid ? "⚠ AVOID · " : "";
      document.getElementById("alert-card-id").textContent = `${avoidBadge}${primary.card_id.slice(-8)}${xferTag}`;
      if (recStrip) {
        const macrosList = state.macros || [];
        const matchedMacro = macrosList.find((m) => m.macro_id === primary.unlocked_macro_id && m.unlocked);
        const macroPart = matchedMacro
          ? ` · MACRO: ${matchedMacro.hotkey} (${matchedMacro.short_label})`
          : "";
        const curTask = (p.task_name || primary.task_name || "").toLowerCase();
        const condTag = String(primary.condition_tag || "").toLowerCase();
        let gripPart = "";
        if (condTag.includes("crush")) {
          gripPart = " · AVOID: EXCESS FORCE (NO FIRM!)";
        } else if (condTag.includes("slip")) {
          gripPart = " · FIX: INCREASE GRIP FORCE (+TIGHTEN)";
        } else if (/(fragile|cylinder|flask|glass)/.test(curTask)) {
          gripPart = " · GRIP: PROGRESSIVE MID-FORCE";
        } else if (/(box|mallet|saucepan|pot|hammer)/.test(curTask)) {
          gripPart = " · GRIP: FIRM(F)";
        }
        const xferPrefix = primary.transferred_from ? `[TRANSFER←${primary.transferred_from}] ` : "";
        const avoidPrefix = isFailAvoid ? "[FAIL AVOIDANCE] " : "";
        recStrip.textContent = `${avoidPrefix}${xferPrefix}REQ: SPEED=${spdTag} · STEP=${sclTag}${gripPart}${macroPart}`;
        recStrip.classList.toggle("rec-fail-avoid", isFailAvoid);
        recStrip.classList.remove("hidden");
      }
      document.getElementById("alert-normal-cue").textContent = primary.visual_precursor.normal_cue;
      document.getElementById("alert-precursor-cue").textContent = primary.visual_precursor.precursor_cue;
      let summaryText = primary.principle_summary || "";
      if (primary.source_hint && !summaryText.includes(primary.source_hint)) {
        summaryText = `【指导】${primary.source_hint}｜${summaryText}`;
      }
      document.getElementById("alert-principle-box").textContent = summaryText;
      if (primary.visual_precursor.pair_image_path) {
        precImg.src = `/v1/vault/${primary.visual_precursor.pair_image_path}`;
        precImg.classList.remove("hidden");
        precPh.classList.add("hidden");
      }
      const cSteps = primary.corrective_steps || [];
      if (stepsList && cSteps.length > 0) {
        stepsList.innerHTML = "";
        cSteps.slice(0, 3).forEach((s, idx) => {
          const li = document.createElement("li");
          li.textContent = `${idx + 1}. ${s}`;
          stepsList.appendChild(li);
        });
        stepsList.classList.remove("hidden");
      } else if (stepsList) {
        stepsList.classList.add("hidden");
      }
      if (secRule) {
        if (cards.length > 1) {
          const second = cards[1];
          const secPrefix = second.is_failure_avoidance ? "⚠ ALSO AVOID: " : "+ RULE 2: ";
          secRule.textContent = `${secPrefix}${second.principle_summary || ""}`;
          secRule.classList.remove("hidden");
        } else {
          secRule.classList.add("hidden");
        }
      }
    } else {
      document.getElementById("alert-card-id").textContent = "COLD START (0 CARDS)";
      document.getElementById("alert-normal-cue").textContent = "No active ExperienceCard retrieved yet.";
      document.getElementById("alert-precursor-cue").textContent = "Observe HEAD & WRIST pure RGB carefully.";
      document.getElementById("alert-principle-box").textContent = "Waiting for distilled qualitative visual-action principles.";
      precImg.classList.add("hidden");
      precPh.classList.remove("hidden");
      if (stepsList) stepsList.classList.add("hidden");
      if (recStrip) {
        recStrip.classList.remove("rec-fail-avoid");
        recStrip.classList.add("hidden");
      }
      if (secRule) secRule.classList.add("hidden");
    }

    const hintBanner = document.getElementById("active-hint-banner");
    if (exp.active_human_hint) {
      document.getElementById("active-hint-text").textContent = exp.active_human_hint;
      hintBanner.classList.remove("hidden");
    } else {
      hintBanner.classList.add("hidden");
    }

    const demoBanner = document.getElementById("human-demo-banner");
    const demoSteps = exp.recent_human_demo || [];
    if (demoBanner && demoSteps.length > 0) {
      document.getElementById("human-demo-text").textContent = demoSteps.join(" -> ");
      demoBanner.classList.remove("hidden");
    } else if (demoBanner) {
      demoBanner.classList.add("hidden");
    }

    // Strictly real-robot proprioception (ee_pose in m & deg, gripper dict)
    const ee = p.ee_pose || { x: 0, y: 0, z: 0, roll: 0, pitch: 0, yaw: 0 };
    document.getElementById("fk-xyz").textContent =
      `X ${fmtSigned(ee.x, 3)}  Y ${fmtSigned(ee.y, 3)}  Z ${fmtSigned(ee.z, 3)}`;
    document.getElementById("fk-rpy").textContent =
      `R ${fmtSigned(ee.roll, 1)}  P ${fmtSigned(ee.pitch, 1)}  Y ${fmtSigned(ee.yaw, 1)}`;
    const grip = p.gripper || { width_mm: 0, load_ratio: 0 };
    document.getElementById("gripper-width").textContent = `${Number(grip.width_mm || 0).toFixed(1)} mm`;
    const loadPct = Math.round(Math.max(0, Math.min(1, Number(grip.load_ratio || 0))) * 100);
    const fillEl = document.getElementById("gripper-load-fill");
    fillEl.style.width = `${loadPct}%`;
    fillEl.style.background = loadPct < 60 ? "#22c55e" : loadPct < 85 ? "#f59e0b" : "#ef4444";
    document.getElementById("gripper-load-pct").textContent = `${loadPct}%`;
    const rec = p.last_receipt;
    document.getElementById("last-receipt").textContent =
      typeof rec === "string"
        ? rec
        : rec
        ? `${rec.status || "OK"} ${rec.cmd_type || ""} ${rec.message || ""}`.trim()
        : "READY";

    // Dynamic L-C Closed-Loop Macros
    const macros = state.macros || [];
    const unlockedCount = macros.filter((m) => m.unlocked).length;
    document.getElementById("macro-unlocked-count").textContent = String(unlockedCount);
    const grid = document.getElementById("macro-grid");
    grid.innerHTML = "";
    macros.forEach((m) => {
      const btn = document.createElement("button");
      btn.className = "act-btn btn-mini" + (m.unlocked ? " macro-unlocked" : "");
      btn.disabled = !m.unlocked;
      btn.title = m.description;
      btn.innerHTML = `<span>${m.unlocked ? m.short_label : "[LOCK] " + m.short_label}</span><kbd>${m.hotkey}</kbd>`;
      btn.addEventListener("click", () => {
        submitCockpitAction({ type: "run_macro", macro_id: m.macro_id }, "ui_click", m.hotkey);
      });
      grid.appendChild(btn);
    });

    if (VIEW_MODE === "mentor") {
      document.getElementById("mentor-owner-label").textContent = cs.owner || "idle";
    }
  }

  // ---------------- COCKPIT BUTTON & HOTKEY BINDINGS ----------------
  document.querySelectorAll("[data-act='move']").forEach((btn) => {
    btn.addEventListener("click", () => {
      const scale = (latestState && latestState.cockpit_status && latestState.cockpit_status.step_scale) || "medium";
      const step = STEP_METERS[scale] || 0.025;
      const axis = btn.dataset.axis;
      const dir = Number(btn.dataset.dir);
      const cmd = { type: "move_delta", dx: 0, dy: 0, dz: 0 };
      cmd["d" + axis] = Number((step * dir).toFixed(4));
      submitCockpitAction(cmd, "ui_click", btn.querySelector("kbd").textContent);
    });
  });

  document.querySelectorAll("[data-act='rot']").forEach((btn) => {
    btn.addEventListener("click", () => {
      const scale = (latestState && latestState.cockpit_status && latestState.cockpit_status.step_scale) || "medium";
      const step = ROT_DEG[scale] || 8.0;
      const axis = btn.dataset.axis;
      const dir = Number(btn.dataset.dir);
      const cmd = { cmd_type: "rotate_delta", droll: 0, dpitch: 0, dyaw: 0 };
      cmd["d" + axis] = Number((step * dir).toFixed(2));
      submitCockpitAction(cmd, "ui_click", btn.querySelector("kbd").textContent);
    });
  });

  document.querySelectorAll(".scale-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      submitCockpitAction({ type: "set_step_scale", scale: btn.dataset.scale }, "ui_click", btn.querySelector("kbd").textContent);
    });
  });

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      submitCockpitAction({ type: "set_speed", speed_mode: btn.dataset.speed }, "ui_click", null);
    });
  });

  document.querySelectorAll("[data-gripper]").forEach((btn) => {
    btn.addEventListener("click", () => {
      submitCockpitAction({ type: "gripper", mode: btn.dataset.gripper }, "ui_click", btn.querySelector("kbd").textContent);
    });
  });

  document.querySelectorAll("[data-flow]").forEach((btn) => {
    btn.addEventListener("click", () => {
      submitCockpitAction({ type: btn.dataset.flow }, "ui_click", btn.querySelector("kbd").textContent);
    });
  });

  document.getElementById("btn-send-json").addEventListener("click", () => {
    const raw = document.getElementById("direct-json-input").value.trim();
    try {
      const parsed = JSON.parse(raw);
      submitCockpitAction(parsed, "direct_json_box", null);
    } catch (e) {
      alert("Invalid JSON: " + e.message);
    }
  });

  // Keyboard hotkeys (active for Mode A browser Skydive AND M3 human keyboard teleop)
  window.addEventListener("keydown", (ev) => {
    const tag = (ev.target && ev.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

    const k = ev.key.toLowerCase();
    const kUpper = ev.key.toUpperCase();
    const scale = (latestState && latestState.cockpit_status && latestState.cockpit_status.step_scale) || "medium";
    const step = STEP_METERS[scale] || 0.025;
    const rstep = ROT_DEG[scale] || 8.0;

    if (["F1", "F2", "F3", "F4", "F5"].includes(kUpper)) {
      ev.preventDefault();
      const macros = (latestState && latestState.macros) || [];
      const match = macros.find((m) => String(m.hotkey || "").toUpperCase() === kUpper && m.unlocked);
      if (match) {
        return submitCockpitAction({ cmd_type: "run_macro", macro_id: match.macro_id }, "hotkey", kUpper);
      }
      return;
    }

    if (k === "1") return submitCockpitAction({ type: "set_step_scale", scale: "coarse" }, "hotkey", "1");
    if (k === "2") return submitCockpitAction({ type: "set_step_scale", scale: "medium" }, "hotkey", "2");
    if (k === "3") return submitCockpitAction({ type: "set_step_scale", scale: "fine" }, "hotkey", "3");
    if (k === "o") return submitCockpitAction({ type: "gripper", mode: "open" }, "hotkey", "O");
    if (k === "g") return submitCockpitAction({ type: "gripper", mode: "soft_close" }, "hotkey", "G");
    if (k === "f") return submitCockpitAction({ type: "gripper", mode: "firm_close" }, "hotkey", "F");
    if (ev.key === "[") return submitCockpitAction({ type: "gripper", mode: "loosen" }, "hotkey", "[");
    if (ev.key === "]") return submitCockpitAction({ type: "gripper", mode: "tighten" }, "hotkey", "]");
    if (ev.code === "Space") {
      ev.preventDefault();
      return submitCockpitAction({ type: "wait_observe", duration_sec: 0.35 }, "hotkey", "Space");
    }
    if (ev.key === "Enter") return submitCockpitAction({ type: "task_done" }, "hotkey", "Enter");
    if (ev.key === "Backspace") {
      ev.preventDefault();
      return submitCockpitAction({ type: "task_fail" }, "hotkey", "Backspace");
    }
    if (ev.key === "Escape") return submitCockpitAction({ type: "cancel_stop" }, "hotkey", "Esc");

    if (["w", "s", "a", "d", "q", "e"].includes(k)) {
      ev.preventDefault();
      if (ev.shiftKey) {
        const rotMap = { w: ["dpitch", 1], s: ["dpitch", -1], a: ["droll", 1], d: ["droll", -1], q: ["dyaw", 1], e: ["dyaw", -1] };
        const [field, sign] = rotMap[k];
        const cmd = { type: "rotate_delta", droll: 0, dpitch: 0, dyaw: 0 };
        cmd[field] = Number((rstep * sign).toFixed(4));
        return submitCockpitAction(cmd, "hotkey", `Shift+${k.toUpperCase()}`);
      } else {
        const movMap = { w: ["dx", 1], s: ["dx", -1], a: ["dy", 1], d: ["dy", -1], q: ["dz", 1], e: ["dz", -1] };
        const [field, sign] = movMap[k];
        const cmd = { type: "move_delta", dx: 0, dy: 0, dz: 0 };
        cmd[field] = Number((step * sign).toFixed(4));
        return submitCockpitAction(cmd, "hotkey", k.toUpperCase());
      }
    }
  });

  // ---------------- LIVE SYNC (AI CHANNEL ONLY) ----------------
  async function pollAiState() {
    try {
      const resp = await fetch("/v1/ai/state");
      if (resp.ok) {
        applyAiState(await resp.json());
        refreshCameraImages();
      }
    } catch (_) {}
  }

  function startAiWebSocket() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/ai`);
    ws.onmessage = (ev) => {
      try {
        applyAiState(JSON.parse(ev.data));
      } catch (_) {}
    };
    ws.onclose = () => setTimeout(startAiWebSocket, 1500);
  }

  pollAiState();
  startAiWebSocket();
  setInterval(refreshCameraImages, 650);

  // ---------------- HUMAN MENTOR CONSOLE (ONLY INITIALIZED ON /mentor) ----------------
  function initMentorControls() {
    async function refreshMentorExperience() {
      try {
        const [dagResp, hilResp] = await Promise.all([
          fetch("/v1/experience/cards"),
          fetch("/v1/experience/hil_stats"),
        ]);
        if (hilResp.ok) {
          const hil = await hilResp.json();
          document.getElementById("mentor-hil-stats").textContent =
            `D_demo: ${hil.d_demo_size}  |  D_RL: ${hil.d_rl_size}  |  Human Ratio: ${(hil.human_ratio * 100).toFixed(1)}%`;
        }
        if (dagResp.ok) {
          const dag = await dagResp.json();
          const tree = document.getElementById("mentor-dag-tree");
          tree.innerHTML = "";
          const cardsList = dag.cards || [];
          if (cardsList.length === 0) {
            const emptyDiv = document.createElement("div");
            emptyDiv.className = "dag-empty";
            emptyDiv.textContent = "No compiled ExperienceCards yet (cold start).";
            tree.appendChild(emptyDiv);
          }
          cardsList.forEach((c) => {
            const div = document.createElement("div");
            div.className = `dag-item ${c.status}`;

            const hdr = document.createElement("div");
            hdr.className = "dag-item-hdr";
            const titleEl = document.createElement("span");
            const isFail = String(c.intent_scope.condition_tag || "").startsWith("failure_avoidance");
            const strong = document.createElement("strong");
            strong.textContent = (isFail ? "⚠ AVOID · " : "") + c.card_id;
            if (isFail) strong.style.color = "#fca5a5";
            titleEl.appendChild(strong);
            titleEl.appendChild(
              document.createTextNode(` [${c.intent_scope.task_name} · ${c.status}] (${c.intent_scope.condition_tag})`)
            );
            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "btn-del-card";
            delBtn.dataset.delCard = c.card_id;
            delBtn.textContent = "Delete";
            hdr.appendChild(titleEl);
            hdr.appendChild(delBtn);
            div.appendChild(hdr);

            const bodyEl = document.createElement("div");
            let summaryText = c.action_principle.summary || "";
            if (c.source_hint && !summaryText.includes(c.source_hint)) {
              summaryText = `【指导】${c.source_hint}｜${summaryText}`;
            }
            bodyEl.textContent = summaryText;
            div.appendChild(bodyEl);

            const metaEl = document.createElement("div");
            metaEl.style.color = "#94a3b8";
            metaEl.textContent = `hits:${c.hit_count} repeats:${c.repeat_intervention_count} macro:${c.action_principle.unlocked_macro_id || "-"}`;
            div.appendChild(metaEl);

            tree.appendChild(div);
          });
          const logEl = document.getElementById("mentor-int-log");
          logEl.innerHTML = "";
          (dag.interventions || []).slice(0, 12).forEach((it) => {
            const div = document.createElement("div");
            div.className = "dag-item";
            div.textContent = `[${it.level}] ${it.task_name} (${it.outcome_verified ? "VERIFIED" : "UNVERIFIED"}): ${it.hint_text || "-"}`;
            logEl.appendChild(div);
          });
        }
      } catch (_) {}
    }

    document.querySelectorAll(".lvl-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        const res = await postJson("/v1/human/mode", { level: b.dataset.lvl });
        if (res.data && res.data.lease) {
          document.getElementById("mentor-level-label").textContent = res.data.lease.human_level;
          document.querySelectorAll(".lvl-btn").forEach((x) => x.classList.toggle("active", x.dataset.lvl === res.data.lease.human_level));
        }
      });
    });

    function showCompileFeedback(compiled, fallbackOkMsg) {
      const box = document.getElementById("mentor-compile-status");
      if (!box) return;
      box.classList.remove("hidden", "status-ok", "status-err");
      if (compiled) {
        if (compiled.accepted) {
          box.classList.add("status-ok");
          const macroTxt = compiled.unlocked_macro_id ? ` | Unlocked Macro: ${compiled.unlocked_macro_id}` : "";
          box.textContent = `✓ Compiled ${compiled.card_id} (${compiled.store_action})${macroTxt}`;
        } else {
          box.classList.add("status-err");
          box.textContent = `✗ NOT Compiled: ${compiled.reason || "Rejected"}`;
        }
      } else if (fallbackOkMsg) {
        box.classList.add("status-ok");
        box.textContent = fallbackOkMsg;
      }
    }

    document.getElementById("btn-m1-inject").addEventListener("click", async () => {
      const text = document.getElementById("m1-hint-input").value.trim();
      if (!text) return;
      await postJson("/v1/human/hint", { hint_text: text, compile_now: false });
      showCompileFeedback(null, `✓ Live M1 Hint injected onto /ai: "${text.slice(0, 48)}"`);
      refreshMentorExperience();
    });

    document.getElementById("btn-m1-compile").addEventListener("click", async () => {
      const text = document.getElementById("m1-hint-input").value.trim();
      if (!text) return;
      const res = await postJson("/v1/human/hint", { hint_text: text, compile_now: true, outcome_verified: true });
      showCompileFeedback(res.data && res.data.compiled, null);
      refreshMentorExperience();
    });

    const clearHintBtn = document.getElementById("btn-m1-clear");
    if (clearHintBtn) {
      clearHintBtn.addEventListener("click", async () => {
        document.getElementById("m1-hint-input").value = "";
        await postJson("/v1/human/hint", { hint_text: "", compile_now: false });
        showCompileFeedback(null, "✓ Live M1 Hint cleared.");
        refreshMentorExperience();
      });
    }

    const recordFailBtn = document.getElementById("btn-record-task-fail");
    if (recordFailBtn) {
      recordFailBtn.addEventListener("click", async () => {
        const failInput = document.getElementById("fail-reason-input");
        const text = failInput ? failInput.value.trim() : "";
        const res = await postJson("/v1/human/task_fail", { reason: text, camera: "wrist" });
        if (failInput && res.data && res.data.compiled && res.data.compiled.accepted) {
          failInput.value = "";
        }
        showCompileFeedback(res.data && res.data.compiled, null);
        refreshMentorExperience();
      });
    }

    document.getElementById("btn-m2-takeover").addEventListener("click", async () => {
      await postJson("/v1/human/takeover", { level: "M2" });
      document.getElementById("mentor-level-label").textContent = "M2";
    });

    document.getElementById("btn-m3-teleop").addEventListener("click", async () => {
      await postJson("/v1/human/takeover", { level: "M3" });
      await postJson("/v1/human/action", { type: "set_step_scale", scale: "fine" });
      document.getElementById("mentor-level-label").textContent = "M3";
    });

    document.getElementById("btn-human-release").addEventListener("click", async () => {
      await postJson("/v1/human/release", { compile_experience: false });
      document.getElementById("mentor-level-label").textContent = "M0";
      showCompileFeedback(null, "✓ Released control to AI (without compiling card).");
      refreshMentorExperience();
    });

    document.getElementById("btn-human-release-compile").addEventListener("click", async () => {
      const text = document.getElementById("m1-hint-input").value.trim();
      const res = await postJson("/v1/human/release", { compile_experience: true, hint_text: text, outcome_verified: true });
      document.getElementById("mentor-level-label").textContent = "M0";
      showCompileFeedback(res.data && res.data.compiled, null);
      refreshMentorExperience();
    });

    const copyBtn = document.getElementById("btn-copy-skydive-prompt");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        const ta = document.getElementById("skydive-opening-prompt");
        const statusEl = document.getElementById("copy-prompt-status");
        try {
          await navigator.clipboard.writeText(ta.value);
          if (statusEl) statusEl.textContent = "Copied!";
        } catch (_) {
          ta.select();
          document.execCommand("copy");
          if (statusEl) statusEl.textContent = "Selected/Copied!";
        }
      });
    }

    document.getElementById("btn-m4-estop").addEventListener("click", async () => {
      await postJson("/v1/human/estop", { rollback: false });
      document.getElementById("mentor-level-label").textContent = "M4";
    });

    document.getElementById("btn-m4-rollback").addEventListener("click", async () => {
      await postJson("/v1/human/estop", { rollback: true });
      document.getElementById("mentor-level-label").textContent = "M4";
    });

    document.getElementById("btn-m4-clear").addEventListener("click", async () => {
      await postJson("/v1/human/clear_estop", {});
      document.getElementById("mentor-level-label").textContent = "M0";
    });

    document.getElementById("btn-reset-task").addEventListener("click", async () => {
      await postJson("/v1/human/reset", {
        task_name: document.getElementById("sel-task").value,
        variant: document.getElementById("inp-variant").value.trim() || "standard",
        seed: Number(document.getElementById("inp-seed").value || 0),
      });
      refreshMentorExperience();
    });

    const PRESET_ZOOMS = {
      wrist_finger_contact: 1.35,
      wrist_rim_top: 1.6,
      side_work_zone: 1.8,
      head_work_zone: 1.9,
    };
    document.querySelectorAll(".wp-preset").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await postJson("/v1/human/watchpoint", {
          camera: btn.dataset.cam,
          region_preset: btn.dataset.preset,
          zoom: PRESET_ZOOMS[btn.dataset.preset] || 2.0,
        });
      });
    });

    document.getElementById("btn-wp-clear").addEventListener("click", async () => {
      await postJson("/v1/human/watchpoint", { clear: true });
    });

    // Click on HEAD or WRIST camera preview in /mentor to point pure-RGB Watchpoint ROI
    document.querySelectorAll(".cam-frame-wrap").forEach((wrap) => {
      wrap.style.cursor = "crosshair";
      wrap.addEventListener("click", async (ev) => {
        const rect = wrap.getBoundingClientRect();
        const u = Math.max(0.15, Math.min(0.85, (ev.clientX - rect.left) / rect.width));
        const v = Math.max(0.15, Math.min(0.85, (ev.clientY - rect.top) / rect.height));
        const half = 0.18;
        await postJson("/v1/human/watchpoint", {
          camera: wrap.dataset.cam,
          norm_box: [
            Number(Math.max(0, u - half).toFixed(4)),
            Number(Math.max(0, v - half).toFixed(4)),
            Number(Math.min(1, u + half).toFixed(4)),
            Number(Math.min(1, v + half).toFixed(4)),
          ],
          zoom: 2.8,
        });
      });
    });

    function showDagStatus(ok, message) {
      const box = document.getElementById("mentor-dag-status");
      if (!box) return;
      box.classList.remove("hidden", "status-ok", "status-err");
      box.classList.add(ok ? "status-ok" : "status-err");
      box.textContent = message;
    }

    const dagTreeEl = document.getElementById("mentor-dag-tree");
    if (dagTreeEl) {
      dagTreeEl.addEventListener("click", async (ev) => {
        const btn = ev.target && ev.target.closest ? ev.target.closest("[data-del-card]") : null;
        if (!btn) return;
        const cardId = btn.dataset.delCard;
        if (!cardId) return;
        btn.disabled = true;
        try {
          const resp = await fetch(`/v1/human/experience/cards/${encodeURIComponent(cardId)}`, { method: "DELETE" });
          const data = await resp.json();
          if (resp.ok) {
            if (data && data.state) {
              applyAiState(data.state);
              refreshCameraImages();
            }
            showDagStatus(true, `✓ Deleted ${cardId} (SQLite + JSON + embeddings synced).`);
            refreshMentorExperience();
          } else {
            showDagStatus(false, `✗ Failed to delete ${cardId}: ${(data && data.detail) || resp.status}`);
          }
        } catch (err) {
          showDagStatus(false, `✗ Delete error: ${err.message}`);
        }
      });
    }

    const clearTaskBtn = document.getElementById("btn-clear-task-cards");
    if (clearTaskBtn) {
      clearTaskBtn.addEventListener("click", async () => {
        const curTask =
          (latestState && latestState.proprioception && latestState.proprioception.task_name) ||
          document.getElementById("sel-task").value;
        const res = await postJson("/v1/human/experience/clear", {
          task_name: curTask,
          clear_hint: true,
          clear_interventions: false,
        });
        const cnt = (res.data && res.data.result && res.data.result.deleted_count) || 0;
        showDagStatus(true, `✓ Cleared ${cnt} card(s) for task "${curTask}" (HIL buffer preserved).`);
        refreshMentorExperience();
      });
    }

    const clearAllBtn = document.getElementById("btn-clear-all-cards");
    if (clearAllBtn) {
      clearAllBtn.addEventListener("click", async () => {
        if (!window.confirm("Clear ALL ExperienceCards across all tasks? (HIL replay buffer will be preserved)")) {
          return;
        }
        const res = await postJson("/v1/human/experience/clear", {
          task_name: null,
          clear_hint: true,
          clear_interventions: false,
        });
        const cnt = (res.data && res.data.result && res.data.result.deleted_count) || 0;
        showDagStatus(true, `✓ Cleared all ${cnt} ExperienceCard(s) across all tasks.`);
        refreshMentorExperience();
      });
    }

    refreshMentorExperience();
    setInterval(refreshMentorExperience, 2500);
  }

  // ---------------- RESEARCHER-ONLY /eval LOOP ----------------
  function startResearcherEvalLoop() {
    async function pollEval() {
      try {
        const resp = await fetch("/v1/eval/metrics");
        if (!resp.ok) return;
        const d = await resp.json();
        document.getElementById("eval-hidden-json").textContent = JSON.stringify(d.hidden_eval_metrics, null, 2);
        document.getElementById("eval-hil-json").textContent = JSON.stringify(d.hil_buffer_stats, null, 2);
        document.getElementById("eval-dag-json").textContent = JSON.stringify(d.experience_dag, null, 2);
        document.getElementById("eval-log-json").textContent = JSON.stringify(d.recent_interactions, null, 2);
      } catch (_) {}
    }
    pollEval();
    setInterval(pollEval, 1000);
  }
})();
