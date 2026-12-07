let currentSourceId = "cam_main";
let soundEnabled = true;

function playBeep() {
  if (!soundEnabled) return;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = 880;
    gain.gain.value = 0.15;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    setTimeout(() => { osc.stop(); ctx.close(); }, 220);
  } catch (_) {}
}

function showToast(text) {
  const el = document.getElementById("toast");
  el.textContent = text;
  el.classList.remove("hidden");
  setTimeout(() => el.classList.add("hidden"), 4500);
}

function renderIncidents(items) {
  const list = document.getElementById("incident-list");
  document.getElementById("incident-count").textContent = `${items.length} recorded`;
  list.innerHTML = "";
  for (const inc of items) {
    const card = document.createElement("div");
    card.className = `inc-card ${inc.severity_label || "medium"}`;
    const verTxt = inc.verified === null ? "unverified" : (inc.verified ? "verified" : "rejected");
    const hrTag = inc.hit_and_run ? " | HIT & RUN" : "";
    const plateList = (inc.plates && inc.plates.length)
      ? inc.plates.map(p => `${p.class_name}: ${p.plate_text}`).join(", ")
      : "plate not readable";
    card.innerHTML = `
      <div class="inc-top">
        <span>#${inc.event_id} ${inc.accident_type}${hrTag}</span>
        <span>${(inc.severity_label || "").toUpperCase()} (${inc.severity_score})</span>
      </div>
      <div class="inc-sub">
        ${inc.source_name} &bull; ${new Date(inc.created_utc).toLocaleTimeString()} &bull; ${verTxt}
      </div>
      <div class="inc-sub">
        <strong>Plates:</strong> ${plateList}
      </div>
    `;
    card.onclick = () => openModal(inc.event_id);
    list.appendChild(card);
  }
}

async function refreshIncidentsAndStats() {
  const [incRes, statRes] = await Promise.all([
    fetch("/api/incidents"),
    fetch("/api/stats"),
  ]);
  if (incRes.ok) {
    const data = await incRes.json();
    renderIncidents(data.incidents || []);
  }
  if (statRes.ok) {
    const st = await statRes.json();
    document.getElementById("stat-total").textContent = st.total_incidents ?? 0;
    document.getElementById("stat-high").textContent = st.by_severity?.high ?? 0;
    document.getElementById("stat-nearmiss").textContent = st.total_near_misses ?? 0;
  }
}

async function openModal(eventId) {
  const res = await fetch(`/api/incidents/${eventId}`);
  if (!res.ok) return;
  const inc = await res.json();

  document.getElementById("modal-title").textContent = `Incident #${inc.event_id} — ${inc.accident_type}`;
  const verTxt = inc.verified === null ? "Unverified (no classifier)" : (inc.verified ? `Verified (${inc.verifier_prob})` : "Unverified");
  const platesTxt = (inc.plates && inc.plates.length)
    ? inc.plates.map(p => `#${p.track_id} ${p.class_name} (${p.color}): <strong>${p.plate_text}</strong>`).join(" | ")
    : "N/A";
  const plateThumbs = (inc.plates && inc.plates.length)
    ? inc.plates.filter(p => p.crop_path).map(p => {
        const fn = p.crop_path.split(/[\\/]/).pop();
        return `<div style="display:inline-block;margin:6px 8px 0 0;text-align:center;">
          <img src="/media/snapshots/${fn}" style="height:82px;border-radius:6px;border:1px solid #30363d;" /><br/>
          <span style="font-size:0.75rem;color:#8b949e;">#${p.track_id} ${p.class_name}: <strong>${p.plate_text}</strong></span>
        </div>`;
      }).join("")
    : "";
  document.getElementById("modal-meta").innerHTML = `
    <strong>Camera:</strong> ${inc.source_name} (${inc.location})<br/>
    <strong>Time:</strong> ${inc.created_utc}<br/>
    <strong>Severity:</strong> ${inc.severity_label.toUpperCase()} (${inc.severity_score}/100) &bull;
    <strong>Verification:</strong> ${verTxt}<br/>
    <strong>Tracks:</strong> ${inc.class_names.join(", ")} (IDs: ${inc.track_ids.join(", ")})<br/>
    <strong>Number Plates:</strong> ${platesTxt}
    ${plateThumbs ? `<div>${plateThumbs}</div>` : ""}
  `;

  const video = document.getElementById("modal-video");
  const snap = document.getElementById("modal-snap");
  if (inc.clip_path) {
    const fname = inc.clip_path.split(/[\\/]/).pop();
    video.src = `/media/clips/${fname}`;
    video.classList.remove("hidden");
    snap.classList.add("hidden");
  } else {
    video.classList.add("hidden");
    if (inc.snapshot_path) {
      const sname = inc.snapshot_path.split(/[\\/]/).pop();
      snap.src = `/media/snapshots/${sname}`;
      snap.classList.remove("hidden");
    }
  }

  const actions = document.getElementById("modal-actions");
  actions.innerHTML = `<a class="btn" href="/api/incidents/${inc.event_id}/report" target="_blank">View Report</a>`;
  document.getElementById("modal").classList.remove("hidden");
}

function updateSourceMetrics(sources) {
  if (!sources || !sources.length) return;
  const s = sources[0];
  currentSourceId = s.id;
  document.getElementById("m-source").textContent = s.name || s.id;
  document.getElementById("m-fps").textContent = (s.fps ?? 0).toFixed(1);
  document.getElementById("m-lat").textContent = `${(s.latency_ms ?? 0).toFixed(1)} ms`;
  document.getElementById("m-tracks").textContent = s.tracks ?? 0;

  const badge = document.getElementById("conn-badge");
  const dot = document.getElementById("conn-dot");
  badge.textContent = (s.state || "unknown").toUpperCase();
  dot.className = "dot " + (s.state === "connected" ? "ok" : (s.state === "reconnecting" ? "" : "err"));
  document.getElementById("btn-debug").textContent = `Debug Overlay: ${s.debug_mode ? "ON" : "OFF"}`;
}

function connectSSE() {
  const es = new EventSource("/api/events/stream");
  es.addEventListener("metrics", (e) => {
    const data = JSON.parse(e.data);
    updateSourceMetrics(data.sources);
  });
  es.addEventListener("incident_confirmed", (e) => {
    const inc = JSON.parse(e.data);
    playBeep();
    showToast(`ACCIDENT DETECTED: #${inc.event_id} (${inc.accident_type})`);
    refreshIncidentsAndStats();
  });
  es.addEventListener("clip_ready", () => refreshIncidentsAndStats());
  es.addEventListener("hit_and_run", () => refreshIncidentsAndStats());
}

document.getElementById("btn-debug").onclick = async () => {
  const res = await fetch(`/api/sources/${currentSourceId}/toggle-debug`, { method: "POST" });
  if (res.ok) {
    const data = await res.json();
    document.getElementById("btn-debug").textContent = `Debug Overlay: ${data.debug_mode ? "ON" : "OFF"}`;
  }
};

document.getElementById("btn-heatmap").onclick = async () => {
  const res = await fetch(`/api/sources/${currentSourceId}/toggle-heatmap`, { method: "POST" });
  if (res.ok) {
    const data = await res.json();
    document.getElementById("btn-heatmap").textContent = `Risk Heatmap: ${data.show_heatmap ? "ON" : "OFF"}`;
  }
};

document.getElementById("btn-sound").onclick = () => {
  soundEnabled = !soundEnabled;
  document.getElementById("btn-sound").textContent = `Alert Chime: ${soundEnabled ? "ON" : "OFF"}`;
};

document.getElementById("modal-close").onclick = () => {
  const video = document.getElementById("modal-video");
  video.pause();
  document.getElementById("modal").classList.add("hidden");
};

async function loadVideoList() {
  const res = await fetch("/api/videos");
  if (!res.ok) return;
  const data = await res.json();
  const sel = document.getElementById("video-select");
  sel.innerHTML = "";
  for (const v of data.videos || []) {
    const opt = document.createElement("option");
    opt.value = JSON.stringify(v);
    opt.textContent = v.label;
    sel.appendChild(opt);
  }
}

document.getElementById("btn-switch").onclick = async () => {
  const sel = document.getElementById("video-select");
  if (!sel.value) return;
  const v = JSON.parse(sel.value);
  await fetch(`/api/sources/${currentSourceId}/switch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ uri: v.uri, mode: v.mode, loop: v.loop }),
  });
};

document.getElementById("btn-clear").onclick = async () => {
  await fetch("/api/incidents", { method: "DELETE" });
  refreshIncidentsAndStats();
};

loadVideoList();
refreshIncidentsAndStats();
connectSSE();
