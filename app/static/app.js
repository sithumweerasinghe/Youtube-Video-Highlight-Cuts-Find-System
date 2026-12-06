const state = {
  currentVideo: null,
  selectedHookIds: new Set(),
  activeTab: "hooks",
  activeSubtab: "framing",
  hookFilter: "all",
  previewHookId: null,
  previewMode: "mockup",
  realPreviewTimer: null,
  aspectRatio: "9:16",
  cropMode: "cinema_fit",
  captionStyle: "bounce_pop",
  captionFont: "modern_sans",
  captionScale: 1.0,
  brollStyle: "smart_mix",
  plannedBrollMoments: [],
  pollTimers: {},
  previewWordIdx: 1,
};

const el = (id) => document.getElementById(id);

function showToast(message, type = "info") {
  const container = el("toastContainer");
  if (!container) return;
  const colors = {
    info: "bg-slate-900 border-slate-700 text-slate-100",
    success: "bg-emerald-950/95 border-emerald-500/50 text-emerald-200",
    error: "bg-rose-950/95 border-rose-500/50 text-rose-200",
  };
  const toast = document.createElement("div");
  toast.className = `pointer-events-auto px-4 py-2.5 rounded-xl border shadow-xl text-xs font-semibold transition-all duration-300 ${colors[type] || colors.info}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = "0";
    setTimeout(() => toast.remove(), 300);
  }, 3200);
}

function formatSec(sec) {
  const s = Math.max(0, Math.round(Number(sec) || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return h > 0
    ? `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`
    : `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function formatBytes(bytes) {
  if (!bytes) return "0 MB";
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function stripHashtags(str) {
  return String(str ?? "").replace(/\s*#\S+/g, "").trim();
}

function parseTsToSeconds(ts) {
  const parts = String(ts || "").trim().split(":").map(Number);
  if (parts.some((n) => Number.isNaN(n))) return 0;
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  return parts[0] || 0;
}

function sliceTranscriptExcerpt(transcriptText, startSec, endSec) {
  if (!transcriptText) return "";
  const lines = String(transcriptText).split(/\r?\n/);
  const matched = [];
  for (const line of lines) {
    const m = line.match(/^\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*(.+)$/);
    if (!m) continue;
    const sec = parseTsToSeconds(m[1]);
    if (sec >= startSec - 2 && sec <= endSec + 2) matched.push(m[2].trim());
  }
  return matched.join(" ");
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || data.error_message || `HTTP ${res.status}`);
  return data;
}

function showHomeView() {
  el("homeView").classList.remove("hidden");
  el("workspaceSection").classList.add("hidden");
  el("newVideoTopBtn").classList.add("hidden");
  loadRecentVideos();
}

function showWorkspaceView() {
  el("homeView").classList.add("hidden");
  el("workspaceSection").classList.remove("hidden");
  el("newVideoTopBtn").classList.remove("hidden");
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".step-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  el("tabHooksPanel").classList.toggle("hidden", tabName !== "hooks");
  el("tabStudioPanel").classList.toggle("hidden", tabName !== "studio");
  el("tabOutputsPanel").classList.toggle("hidden", tabName !== "outputs");
  if (tabName === "studio") updateLivePreview();
}

function switchSubtab(subName) {
  state.activeSubtab = subName;
  document.querySelectorAll(".studio-subtab").forEach((b) => {
    b.classList.toggle("active", b.dataset.subtab === subName);
  });
  el("subtabFraming").classList.toggle("hidden", subName !== "framing");
  el("subtabCaptions").classList.toggle("hidden", subName !== "captions");
  el("subtabBroll").classList.toggle("hidden", subName !== "broll");
  el("subtabAudio").classList.toggle("hidden", subName !== "audio");
  el("subtabEffects").classList.toggle("hidden", subName !== "effects");
}

function getPreviewHook() {
  const hooks = state.currentVideo?.hooks || [];
  if (state.previewHookId) {
    const found = hooks.find((h) => Number(h.id) === Number(state.previewHookId));
    if (found) return found;
  }
  for (const h of hooks) {
    if (state.selectedHookIds.has(Number(h.id))) return h;
  }
  return hooks[0] || null;
}

function renderPreviewHookPills() {
  const wrap = el("previewHookSelector");
  if (!wrap) return;
  const hooks = state.currentVideo?.hooks || [];
  const chosen = hooks.filter((h) => state.selectedHookIds.has(Number(h.id)));
  const list = chosen.length ? chosen : hooks.slice(0, 4);
  const current = getPreviewHook();

  wrap.innerHTML =
    `<span class="text-[11px] text-slate-400 mr-1">Previewing:</span>` +
    list
      .map((h) => {
        const active = current && Number(current.id) === Number(h.id);
        return `<button type="button" data-hook-id="${h.id}"
          class="preview-hook-chip px-2.5 py-1 rounded-lg text-[11px] font-semibold transition ${
            active
              ? "bg-amber-500/25 text-amber-300 border border-amber-500/50"
              : "bg-slate-900 text-slate-400 border border-slate-800 hover:text-white"
          }">Hook #${h.hook_index}</button>`;
      })
      .join("");

  wrap.querySelectorAll(".preview-hook-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.previewHookId = Number(btn.dataset.hookId);
      renderPreviewHookPills();
      updateLivePreview();
    });
  });
}

function updateLivePreview() {
  const stage = el("livePreviewStage");
  if (!stage) return;

  const ratioClass = `ratio-${state.aspectRatio.replace(":", "-")}`;
  const cropClass = `framing-${state.cropMode}`;
  const styleClass = `style-${state.captionStyle}`;
  const fontClass = `font-${state.captionFont}`;
  const bounceOn = el("toggleBounce").checked;
  const showHook = el("toggleHookBanner").checked;
  const showBar = el("toggleWowBadge").checked;
  const lang = el("captionLangSelect").value;
  const pos = el("captionPosSelect").value;

  stage.className = `preview-stage ${ratioClass} ${cropClass} ${styleClass} ${fontClass} ${bounceOn ? "bounce-on" : ""}`;
  stage.style.setProperty("--cap-scale", String(state.captionScale));

  const thumb = state.currentVideo?.thumbnail_url || "";
  if (thumb) {
    el("previewBgImg").src = thumb;
    el("previewFgImg").src = thumb;
  }

  const hook = getPreviewHook();
  const banner = el("previewHookBanner");
  banner.style.opacity = showHook ? "1" : "0";
  banner.style.pointerEvents = showHook ? "auto" : "none";

  if (hook) {
    el("previewHookSi").textContent = stripHashtags(hook.hook_si || hook.hook_en || "");
    el("previewHookEn").textContent = stripHashtags(hook.hook_en || "");
    el("previewHookSi").style.display = lang === "english" ? "none" : "block";
    el("previewHookEn").style.display = lang === "sinhala" ? "none" : "block";
  }

  el("previewCaptionBlock").className = `preview-caption-block pos-${pos}`;

  const excerpt = hook
    ? sliceTranscriptExcerpt(state.currentVideo?.transcript_text, Number(hook.start_seconds), Number(hook.end_seconds))
    : "";
  const enWordsSrc = stripHashtags(excerpt || hook?.summary_en || hook?.caption_en || "This actually works right now!");
  const siWordsSrc = stripHashtags(hook?.summary_si || hook?.caption_si || "මෙය ඇත්තටම සුපිරිම කොටසක්!");

  let primaryTxt = siWordsSrc;
  let secondaryTxt = enWordsSrc;
  if (lang === "sinhala") {
    primaryTxt = siWordsSrc;
    secondaryTxt = "";
  } else if (lang === "english" || lang === "auto_whisper") {
    primaryTxt = enWordsSrc;
    secondaryTxt = "";
  }

  const pWords = primaryTxt.split(/\s+/).filter(Boolean).slice(0, 5);
  const sShort = secondaryTxt.split(/\s+/).filter(Boolean).slice(0, 7).join(" ");
  const activeIdx = state.previewWordIdx % Math.max(1, pWords.length);

  el("previewPrimaryLine").innerHTML = pWords
    .map((w, i) => `<span class="cap-w ${i === activeIdx ? "active" : ""}">${escapeHtml(w)}</span>`)
    .join(" ");
  el("previewSecondaryLine").textContent = sShort;
  el("previewSecondaryLine").style.display = sShort ? "block" : "none";
  el("previewProgressBar").style.display = showBar ? "block" : "none";

  const cropNames = { cinema_fit: "Cinema Fit", blur_fit: "Edge Blur", smart_face: "Face Track", center_crop: "Center Crop" };
  const styleNames = { bounce_pop: "Bounce Pop", neon_pill: "Neon Pill", gold_cinema: "Gold Cinema", minimal: "Minimal" };
  const fontNames = {
    modern_sans: "Modern Sans",
    viral_display: "Viral Punch",
    editorial_serif: "Editorial",
    rounded_clean: "Rounded",
    cinema_serif: "Cinema Serif",
  };
  el("previewLabelMeta").textContent = `${state.aspectRatio} • ${cropNames[state.cropMode] || state.cropMode} • ${styleNames[state.captionStyle] || state.captionStyle} • ${fontNames[state.captionFont] || state.captionFont} (${Math.round(state.captionScale * 100)}%)`;

  if (state.previewMode === "real" && state.currentVideo) {
    clearTimeout(state.realPreviewTimer);
    state.realPreviewTimer = setTimeout(() => fetchExactPreviewFrame(), 220);
  }
}

setInterval(() => {
  state.previewWordIdx = (state.previewWordIdx + 1) % 5;
  const words = document.querySelectorAll("#previewPrimaryLine .cap-w");
  if (words.length) {
    words.forEach((w, i) => w.classList.toggle("active", i === state.previewWordIdx % words.length));
  }
}, 550);

async function loadHealth() {
  try {
    const h = await apiFetch("/api/health");
    const badges = [
      h.mysql_connected
        ? `<span class="px-2.5 py-1 rounded-full bg-emerald-500/10 text-emerald-300 border border-emerald-500/25">MySQL: ${escapeHtml(h.mysql_database)} ✓</span>`
        : `<span class="px-2.5 py-1 rounded-full bg-rose-500/15 text-rose-300 border border-rose-500/30">MySQL Offline</span>`,
      h.gemini_configured
        ? `<span class="px-2.5 py-1 rounded-full bg-amber-500/10 text-amber-300 border border-amber-500/25">${escapeHtml(h.gemini_model)} ✓</span>`
        : `<span class="px-2.5 py-1 rounded-full bg-rose-500/15 text-rose-300 border border-rose-500/30">Gemini Key Missing</span>`,
      h.sinhala_raqm_enabled
        ? `<span class="px-2.5 py-1 rounded-full bg-sky-500/10 text-sky-300 border border-sky-500/25">Sinhala RAQM ✓</span>`
        : `<span class="px-2.5 py-1 rounded-full bg-yellow-500/10 text-yellow-300">Sinhala Basic</span>`,
    ];
    el("healthBadges").innerHTML = badges.join("");
  } catch {
    el("healthBadges").innerHTML = `<span class="px-2.5 py-1 rounded-full bg-rose-500/15 text-rose-300">API Error</span>`;
  }
}

async function loadRecentVideos() {
  const box = el("recentVideosList");
  try {
    const data = await apiFetch("/api/videos");
    const videos = data.videos || [];
    if (!videos.length) {
      box.innerHTML = `<div class="col-span-full rounded-2xl border border-dashed border-slate-800 p-8 text-center text-xs text-slate-500">No projects yet. Paste a YouTube link above to extract your first viral hooks!</div>`;
      return;
    }
    box.innerHTML = videos
      .map(
        (v) => `
      <div class="group glass-card rounded-2xl overflow-hidden hover:border-amber-500/45 transition flex flex-col">
        <button type="button" data-video-id="${v.id}" class="open-project-btn text-left flex-1">
          <div class="relative h-36 bg-slate-900 overflow-hidden">
            <img src="${escapeHtml(v.thumbnail_url)}" class="w-full h-full object-cover group-hover:scale-105 transition duration-300" />
            <span class="absolute bottom-2 right-2 px-2 py-0.5 rounded-md bg-black/80 text-[10px] font-mono text-white">${formatSec(v.duration_seconds)}</span>
          </div>
          <div class="p-4 space-y-1.5">
            <p class="font-bold text-sm text-white line-clamp-2 leading-snug">${escapeHtml(v.title)}</p>
            <p class="text-[11px] text-slate-400">${escapeHtml(v.channel || "YouTube")}</p>
            <div class="flex items-center gap-2 pt-1 text-[11px]">
              <span class="px-2 py-0.5 rounded-md bg-amber-500/15 text-amber-300 font-semibold">${v.hook_count || 0} hooks</span>
              <span class="px-2 py-0.5 rounded-md bg-emerald-500/15 text-emerald-300 font-semibold">${v.clip_count || 0} clips ready</span>
            </div>
          </div>
        </button>
        <div class="px-4 pb-3 pt-1 flex items-center justify-between border-t border-slate-800/60 text-[11px]">
          <span class="text-slate-500">DB #${v.id}</span>
          <button type="button" data-delete-id="${v.id}" class="delete-project-btn text-slate-500 hover:text-rose-400 transition">Delete</button>
        </div>
      </div>`
      )
      .join("");

    box.querySelectorAll(".open-project-btn").forEach((btn) => {
      btn.addEventListener("click", () => loadVideo(Number(btn.dataset.videoId)));
    });
    box.querySelectorAll(".delete-project-btn").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const vid = Number(btn.dataset.deleteId);
        if (!confirm("Delete this project and its database records?")) return;
        try {
          await apiFetch(`/api/videos/${vid}`, { method: "DELETE" });
          showToast("Project deleted", "info");
          loadRecentVideos();
        } catch (err) {
          showToast(err.message, "error");
        }
      });
    });
  } catch (err) {
    box.innerHTML = `<p class="text-rose-400 text-xs col-span-full">Could not load projects: ${escapeHtml(err.message)}</p>`;
  }
}

async function loadVideo(videoId) {
  const video = await apiFetch(`/api/videos/${videoId}`);
  state.currentVideo = video;
  state.selectedHookIds.clear();
  state.previewHookId = null;
  state.plannedBrollMoments = [];
  renderBrollMomentsList();

  const hooks = video.hooks || [];
  hooks.forEach((h) => {
    if (h.is_selected) state.selectedHookIds.add(Number(h.id));
  });
  if (state.selectedHookIds.size === 0) {
    hooks.slice(0, 3).forEach((h) => state.selectedHookIds.add(Number(h.id)));
  }

  showWorkspaceView();
  el("videoThumb").src = video.thumbnail_url || "";
  el("videoTitle").textContent = video.title || "Untitled Video";
  el("videoChannel").textContent = video.channel || "YouTube";
  el("videoDuration").textContent = formatSec(video.duration_seconds);
  el("videoSource").textContent = video.transcript_source || "captions";
  el("videoDbBadge").textContent = `DB #${video.id}`;
  el("downloadHooksJsonBtn").href = `/api/videos/${video.id}/hooks-json`;

  renderHooksList();
  renderClipsGallery(video.clips || []);
  updateSelectionCount();
  renderPreviewHookPills();
  updateLivePreview();
  switchTab("hooks");
}

function updateSelectionCount() {
  const count = state.selectedHookIds.size;
  el("selectedCountBadge").textContent = String(count);
  el("selectedCountFooter").textContent = String(count);
  el("tabSelectedBadge").textContent = `${count} chosen`;
  el("renderBtn").disabled = count === 0;
  el("goToStudioBtn").disabled = count === 0;
}

function renderHooksList() {
  const allHooks = state.currentVideo?.hooks || [];
  el("hooksCountLabel").textContent = String(allHooks.length);
  el("tabHooksBadge").textContent = String(allHooks.length);

  const hooks = state.hookFilter === "high" ? allHooks.filter((h) => h.confidence === "high") : allHooks;
  const fullTranscript = state.currentVideo?.transcript_text || "";
  const container = el("hooksList");

  if (!hooks.length) {
    container.innerHTML = `<p class="text-sm text-slate-400 col-span-full">No hooks match this filter.</p>`;
    return;
  }

  container.innerHTML = hooks
    .map((h) => {
      const checked = state.selectedHookIds.has(Number(h.id));
      const confColors = {
        high: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
        medium: "bg-amber-500/15 text-amber-300 border-amber-500/30",
        low: "bg-rose-500/15 text-rose-300 border-rose-500/30",
      };
      const confCls = confColors[h.confidence] || confColors.medium;
      const excerpt = sliceTranscriptExcerpt(fullTranscript, Number(h.start_seconds), Number(h.end_seconds));

      return `
      <div class="hook-card rounded-2xl p-4 space-y-3 ${checked ? "selected" : ""}" data-hook-id="${h.id}">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <label class="flex items-center gap-2.5 cursor-pointer select-none">
            <input type="checkbox" class="hook-checkbox w-4 h-4 accent-amber-400 rounded" data-hook-id="${h.id}" ${checked ? "checked" : ""} />
            <span class="font-bold text-sm text-white">Hook #${h.hook_index}</span>
            <span class="text-[11px] px-2 py-0.5 rounded-full border ${confCls}">${escapeHtml(h.confidence)}</span>
          </label>

          <div class="flex items-center gap-1.5 text-xs font-mono">
            <input type="text" value="${escapeHtml(h.start_time)}" data-hook-id="${h.id}" data-field="start_time"
              class="ts-input w-20 text-center rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 text-amber-300" />
            <span class="text-slate-500">→</span>
            <input type="text" value="${escapeHtml(h.end_time)}" data-hook-id="${h.id}" data-field="end_time"
              class="ts-input w-20 text-center rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 text-amber-300" />
            <span class="px-2 py-1 rounded-lg bg-slate-800 text-slate-300">${h.duration_seconds}s</span>
          </div>
        </div>

        <div class="space-y-1">
          <p class="sinhala-text text-sm font-bold text-white">${escapeHtml(h.hook_si || "")}</p>
          <p class="text-xs text-slate-300">${escapeHtml(h.hook_en || "")}</p>
        </div>

        <div class="rounded-xl bg-slate-950/70 border border-slate-800/80 p-3 text-xs space-y-1">
          <p class="text-[10px] uppercase tracking-wider text-sky-400 font-semibold">Wow Factor</p>
          <p class="sinhala-text text-slate-200">${escapeHtml(h.wow_factor_si || "")}</p>
          <p class="text-slate-400">${escapeHtml(h.wow_factor_en || "")}</p>
        </div>

        <div class="rounded-xl bg-slate-950/55 border border-slate-800/70 p-3 text-xs space-y-1">
          <p class="text-[10px] uppercase tracking-wider text-emerald-400 font-semibold">Full Spoken Summary &amp; Captions</p>
          <p class="sinhala-text text-slate-200">${escapeHtml(h.summary_si || h.caption_si || "")}</p>
          <p class="text-slate-400">${escapeHtml(h.summary_en || h.caption_en || "")}</p>
          ${excerpt ? `<p class="text-[11px] text-slate-500 pt-1 border-t border-slate-800/60 italic">"${escapeHtml(excerpt)}"</p>` : ""}
        </div>
      </div>`;
    })
    .join("");

  container.querySelectorAll(".hook-checkbox").forEach((cb) => {
    cb.addEventListener("change", async (e) => {
      const id = Number(e.target.dataset.hookId);
      if (e.target.checked) state.selectedHookIds.add(id);
      else state.selectedHookIds.delete(id);
      e.target.closest(".hook-card")?.classList.toggle("selected", e.target.checked);
      updateSelectionCount();
      renderPreviewHookPills();
      updateLivePreview();
      try {
        await apiFetch(`/api/hooks/${id}`, {
          method: "PATCH",
          body: JSON.stringify({ is_selected: e.target.checked }),
        });
      } catch {}
    });
  });

  container.querySelectorAll(".ts-input").forEach((inp) => {
    inp.addEventListener("change", async (e) => {
      const id = Number(e.target.dataset.hookId);
      const field = e.target.dataset.field;
      try {
        const res = await apiFetch(`/api/hooks/${id}`, {
          method: "PATCH",
          body: JSON.stringify({ [field]: e.target.value.trim() }),
        });
        const idx = state.currentVideo.hooks.findIndex((x) => Number(x.id) === id);
        if (idx >= 0 && res.hook) {
          state.currentVideo.hooks[idx] = res.hook;
          renderHooksList();
          updateLivePreview();
          showToast("Timestamp updated ✓", "success");
        }
      } catch (err) {
        showToast("Failed to update timestamp: " + err.message, "error");
      }
    });
  });
}

function renderClipsGallery(clips) {
  const gallery = el("clipsGallery");
  const mergeBtn = el("mergeReelBtn");
  const completedClips = (clips || []).filter((c) => c.status === "completed");
  el("tabClipsBadge").textContent = String(completedClips.length);

  if (completedClips.length >= 2) {
    mergeBtn.classList.remove("hidden");
    mergeBtn.dataset.clipIds = JSON.stringify(completedClips.map((c) => c.id));
  } else {
    mergeBtn.classList.add("hidden");
  }

  if (!clips || !clips.length) {
    gallery.innerHTML = `<p class="text-xs text-slate-500 col-span-full">No clips rendered yet. Select hooks and click Download &amp; Render in the Edit Studio tab.</p>`;
    return;
  }

  gallery.innerHTML = clips
    .map((c) => {
      const isDone = c.status === "completed";
      const isFailed = c.status === "failed";
      const statusBadge = isDone
        ? `<span class="px-2 py-0.5 rounded-md bg-emerald-500/15 text-emerald-300 font-semibold">Ready</span>`
        : isFailed
        ? `<span class="px-2 py-0.5 rounded-md bg-rose-500/15 text-rose-300 font-semibold">Failed</span>`
        : `<span class="px-2 py-0.5 rounded-md bg-amber-500/15 text-amber-300">${escapeHtml(c.status_message || c.status)} (${c.progress || 0}%)</span>`;

      return `
      <div class="glass-card rounded-2xl overflow-hidden flex flex-col">
        ${
          isDone
            ? `<video controls preload="metadata" class="w-full max-h-80 bg-black object-contain" src="/api/clips/${c.id}/stream"></video>`
            : `<div class="h-44 flex items-center justify-center bg-slate-950 text-xs text-slate-400 px-4 text-center">${escapeHtml(
                isFailed ? c.error_message || "Render failed" : c.status_message || "Processing..."
              )}</div>`
        }
        <div class="p-4 space-y-2.5 flex-1 flex flex-col justify-between text-xs">
          <div class="space-y-1.5">
            <div class="flex items-center justify-between gap-2">
              <span class="font-bold text-white">Hook #${c.hook_index || c.hook_id} • ${escapeHtml(c.aspect_ratio)}</span>
              ${statusBadge}
            </div>
            <p class="sinhala-text text-slate-300 line-clamp-2">${escapeHtml(c.hook_si || c.hook_en || "")}</p>
            <p class="text-[11px] text-slate-500">
              ${escapeHtml(c.crop_mode)} • ${escapeHtml(c.caption_language)} • ${escapeHtml(c.caption_style)} • ${Number(c.duration_seconds || 0).toFixed(1)}s • ${formatBytes(c.file_size_bytes)}
            </p>
          </div>
          ${
            isDone
              ? `<a href="/api/clips/${c.id}/download"
                   class="block text-center py-2.5 px-3 rounded-xl bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-300 border border-emerald-500/35 font-bold transition">
                   Download MP4
                 </a>`
              : ""
          }
        </div>
      </div>`;
    })
    .join("");
}

function pollJob(jobId, { onProgress, onDone, onError }) {
  if (state.pollTimers[jobId]) clearInterval(state.pollTimers[jobId]);

  const tick = async () => {
    try {
      const job = await apiFetch(`/api/jobs/${jobId}`);
      onProgress(job);
      if (job.status === "completed") {
        clearInterval(state.pollTimers[jobId]);
        delete state.pollTimers[jobId];
        onDone(job);
      } else if (job.status === "failed") {
        clearInterval(state.pollTimers[jobId]);
        delete state.pollTimers[jobId];
        onError(new Error(job.error_message || "Job failed"));
      }
    } catch (err) {
      clearInterval(state.pollTimers[jobId]);
      delete state.pollTimers[jobId];
      onError(err);
    }
  };

  tick();
  state.pollTimers[jobId] = setInterval(tick, 1200);
}

// Navigation & Events
el("goHomeBtn").addEventListener("click", showHomeView);
el("newVideoTopBtn").addEventListener("click", showHomeView);
el("goToStudioBtn").addEventListener("click", () => switchTab("studio"));

document.querySelectorAll(".step-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});
document.querySelectorAll(".studio-subtab").forEach((btn) => {
  btn.addEventListener("click", () => switchSubtab(btn.dataset.subtab));
});

el("filterAllHooksBtn").addEventListener("click", () => {
  state.hookFilter = "all";
  el("filterAllHooksBtn").classList.add("active");
  el("filterHighHooksBtn").classList.remove("active");
  renderHooksList();
});
el("filterHighHooksBtn").addEventListener("click", () => {
  state.hookFilter = "high";
  el("filterHighHooksBtn").classList.add("active");
  el("filterAllHooksBtn").classList.remove("active");
  renderHooksList();
});

el("analyzeForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const url = el("videoUrlInput").value.trim();
  if (!url) return;

  el("analyzeBtn").disabled = true;
  el("analyzeProgressBox").classList.remove("hidden");
  el("analyzeProgressBar").style.width = "5%";
  el("analyzeStatusText").textContent = "Queuing analysis...";
  el("analyzePctText").textContent = "5%";

  try {
    const startRes = await apiFetch("/api/analyze", {
      method: "POST",
      body: JSON.stringify({
        video_url: url,
        min_seconds: Number(el("minSecondsInput").value || 10),
        max_hooks: Number(el("maxHooksInput").value || 10),
        use_whisper_fallback: el("whisperFallbackInput").checked,
      }),
    });

    pollJob(startRes.job_id, {
      onProgress: (job) => {
        const pct = job.progress || 0;
        el("analyzeProgressBar").style.width = `${pct}%`;
        el("analyzePctText").textContent = `${pct}%`;
        el("analyzeStatusText").textContent = job.message || "Working...";
      },
      onDone: async (job) => {
        el("analyzeBtn").disabled = false;
        el("analyzeProgressBox").classList.add("hidden");
        const videoId = job.video_id || job.result?.video_id;
        if (videoId) {
          showToast("Hooks extracted & saved to MySQL!", "success");
          await loadVideo(videoId);
        }
      },
      onError: (err) => {
        el("analyzeBtn").disabled = false;
        el("analyzeStatusText").textContent = `Error: ${err.message}`;
        showToast(err.message, "error");
      },
    });
  } catch (err) {
    el("analyzeBtn").disabled = false;
    el("analyzeStatusText").textContent = `Error: ${err.message}`;
    showToast(err.message, "error");
  }
});

document.querySelectorAll(".ratio-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".ratio-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.aspectRatio = btn.dataset.ratio;
    updateLivePreview();
  });
});

document.querySelectorAll(".crop-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".crop-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.cropMode = btn.dataset.crop;
    updateLivePreview();
  });
});

document.querySelectorAll(".style-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".style-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.captionStyle = btn.dataset.style;
    updateLivePreview();
  });
});

document.querySelectorAll(".font-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".font-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.captionFont = btn.dataset.font;
    updateLivePreview();
  });
});

function setCaptionScale(val) {
  state.captionScale = Math.max(0.55, Math.min(2.0, Number(val) || 1.0));
  el("captionScaleRange").value = state.captionScale.toFixed(2);
  el("captionSizeVal").textContent = `${Math.round(state.captionScale * 100)}%`;
  document.querySelectorAll(".size-preset-btn").forEach((b) => {
    b.classList.toggle("active", Math.abs(Number(b.dataset.size) - state.captionScale) < 0.04);
  });
  updateLivePreview();
}

el("captionScaleRange").addEventListener("input", (e) => setCaptionScale(e.target.value));
document.querySelectorAll(".size-preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => setCaptionScale(btn.dataset.size));
});

["captionLangSelect", "captionPosSelect", "toggleBounce", "toggleHookBanner", "toggleWowBadge"].forEach((id) => {
  el(id).addEventListener("change", updateLivePreview);
});

el("modeMockupBtn").addEventListener("click", () => {
  state.previewMode = "mockup";
  el("modeMockupBtn").classList.add("active");
  el("renderRealPreviewBtn").classList.remove("active");
  el("livePreviewStage").classList.remove("hidden");
  el("realPreviewBox").classList.add("hidden");
});

async function fetchExactPreviewFrame() {
  if (!state.currentVideo) return;
  const btn = el("renderRealPreviewBtn");
  btn.disabled = true;
  btn.textContent = "Rendering...";
  try {
    const hook = getPreviewHook();
    const res = await fetch("/api/preview-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: Number(state.currentVideo.id),
        hook_id: hook ? Number(hook.id) : null,
        aspect_ratio: state.aspectRatio,
        crop_mode: state.cropMode,
        caption_language: el("captionLangSelect").value,
        caption_style: state.captionStyle,
        caption_font: state.captionFont,
        caption_scale: state.captionScale,
        caption_position: el("captionPosSelect").value,
        bounce_animation: el("toggleBounce").checked,
        show_hook_banner: el("toggleHookBanner").checked,
        show_wow_badge: el("toggleWowBadge").checked,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    el("realPreviewImg").src = URL.createObjectURL(blob);
    state.previewMode = "real";
    el("modeMockupBtn").classList.remove("active");
    btn.classList.add("active");
    el("livePreviewStage").classList.add("hidden");
    el("realPreviewBox").classList.remove("hidden");
  } catch (err) {
    showToast("Preview render failed: " + err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Exact PNG Frame";
  }
}

el("renderRealPreviewBtn").addEventListener("click", fetchExactPreviewFrame);

el("selectTop3Btn").addEventListener("click", () => {
  if (!state.currentVideo) return;
  state.selectedHookIds.clear();
  (state.currentVideo.hooks || []).slice(0, 3).forEach((h) => state.selectedHookIds.add(Number(h.id)));
  renderHooksList();
  updateSelectionCount();
  renderPreviewHookPills();
  updateLivePreview();
});

el("selectAllBtn").addEventListener("click", () => {
  if (!state.currentVideo) return;
  (state.currentVideo.hooks || []).forEach((h) => state.selectedHookIds.add(Number(h.id)));
  renderHooksList();
  updateSelectionCount();
  renderPreviewHookPills();
  updateLivePreview();
});

el("clearSelectBtn").addEventListener("click", () => {
  state.selectedHookIds.clear();
  renderHooksList();
  updateSelectionCount();
  renderPreviewHookPills();
  updateLivePreview();
});

el("renderBtn").addEventListener("click", async () => {
  if (!state.currentVideo || state.selectedHookIds.size === 0) return;

  el("renderBtn").disabled = true;
  el("renderProgressBox").classList.remove("hidden");
  el("mergedReelBanner").classList.add("hidden");
  el("renderProgressBar").style.width = "4%";
  el("renderPctText").textContent = "4%";
  el("renderStatusText").textContent = "Downloading selected clip sections...";

  try {
    const startRes = await apiFetch("/api/render", {
      method: "POST",
      body: JSON.stringify({
        video_id: Number(state.currentVideo.id),
        hook_ids: Array.from(state.selectedHookIds),
        aspect_ratio: state.aspectRatio,
        crop_mode: state.cropMode,
        caption_language: el("captionLangSelect").value,
        caption_style: state.captionStyle,
        caption_font: state.captionFont,
        caption_scale: state.captionScale,
        caption_position: el("captionPosSelect").value,
        bounce_animation: el("toggleBounce").checked,
        show_hook_banner: el("toggleHookBanner").checked,
        show_wow_badge: el("toggleWowBadge").checked,
        transitions: el("toggleTransitions").checked,
        auto_cut_silence: el("toggleAutoCut").checked,
        scene_detect: el("toggleSceneDetect").checked,
        smart_end_snap: el("toggleSmartEndSnap").checked,
        voice_enhance: el("toggleVoiceEnhance").checked,
        bg_music: el("bgMusicSelect").value,
        bg_music_volume: Number(el("bgMusicVolRange").value || 0.12),
        sfx_enabled: el("toggleSfxMaster").checked,
        sfx_intro_whoosh: el("toggleSfxIntro").checked,
        sfx_transition_whoosh: el("toggleSfxTransition").checked,
        sfx_caption_pop: el("toggleSfxPop").checked,
        sfx_hook_chime: el("toggleSfxChime").checked,
        sfx_volume: Number(el("sfxVolRange").value || 0.28),
        auto_broll: el("toggleAutoBroll").checked,
        broll_style: state.brollStyle,
        broll_moments: state.plannedBrollMoments.length ? state.plannedBrollMoments : null,
        download_full_video: !el("togglePartialOnly").checked,
      }),
    });

    pollJob(startRes.job_id, {
      onProgress: (job) => {
        const pct = job.progress || 0;
        el("renderProgressBar").style.width = `${pct}%`;
        el("renderPctText").textContent = `${pct}%`;
        el("renderStatusText").textContent = job.message || "Rendering...";
        if (job.clips && job.clips.length) renderClipsGallery(job.clips);
      },
      onDone: async () => {
        el("renderBtn").disabled = false;
        el("renderProgressBox").classList.add("hidden");
        const updated = await apiFetch(`/api/videos/${state.currentVideo.id}`);
        state.currentVideo = updated;
        renderClipsGallery(updated.clips || []);
        showToast("All selected clips rendered!", "success");
        switchTab("outputs");
      },
      onError: async (err) => {
        el("renderBtn").disabled = false;
        el("renderStatusText").textContent = `Error: ${err.message}`;
        showToast(err.message, "error");
        const updated = await apiFetch(`/api/videos/${state.currentVideo.id}`);
        state.currentVideo = updated;
        renderClipsGallery(updated.clips || []);
      },
    });
  } catch (err) {
    el("renderBtn").disabled = false;
    el("renderStatusText").textContent = `Error: ${err.message}`;
    showToast(err.message, "error");
  }
});

el("mergeReelBtn").addEventListener("click", async () => {
  const clipIds = JSON.parse(el("mergeReelBtn").dataset.clipIds || "[]");
  if (clipIds.length < 2) return;
  el("mergeReelBtn").disabled = true;
  el("mergeReelBtn").textContent = "Combining with MoviePy crossfade...";
  try {
    const res = await apiFetch("/api/clips/merge", {
      method: "POST",
      body: JSON.stringify({ clip_ids: clipIds }),
    });
    el("mergedReelBanner").classList.remove("hidden");
    el("mergedReelInfo").textContent = `${res.clip_count} clips merged with smooth crossfade (${formatBytes(res.file_size_bytes)})`;
    el("mergedReelDownload").href = `/api/outputs/${encodeURIComponent(res.filename)}`;
    showToast("Highlight reel ready!", "success");
  } catch (err) {
    showToast("Could not merge reel: " + err.message, "error");
  } finally {
    el("mergeReelBtn").disabled = false;
    el("mergeReelBtn").textContent = "Combine All Completed Clips into 1 Highlight Reel";
  }
});

el("refreshHistoryBtn").addEventListener("click", loadRecentVideos);

async function loadAudioLibrary() {
  try {
    const lib = await apiFetch("/api/audio/library");
    const sel = el("bgMusicSelect");
    const curVal = sel.value;
    sel.innerHTML = (lib.music_presets || [])
      .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.label)}</option>`)
      .join("");
    if (curVal && Array.from(sel.options).some((o) => o.value === curVal)) {
      sel.value = curVal;
    }
  } catch {}
}

el("bgMusicVolRange").addEventListener("input", (e) => {
  el("bgMusicVolVal").textContent = `${Math.round(Number(e.target.value) * 100)}%`;
});
el("sfxVolRange").addEventListener("input", (e) => {
  el("sfxVolVal").textContent = `${Math.round(Number(e.target.value) * 100)}%`;
});
el("toggleSfxMaster").addEventListener("change", (e) => {
  const grid = el("sfxControlsGrid");
  if (grid) grid.classList.toggle("hidden", !e.target.checked);
});

function playAudioPreviewUrl(url) {
  const player = el("studioAudioPreviewPlayer");
  if (!player) return;
  player.src = url;
  player.currentTime = 0;
  player.play().catch((err) => showToast("Audio preview blocked: " + err.message, "error"));
}

el("previewMusicBtn").addEventListener("click", () => {
  const track = el("bgMusicSelect").value;
  if (!track || track === "none") {
    showToast("Select a background music track first", "info");
    return;
  }
  playAudioPreviewUrl(`/api/audio/preview/music/${encodeURIComponent(track)}`);
});

document.querySelectorAll(".preview-sfx-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    playAudioPreviewUrl(`/api/audio/preview/sfx/${encodeURIComponent(btn.dataset.sfx)}`);
  });
});

el("uploadMusicInput").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/audio/upload-music", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    await loadAudioLibrary();
    el("bgMusicSelect").value = data.id;
    showToast(`Uploaded "${data.id}" ✓`, "success");
  } catch (err) {
    showToast("Upload error: " + err.message, "error");
  } finally {
    e.target.value = "";
  }
});

loadHealth();
loadRecentVideos();
loadAudioLibrary();

document.querySelectorAll(".broll-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".broll-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.brollStyle = btn.dataset.broll;
  });
});

function renderBrollMomentsList() {
  const box = el("brollMomentsList");
  if (!box) return;
  if (!state.plannedBrollMoments.length) {
    box.innerHTML = `<p class="text-[11px] text-slate-500">No moments planned yet. Click <strong>Plan Moments</strong> or leave Auto AI Visual B-Roll enabled.</p>`;
    return;
  }
  box.innerHTML = state.plannedBrollMoments
    .map(
      (m, idx) => `
    <div class="rounded-xl bg-slate-900/90 border border-slate-800 p-3 space-y-2 text-[11px]">
      <div class="flex items-center justify-between gap-2">
        <span class="font-bold text-amber-300">${Number(m.start).toFixed(1)}s → ${Number(m.end).toFixed(1)}s • ${escapeHtml(m.topic_en)} ${m.topic_si ? "(" + escapeHtml(m.topic_si) + ")" : ""}</span>
        <span class="px-2 py-0.5 rounded bg-slate-800 text-slate-300">${escapeHtml(m.layout || "full_cutaway")}</span>
      </div>
      <p class="text-slate-300 leading-snug"><strong class="text-sky-300">Google Flow Prompt:</strong> ${escapeHtml(m.flow_prompt)}</p>
      <div class="flex flex-wrap items-center gap-2 pt-1">
        <button type="button" data-idx="${idx}" class="copy-flow-btn px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition">
          Copy for Google Flow
        </button>
        <label class="cursor-pointer px-2.5 py-1 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/35 transition">
          ${m.custom_media ? "Flow Clip Attached ✓" : "Attach Flow MP4 / Img"}
          <input type="file" accept=".mp4,.mov,.webm,.jpg,.jpeg,.png,.webp" data-idx="${idx}" class="attach-flow-input hidden" />
        </label>
      </div>
    </div>`
    )
    .join("");

  box.querySelectorAll(".copy-flow-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const m = state.plannedBrollMoments[Number(btn.dataset.idx)];
      if (!m) return;
      try {
        await navigator.clipboard.writeText(m.flow_prompt || m.search_query || "");
        showToast("Google Flow prompt copied ✓", "success");
      } catch {
        showToast("Copy prompt: " + (m.flow_prompt || ""), "info");
      }
    });
  });

  box.querySelectorAll(".attach-flow-input").forEach((inp) => {
    inp.addEventListener("change", async (e) => {
      const idx = Number(e.target.dataset.idx);
      const file = e.target.files?.[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      try {
        const res = await fetch("/api/broll/upload", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Upload failed");
        state.plannedBrollMoments[idx].custom_media = data.filename;
        renderBrollMomentsList();
        showToast("Google Flow clip attached ✓", "success");
      } catch (err) {
        showToast("Upload error: " + err.message, "error");
      }
    });
  });
}

el("planBrollBtn").addEventListener("click", async () => {
  if (!state.currentVideo) return;
  const hook = getPreviewHook();
  if (!hook) return;
  const btn = el("planBrollBtn");
  btn.disabled = true;
  btn.textContent = "Planning...";
  try {
    const res = await apiFetch("/api/broll/plan", {
      method: "POST",
      body: JSON.stringify({
        video_id: Number(state.currentVideo.id),
        hook_id: Number(hook.id),
        max_moments: 5,
      }),
    });
    state.plannedBrollMoments = res.broll_moments || [];
    renderBrollMomentsList();
    showToast(`Planned ${state.plannedBrollMoments.length} AI B-roll moment(s)!`, "success");
  } catch (err) {
    showToast("B-roll plan error: " + err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Plan Moments";
  }
});
