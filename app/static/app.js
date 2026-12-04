const state = {
  currentVideo: null,
  selectedHookIds: new Set(),
  aspectRatio: "9:16",
  cropMode: "cinema_fit",
  captionStyle: "bounce_pop",
  captionScale: 1.0,
  pollTimers: {},
  previewWordIdx: 1,
};

const el = (id) => document.getElementById(id);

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
  const mb = bytes / (1024 * 1024);
  return `${mb.toFixed(1)} MB`;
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
    if (sec >= startSec - 2 && sec <= endSec + 2) {
      matched.push(m[2].trim());
    }
  }
  return matched.join(" ");
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || data.error_message || `HTTP ${res.status}`);
  }
  return data;
}

function getPrimarySelectedHook() {
  const hooks = state.currentVideo?.hooks || [];
  for (const h of hooks) {
    if (state.selectedHookIds.has(Number(h.id))) return h;
  }
  return hooks[0] || null;
}

function updateLivePreview() {
  const stage = el("livePreviewStage");
  if (!stage) return;

  const ratioClass = `ratio-${state.aspectRatio.replace(":", "-")}`;
  const cropClass = `framing-${state.cropMode}`;
  const styleClass = `style-${state.captionStyle}`;
  const bounceOn = el("toggleBounce").checked;
  const showHook = el("toggleHookBanner").checked;
  const showBar = el("toggleWowBadge").checked;
  const lang = el("captionLangSelect").value;
  const pos = el("captionPosSelect").value;

  stage.className = `preview-stage ${ratioClass} ${cropClass} ${styleClass} ${bounceOn ? "bounce-on" : ""}`;
  stage.style.setProperty("--cap-scale", String(state.captionScale));

  const thumb = state.currentVideo?.thumbnail_url || "";
  if (thumb) {
    el("previewBgImg").src = thumb;
    el("previewFgImg").src = thumb;
  }

  const hook = getPrimarySelectedHook();
  const banner = el("previewHookBanner");
  banner.style.opacity = showHook ? "1" : "0";
  banner.style.pointerEvents = showHook ? "auto" : "none";

  if (hook) {
    el("previewHookSi").textContent = stripHashtags(hook.hook_si || hook.hook_en || "");
    el("previewHookEn").textContent = stripHashtags(hook.hook_en || "");
    el("previewHookSi").style.display = lang === "english" ? "none" : "block";
    el("previewHookEn").style.display = lang === "sinhala" ? "none" : "block";
  }

  const capBlock = el("previewCaptionBlock");
  capBlock.className = `preview-caption-block pos-${pos}`;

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

  const cropNames = {
    cinema_fit: "Cinema Fit",
    blur_fit: "Edge Blur",
    smart_face: "Face Track",
    center_crop: "Center Crop",
  };
  const styleNames = {
    bounce_pop: "Bounce Pop",
    neon_pill: "Neon Pill",
    gold_cinema: "Gold Cinema",
    minimal: "Minimal",
  };
  el("previewLabelMeta").textContent = `${state.aspectRatio} • ${cropNames[state.cropMode] || state.cropMode} • ${styleNames[state.captionStyle] || state.captionStyle}`;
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
    const badges = [];
    badges.push(
      h.mysql_connected
        ? `<span class="px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">MySQL: ${escapeHtml(h.mysql_database)} ✓</span>`
        : `<span class="px-2.5 py-1 rounded-full bg-rose-500/15 text-rose-300 border border-rose-500/30">MySQL Offline</span>`
    );
    badges.push(
      h.gemini_configured
        ? `<span class="px-2.5 py-1 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30">Gemini: ${escapeHtml(h.gemini_model)} ✓</span>`
        : `<span class="px-2.5 py-1 rounded-full bg-rose-500/15 text-rose-300 border border-rose-500/30">Gemini Key Missing</span>`
    );
    badges.push(
      h.sinhala_raqm_enabled
        ? `<span class="px-2.5 py-1 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30">Sinhala Shaping (RAQM) ✓</span>`
        : `<span class="px-2.5 py-1 rounded-full bg-yellow-500/15 text-yellow-300 border border-yellow-500/30">Sinhala Basic Font</span>`
    );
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
      box.innerHTML = `<p class="text-slate-500">No videos analyzed yet. Paste a YouTube URL to start!</p>`;
      return;
    }
    box.innerHTML = videos
      .map(
        (v) => `
      <button type="button" data-video-id="${v.id}"
        class="recent-video-item w-full text-left p-2.5 rounded-xl bg-slate-900/80 hover:bg-slate-800 border border-slate-800 hover:border-amber-500/40 transition flex items-center gap-3">
        <img src="${escapeHtml(v.thumbnail_url)}" class="w-14 h-9 rounded-lg object-cover shrink-0 bg-slate-800" />
        <div class="min-w-0 flex-1">
          <p class="font-semibold text-slate-200 truncate">${escapeHtml(v.title)}</p>
          <p class="text-[11px] text-slate-400 mt-0.5">${v.hook_count || 0} hooks • ${v.clip_count || 0} clips • ${formatSec(v.duration_seconds)}</p>
        </div>
      </button>`
      )
      .join("");

    box.querySelectorAll(".recent-video-item").forEach((btn) => {
      btn.addEventListener("click", () => loadVideo(Number(btn.dataset.videoId)));
    });
  } catch (err) {
    box.innerHTML = `<p class="text-rose-400">Could not load videos: ${escapeHtml(err.message)}</p>`;
  }
}

async function loadVideo(videoId) {
  const video = await apiFetch(`/api/videos/${videoId}`);
  state.currentVideo = video;
  state.selectedHookIds.clear();

  const hooks = video.hooks || [];
  hooks.forEach((h) => {
    if (h.is_selected) state.selectedHookIds.add(Number(h.id));
  });
  if (state.selectedHookIds.size === 0) {
    hooks.slice(0, 3).forEach((h) => state.selectedHookIds.add(Number(h.id)));
  }

  el("workspaceSection").classList.remove("hidden");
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
  updateLivePreview();
}

function updateSelectionCount() {
  el("selectedCountBadge").textContent = String(state.selectedHookIds.size);
  el("renderBtn").disabled = state.selectedHookIds.size === 0;
}

function renderHooksList() {
  const hooks = state.currentVideo?.hooks || [];
  const fullTranscript = state.currentVideo?.transcript_text || "";
  el("hooksCountLabel").textContent = String(hooks.length);
  const container = el("hooksList");
  if (!hooks.length) {
    container.innerHTML = `<p class="text-sm text-slate-400">No hooks found matching the minimum clip duration.</p>`;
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
            <input type="checkbox" class="hook-checkbox w-4 h-4 accent-amber-400" data-hook-id="${h.id}" ${checked ? "checked" : ""} />
            <span class="font-bold text-sm text-white">Hook #${h.hook_index}</span>
            <span class="text-xs px-2 py-0.5 rounded-full border ${confCls}">${escapeHtml(h.confidence)}</span>
          </label>

          <div class="flex items-center gap-2 text-xs font-mono">
            <input type="text" value="${escapeHtml(h.start_time)}" data-hook-id="${h.id}" data-field="start_time"
              class="ts-input w-20 text-center rounded-lg bg-slate-900 border border-slate-700 px-2 py-1 text-amber-300" />
            <span class="text-slate-500">→</span>
            <input type="text" value="${escapeHtml(h.end_time)}" data-hook-id="${h.id}" data-field="end_time"
              class="ts-input w-20 text-center rounded-lg bg-slate-900 border border-slate-700 px-2 py-1 text-amber-300" />
            <span class="px-2 py-1 rounded-lg bg-slate-800 text-slate-300">${h.duration_seconds}s</span>
          </div>
        </div>

        <div class="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
          <div class="rounded-xl bg-slate-900/75 border border-slate-800 p-3 space-y-1">
            <p class="text-[10px] uppercase tracking-wider text-amber-400 font-semibold">Hook (සිංහල + EN)</p>
            <p class="sinhala-text text-sm font-bold text-white">${escapeHtml(h.hook_si || "")}</p>
            <p class="text-slate-300">${escapeHtml(h.hook_en || "")}</p>
          </div>
          <div class="rounded-xl bg-slate-900/75 border border-slate-800 p-3 space-y-1">
            <p class="text-[10px] uppercase tracking-wider text-sky-400 font-semibold">Wow Factor / Highlight</p>
            <p class="sinhala-text text-slate-200 font-medium">${escapeHtml(h.wow_factor_si || "")}</p>
            <p class="text-slate-400">${escapeHtml(h.wow_factor_en || "")}</p>
          </div>
        </div>

        <div class="rounded-xl bg-slate-900/55 border border-slate-800/80 p-3 text-xs space-y-1.5">
          <p class="text-[10px] uppercase tracking-wider text-emerald-400 font-semibold">Full Spoken Captions &amp; Summary</p>
          <p class="sinhala-text text-slate-200">${escapeHtml(h.summary_si || h.caption_si || "")}</p>
          <p class="text-slate-400">${escapeHtml(h.summary_en || h.caption_en || "")}</p>
          ${
            excerpt
              ? `<p class="text-[11px] text-slate-400 pt-1 border-t border-slate-800/70 italic">Transcript: "${escapeHtml(excerpt)}"</p>`
              : ""
          }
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
        }
      } catch (err) {
        alert("Failed to update timestamp: " + err.message);
      }
    });
  });
}

function renderClipsGallery(clips) {
  const gallery = el("clipsGallery");
  const mergeBtn = el("mergeReelBtn");
  const completedClips = (clips || []).filter((c) => c.status === "completed");

  if (completedClips.length >= 2) {
    mergeBtn.classList.remove("hidden");
    mergeBtn.dataset.clipIds = JSON.stringify(completedClips.map((c) => c.id));
  } else {
    mergeBtn.classList.add("hidden");
  }

  if (!clips || !clips.length) {
    gallery.innerHTML = `<p class="text-xs text-slate-500 col-span-full">No clips rendered for this video yet. Select hooks above and click Download &amp; Edit Selected Clips.</p>`;
    return;
  }

  gallery.innerHTML = clips
    .map((c) => {
      const isDone = c.status === "completed";
      const isFailed = c.status === "failed";
      const statusBadge = isDone
        ? `<span class="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300">Ready</span>`
        : isFailed
        ? `<span class="px-2 py-0.5 rounded bg-rose-500/15 text-rose-300">Failed</span>`
        : `<span class="px-2 py-0.5 rounded bg-amber-500/15 text-amber-300">${escapeHtml(c.status_message || c.status)} (${c.progress || 0}%)</span>`;

      return `
      <div class="rounded-2xl bg-slate-900/90 border border-slate-800 overflow-hidden flex flex-col">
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
                   class="block text-center py-2 px-3 rounded-xl bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-300 border border-emerald-500/35 font-semibold transition">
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

// Event Listeners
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
        const videoId = job.video_id || job.result?.video_id;
        if (videoId) {
          await loadVideo(videoId);
          await loadRecentVideos();
        }
      },
      onError: (err) => {
        el("analyzeBtn").disabled = false;
        el("analyzeStatusText").textContent = `Error: ${err.message}`;
      },
    });
  } catch (err) {
    el("analyzeBtn").disabled = false;
    el("analyzeStatusText").textContent = `Error: ${err.message}`;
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

function setCaptionScale(val) {
  state.captionScale = Math.max(0.65, Math.min(1.6, Number(val) || 1.0));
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

el("renderRealPreviewBtn").addEventListener("click", async () => {
  if (!state.currentVideo) return;
  const btn = el("renderRealPreviewBtn");
  btn.disabled = true;
  btn.textContent = "Rendering PNG...";
  try {
    const hook = getPrimarySelectedHook();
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
        caption_scale: state.captionScale,
        caption_position: el("captionPosSelect").value,
        bounce_animation: el("toggleBounce").checked,
        show_hook_banner: el("toggleHookBanner").checked,
        show_wow_badge: el("toggleWowBadge").checked,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    const imgUrl = URL.createObjectURL(blob);
    el("realPreviewImg").src = imgUrl;
    el("realPreviewBox").classList.remove("hidden");
  } catch (err) {
    alert("Could not render real frame preview: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Render Exact PNG Frame";
  }
});

el("closeRealPreviewBtn").addEventListener("click", () => {
  el("realPreviewBox").classList.add("hidden");
});

el("selectTop3Btn").addEventListener("click", () => {
  if (!state.currentVideo) return;
  state.selectedHookIds.clear();
  (state.currentVideo.hooks || []).slice(0, 3).forEach((h) => state.selectedHookIds.add(Number(h.id)));
  renderHooksList();
  updateSelectionCount();
  updateLivePreview();
});

el("selectAllBtn").addEventListener("click", () => {
  if (!state.currentVideo) return;
  (state.currentVideo.hooks || []).forEach((h) => state.selectedHookIds.add(Number(h.id)));
  renderHooksList();
  updateSelectionCount();
  updateLivePreview();
});

el("clearSelectBtn").addEventListener("click", () => {
  state.selectedHookIds.clear();
  renderHooksList();
  updateSelectionCount();
  updateLivePreview();
});

el("renderBtn").addEventListener("click", async () => {
  if (!state.currentVideo || state.selectedHookIds.size === 0) return;

  el("renderBtn").disabled = true;
  el("renderProgressBox").classList.remove("hidden");
  el("mergedReelBanner").classList.add("hidden");
  el("renderProgressBar").style.width = "4%";
  el("renderPctText").textContent = "4%";
  el("renderStatusText").textContent = "Starting selected section downloads...";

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
        caption_scale: state.captionScale,
        caption_position: el("captionPosSelect").value,
        bounce_animation: el("toggleBounce").checked,
        show_hook_banner: el("toggleHookBanner").checked,
        show_wow_badge: el("toggleWowBadge").checked,
        transitions: el("toggleTransitions").checked,
        auto_cut_silence: el("toggleAutoCut").checked,
        scene_detect: el("toggleSceneDetect").checked,
        download_full_video: !el("togglePartialOnly").checked,
      }),
    });

    pollJob(startRes.job_id, {
      onProgress: (job) => {
        const pct = job.progress || 0;
        el("renderProgressBar").style.width = `${pct}%`;
        el("renderPctText").textContent = `${pct}%`;
        el("renderStatusText").textContent = job.message || "Editing...";
        if (job.clips && job.clips.length) {
          renderClipsGallery(job.clips);
        }
      },
      onDone: async () => {
        el("renderBtn").disabled = false;
        await loadVideo(state.currentVideo.id);
        await loadRecentVideos();
      },
      onError: async (err) => {
        el("renderBtn").disabled = false;
        el("renderStatusText").textContent = `Error: ${err.message}`;
        await loadVideo(state.currentVideo.id);
      },
    });
  } catch (err) {
    el("renderBtn").disabled = false;
    el("renderStatusText").textContent = `Error: ${err.message}`;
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
    el("mergedReelInfo").textContent = `${res.clip_count} clips merged with smooth transitions (${formatBytes(res.file_size_bytes)})`;
    el("mergedReelDownload").href = `/api/outputs/${encodeURIComponent(res.filename)}`;
  } catch (err) {
    alert("Could not merge reel: " + err.message);
  } finally {
    el("mergeReelBtn").disabled = false;
    el("mergeReelBtn").textContent = "Combine All Completed Clips into 1 Highlight Reel (Smooth Crossfade)";
  }
});

el("refreshHistoryBtn").addEventListener("click", loadRecentVideos);

loadHealth();
loadRecentVideos();
