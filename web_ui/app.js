/* ==========================================================================
   Zen Studio v3.0 — 交互逻辑（拉帘 / 并排画笔 / 2.5×放大镜 / 空格瞬切 / 抽屉）
   ========================================================================== */

const state = {
  mode: "split", // "split" | "side" | "loupe"
  demo: "海岸灯塔",
  kind: "复合混合损伤",
  level: "中度",
  splitRatio: 0.5,
  draggingSplit: false,
  spaceHeld: false,
  drawTool: "none", // "none" | "brush" | "eraser"
  drawing: false,
  lastDrawPt: null,
  hasManualMask: false,
  imgOrig: null,
  imgResult: null,
  imgMaskOverlay: null,
  imgW: 1,
  imgH: 1,
  manualMaskCanvas: document.createElement("canvas"),
  checkpoints: [],
  activeCkptIdx: 0,
  lastPayload: null,
  busy: false,
  dirty: false,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, ms = 2200) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("show"), ms);
}

function setLoading(flag) {
  state.busy = flag;
  $("loadingPill").classList.toggle("show", flag);
  $("btnApply").disabled = flag;
  $("btnApply").textContent = flag ? "正在精修中…" : "应用修复";
}

function setDirty(flag) {
  state.dirty = flag;
  $("dirtyDot").classList.toggle("pending", flag);
  $("dirtyText").textContent = flag ? "参数已调整，点击应用" : "已同步最新结果";
}

function loadImageObj(dataUrl) {
  return new Promise((resolve, reject) => {
    if (!dataUrl) return resolve(null);
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = dataUrl;
  });
}

/* ==================== 主题一键切换（默认暗夜） ==================== */
function toggleTheme() {
  const html = document.documentElement;
  const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  $("iconSun").style.display = next === "dark" ? "block" : "none";
  $("iconMoon").style.display = next === "light" ? "block" : "none";
  renderAllCanvases();
}

/* ==================== 参数读写 ==================== */
function collectConfig() {
  const clarityOn = $("chkClarityOn").checked;
  const denoiseOn = $("chkDenoiseOn").checked;
  const deblurOn = $("chkDeblurOn").checked;
  const colorOn = $("chkColorOn").checked;
  return {
    clarity_protect: $("chkClarityProtect").checked,
    clarity_strength: clarityOn ? Number($("slClarity").value) : 0,
    auto_scratch: $("chkAutoScratch").checked,
    allow_cross: $("chkCross").checked,
    scratch_sens: Number($("slSens").value),
    inpaint_method: $("selInpaint").value,
    denoise_method: denoiseOn ? $("selDenoise").value : "关闭",
    denoise_strength: denoiseOn ? Number($("slDenoise").value) : 0,
    deblur_method: deblurOn ? $("selDeblur").value : "关闭",
    deblur_strength: deblurOn ? Number($("slDeblur").value) : 0,
    color_method: colorOn ? $("selColor").value : "关闭",
    color_strength: colorOn ? Number($("slColor").value) : 0,
  };
}

function applyConfigToUI(cfg) {
  if (!cfg) return;
  const setVal = (id, v) => { const el = $(id); if (el) el.value = v; };
  const setChk = (id, v) => { const el = $(id); if (el) el.checked = Boolean(v); };

  const cStr = Number(cfg.clarity_strength ?? 55);
  setChk("chkClarityOn", cStr > 0);
  setVal("slClarity", cStr);
  $("valClarity").textContent = cStr;
  setChk("chkClarityProtect", cfg.clarity_protect ?? true);

  setChk("chkAutoScratch", cfg.auto_scratch ?? true);
  setChk("chkCross", cfg.allow_cross ?? true);
  setVal("slSens", cfg.scratch_sens ?? 38);
  $("valSens").textContent = cfg.scratch_sens ?? 38;
  if (cfg.inpaint_method) setVal("selInpaint", cfg.inpaint_method);

  const dOn = cfg.denoise_method && cfg.denoise_method !== "关闭" && Number(cfg.denoise_strength) > 0;
  setChk("chkDenoiseOn", dOn);
  if (dOn) setVal("selDenoise", cfg.denoise_method);
  setVal("slDenoise", cfg.denoise_strength ?? 45);
  $("valDenoise").textContent = cfg.denoise_strength ?? 45;

  const bOn = cfg.deblur_method && cfg.deblur_method !== "关闭" && Number(cfg.deblur_strength) > 0;
  setChk("chkDeblurOn", bOn);
  if (bOn) setVal("selDeblur", cfg.deblur_method);
  setVal("slDeblur", cfg.deblur_strength ?? 45);
  $("valDeblur").textContent = cfg.deblur_strength ?? 45;

  const colOn = cfg.color_method && cfg.color_method !== "关闭" && Number(cfg.color_strength) > 0;
  setChk("chkColorOn", colOn);
  if (colOn) setVal("selColor", cfg.color_method);
  setVal("slColor", cfg.color_strength ?? 65);
  $("valColor").textContent = cfg.color_strength ?? 65;
}

/* ==================== 画布渲染引擎（拉帘 / 并排 / 放大镜） ==================== */
function fitSize(srcW, srcH, boxW, boxH) {
  const r = srcW / Math.max(1, srcH);
  const br = boxW / Math.max(1, boxH);
  if (r >= br) {
    return { w: Math.max(10, Math.floor(boxW)), h: Math.max(10, Math.floor(boxW / r)) };
  }
  return { w: Math.max(10, Math.floor(boxH * r)), h: Math.max(10, Math.floor(boxH)) };
}

function renderSplitCanvas() {
  if (!state.imgOrig || !state.imgResult) return;
  const stage = $("splitStage");
  const maxW = Math.max(200, stage.clientWidth - 4);
  const maxH = Math.max(200, stage.clientHeight - 4);
  const { w, h } = fitSize(state.imgW, state.imgH, maxW, maxH);

  const c = $("splitCanvas");
  const dpr = window.devicePixelRatio || 1;
  c.width = Math.round(w * dpr);
  c.height = Math.round(h * dpr);
  c.style.width = `${w}px`;
  c.style.height = `${h}px`;

  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  if (state.spaceHeld) {
    ctx.drawImage(state.imgOrig, 0, 0, w, h);
    return;
  }

  const splitX = Math.round(w * state.splitRatio);
  // 右半：修复结果
  ctx.drawImage(state.imgResult, 0, 0, w, h);

  // 左半：受损原图
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, splitX, h);
  ctx.clip();
  ctx.drawImage(state.imgOrig, 0, 0, w, h);
  ctx.restore();

  // 分割白线 + 居中圆形手柄
  ctx.strokeStyle = "rgba(255,255,255,0.92)";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, h);
  ctx.stroke();

  // 居中亮白圆形拉帘手柄
  const cy = h / 2;
  ctx.save();
  ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
  ctx.strokeStyle = "rgba(15, 23, 42, 0.16)";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.arc(splitX, cy, 15, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 1.7;
  ctx.beginPath();
  ctx.moveTo(splitX - 3.5, cy - 4);
  ctx.lineTo(splitX - 7.5, cy);
  ctx.lineTo(splitX - 3.5, cy + 4);
  ctx.moveTo(splitX + 3.5, cy - 4);
  ctx.lineTo(splitX + 7.5, cy);
  ctx.lineTo(splitX + 3.5, cy + 4);
  ctx.stroke();
  ctx.restore();

  // 左右轻盈亮白角标
  drawCornerPill(ctx, 12, 12, "受损原图", "rgba(255,255,255,0.88)", "#0f172a");
  const ckLabel = state.checkpoints[state.activeCkptIdx]?.label || "修复结果";
  const rightPillW = Math.min(180, ckLabel.length * 10 + 22);
  drawCornerPill(ctx, w - rightPillW - 12, 12, ckLabel, "rgba(255,255,255,0.92)", "#1d4ed8", rightPillW);
}

function drawCornerPill(ctx, x, y, text, bg, textColor = "#0f172a", fixedW = null) {
  ctx.save();
  ctx.font = "600 11.5px -apple-system, 'Microsoft YaHei UI', sans-serif";
  const w = fixedW || Math.ceil(ctx.measureText(text).width + 20);
  const h = 24;
  ctx.fillStyle = bg;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 12);
  ctx.fill();
  ctx.strokeStyle = "rgba(15,23,42,0.12)";
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = textColor;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x + w / 2, y + h / 2 + 0.5);
  ctx.restore();
}

function renderSideCanvases() {
  if (!state.imgOrig || !state.imgResult) return;
  const lp = $("leftPane");
  const rp = $("rightPane");
  const maxW = Math.max(160, lp.clientWidth - 20);
  const maxH = Math.max(160, lp.clientHeight - 20);
  const { w, h } = fitSize(state.imgW, state.imgH, maxW, maxH);
  const dpr = window.devicePixelRatio || 1;

  // 左画布（受损图 + 可选红掩膜 + 手绘掩膜）
  const lc = $("leftCanvas");
  lc.width = Math.round(w * dpr);
  lc.height = Math.round(h * dpr);
  lc.style.width = `${w}px`;
  lc.style.height = `${h}px`;
  const lctx = lc.getContext("2d");
  lctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  lctx.drawImage(state.imgOrig, 0, 0, w, h);

  if ($("chkShowMask").checked && state.imgMaskOverlay) {
    lctx.drawImage(state.imgMaskOverlay, 0, 0, w, h);
  }
  if (state.hasManualMask) {
    lctx.save();
    lctx.globalAlpha = 0.68;
    lctx.drawImage(state.manualMaskCanvas, 0, 0, w, h);
    lctx.restore();
  }

  // 右画布（修复结果 / 空格瞬切原图）
  const rc = $("rightCanvas");
  rc.width = Math.round(w * dpr);
  rc.height = Math.round(h * dpr);
  rc.style.width = `${w}px`;
  rc.style.height = `${h}px`;
  const rctx = rc.getContext("2d");
  rctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  rctx.drawImage(state.spaceHeld ? state.imgOrig : state.imgResult, 0, 0, w, h);
}

function renderAllCanvases() {
  if (state.mode === "split") {
    renderSplitCanvas();
  } else {
    renderSideCanvases();
  }
}

/* ==================== 2.5× 同步局部放大镜 ==================== */
function updateLoupes(nx, ny, visible) {
  const ll = $("loupeLeft");
  const lr = $("loupeRight");
  if (!visible || state.mode !== "loupe" || !state.imgOrig || !state.imgResult) {
    ll.classList.remove("show");
    lr.classList.remove("show");
    return;
  }
  ll.classList.add("show");
  lr.classList.add("show");

  const cropSize = 62;
  const sx = Math.max(0, Math.min(state.imgW - cropSize, Math.round(nx * state.imgW - cropSize / 2)));
  const sy = Math.max(0, Math.min(state.imgH - cropSize, Math.round(ny * state.imgH - cropSize / 2)));

  for (const [cid, img] of [["loupeLeftCanvas", state.imgOrig], ["loupeRightCanvas", state.imgResult]]) {
    const ctx = $(cid).getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, 156, 156);
    ctx.drawImage(img, sx, sy, cropSize, cropSize, 0, 0, 156, 156);
  }
}

/* ==================== 手绘掩膜画笔交互 ==================== */
function initManualMaskCanvas(w, h) {
  state.manualMaskCanvas.width = w;
  state.manualMaskCanvas.height = h;
  const ctx = state.manualMaskCanvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  state.hasManualMask = false;
}

function paintManualStroke(p0, p1) {
  const ctx = state.manualMaskCanvas.getContext("2d");
  const r = Number($("slBrush").value);
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = r * 2;
  if (state.drawTool === "eraser") {
    ctx.globalCompositeOperation = "destination-out";
    ctx.strokeStyle = "rgba(0,0,0,1)";
  } else {
    ctx.globalCompositeOperation = "source-over";
    ctx.strokeStyle = "#ff453a";
  }
  ctx.beginPath();
  ctx.moveTo(p0.x, p0.y);
  ctx.lineTo(p1.x, p1.y);
  ctx.stroke();
  ctx.restore();
  state.hasManualMask = true;
  renderSideCanvases();
}

function exportManualMaskDataUrl() {
  if (!state.hasManualMask) return "";
  return state.manualMaskCanvas.toDataURL("image/png");
}

/* ==================== 指标 HUD 与滑出抽屉更新 ==================== */
function updateMetricsUI(m0, m1) {
  if (!m0 || !m1) return;

  if (m0.PSNR !== undefined && m1.PSNR !== undefined) {
    const dp = m1.PSNR - m0.PSNR;
    $("hudPsnr").textContent = `${m1.PSNR.toFixed(2)} dB`;
    const dpEl = $("hudPsnrDelta");
    dpEl.style.display = "inline-block";
    dpEl.textContent = `${dp >= 0 ? "+" : ""}${dp.toFixed(2)}`;
    dpEl.className = `hud-delta ${dp >= 0 ? "pos" : "neg"}`;
    $("hudSsim").textContent = m1.SSIM.toFixed(3);
    const dePct = (1 - m1.DeltaE2000 / Math.max(0.01, m0.DeltaE2000)) * 100;
    $("hudColor").textContent = `ΔE ${m1.DeltaE2000.toFixed(1)} (${dePct >= 0 ? "↓" : "↑"}${Math.abs(dePct).toFixed(0)}%)`;
  } else {
    $("hudPsnr").textContent = "无参考";
    $("hudPsnrDelta").style.display = "none";
    $("hudSsim").textContent = "—";
    $("hudColor").textContent = `K ${m1.ColorCast_K.toFixed(2)}`;
  }

  const ec0 = m0.EdgeClarity ?? 0;
  const ec1 = m1.EdgeClarity ?? 0;
  const dec = ec1 - ec0;
  $("hudClarity").textContent = ec1.toFixed(1);
  const dcEl = $("hudClarityDelta");
  dcEl.style.display = "inline-block";
  dcEl.textContent = `${dec >= 0 ? "+" : ""}${dec.toFixed(1)}`;
  dcEl.className = `hud-delta ${ec1 >= ec0 * 0.85 ? "pos" : "neg"}`;

  // 抽屉 KPI 卡片
  const kpis = [
    {
      t: "PSNR 峰值信噪比 ↑",
      v: m1.PSNR !== undefined ? `${m0.PSNR.toFixed(2)} → ${m1.PSNR.toFixed(2)} dB` : "无参考原图",
      d: m1.PSNR !== undefined ? `${(m1.PSNR - m0.PSNR >= 0 ? "+" : "") + (m1.PSNR - m0.PSNR).toFixed(2)} dB` : "可导入原图",
      ok: m1.PSNR !== undefined ? m1.PSNR >= m0.PSNR : true,
    },
    {
      t: "SSIM 结构相似性 ↑",
      v: m1.SSIM !== undefined ? `${m0.SSIM.toFixed(3)} → ${m1.SSIM.toFixed(3)}` : "无参考模式",
      d: m1.SSIM !== undefined ? `${(m1.SSIM - m0.SSIM >= 0 ? "+" : "") + (m1.SSIM - m0.SSIM).toFixed(3)}` : "—",
      ok: m1.SSIM !== undefined ? m1.SSIM >= m0.SSIM : true,
    },
    {
      t: "抗噪边缘清晰度 ↑",
      v: `${ec0.toFixed(1)} → ${ec1.toFixed(1)}`,
      d: `${dec >= 0 ? "+" : ""}${dec.toFixed(1)}`,
      ok: ec1 >= ec0 * 0.85,
    },
    {
      t: "色差 ΔE2000 / 色偏 K ↓",
      v: m1.DeltaE2000 !== undefined ? `ΔE ${m0.DeltaE2000.toFixed(1)} → ${m1.DeltaE2000.toFixed(1)}` : `K ${m0.ColorCast_K.toFixed(2)} → ${m1.ColorCast_K.toFixed(2)}`,
      d: m1.DeltaE2000 !== undefined ? `${(m1.DeltaE2000 - m0.DeltaE2000).toFixed(1)}` : `${(m1.ColorCast_K - m0.ColorCast_K).toFixed(2)}`,
      ok: m1.DeltaE2000 !== undefined ? m1.DeltaE2000 <= m0.DeltaE2000 : m1.ColorCast_K <= m0.ColorCast_K,
    },
  ];
  $("drawerKpis").innerHTML = kpis.map(k => `
    <div class="kpi-box">
      <div class="kpi-top">
        <span>${k.t}</span>
        <span class="hud-delta ${k.ok ? "pos" : "neg"}">${k.d}</span>
      </div>
      <div class="kpi-num">${k.v}</div>
    </div>
  `).join("");

  const rows = [
    ["PSNR (dB) ↑", "PSNR", true, 2],
    ["SSIM 结构相似性 ↑", "SSIM", true, 4],
    ["MAE 平均绝对误差 ↓", "MAE", false, 2],
    ["RMSE 均方根误差 ↓", "RMSE", false, 2],
    ["ΔE2000 色差 ↓", "DeltaE2000", false, 2],
    ["抗噪边缘清晰度 ↑", "EdgeClarity", true, 1],
    ["NSS 自然度评分 ↓", "NSS_Score", false, 2],
    ["色偏因子 K ↓", "ColorCast_K", false, 3],
  ];
  $("metricsTbody").innerHTML = rows.map(([label, key, up, decs]) => {
    const getV = (m) => key === "RMSE" ? (m.MSE !== undefined ? Math.sqrt(m.MSE) : undefined) : m[key];
    const v0 = getV(m0), v1 = getV(m1);
    if (v0 === undefined || v1 === undefined) {
      return `<tr><td>${label}</td><td style="color:var(--text-muted)">—</td><td style="color:var(--text-muted)">—</td><td style="color:var(--text-muted)">—</td></tr>`;
    }
    const d = v1 - v0;
    const good = up ? d >= -1e-4 : d <= 1e-4;
    return `<tr>
      <td>${label}</td>
      <td>${v0.toFixed(decs)}</td>
      <td style="font-weight:600">${v1.toFixed(decs)}</td>
      <td><span class="hud-delta ${good ? "pos" : "neg"}">${d >= 0 ? "+" : ""}${d.toFixed(decs)}</span></td>
    </tr>`;
  }).join("");
}

/* ==================== 后端桥接调用 ==================== */
async function hydrateResultPayload(payload, resetManual = false) {
  if (!payload || payload.status === "error") {
    showToast(payload?.message || "操作失败");
    return;
  }
  state.lastPayload = payload;
  if (payload.preset_config) {
    applyConfigToUI(payload.preset_config);
  }
  if (payload.origin_label) {
    $("leftTag").textContent = `受损原图 · ${payload.origin_label}`;
  }

  state.imgOrig = await loadImageObj(payload.orig_url);
  state.imgResult = await loadImageObj(payload.final_url);
  state.imgMaskOverlay = await loadImageObj(payload.mask_overlay_url);
  state.imgW = payload.width || state.imgOrig.naturalWidth;
  state.imgH = payload.height || state.imgOrig.naturalHeight;

  if (resetManual) {
    initManualMaskCanvas(state.imgW, state.imgH);
  }

  state.checkpoints = payload.checkpoints || [];
  state.activeCkptIdx = payload.best_ckpt_idx !== undefined
    ? payload.best_ckpt_idx
    : Math.max(0, state.checkpoints.length - 1);

  const sel = $("ckptSelect");
  sel.innerHTML = state.checkpoints.map((c, i) =>
    `<option value="${i}">${c.label}${i > 0 ? ` (${Math.round(c.elapsed_ms)}ms)` : ""}</option>`
  ).join("");
  sel.value = String(state.activeCkptIdx);

  $("rightTag").textContent = state.checkpoints[state.activeCkptIdx]?.label || "修复结果";
  updateMetricsUI(state.checkpoints[0]?.metrics, state.checkpoints[state.activeCkptIdx]?.metrics);

  // 更新抽屉内的诊断与 Agent 轨迹
  $("diagJsonBlock").textContent = JSON.stringify(payload.diagnosis_initial || {}, null, 2);
  $("agentJsonBlock").textContent = JSON.stringify({
    total_elapsed_ms: payload.total_elapsed_ms,
    tool_call_sequence: payload.tool_logs || [],
    registered_mcp_tools: payload.mcp_tools || [],
  }, null, 2);

  setDirty(false);
  renderAllCanvases();
}

async function callLoadDemo(demo, kind, level) {
  if (!window.pywebview?.api) return;
  state.demo = demo; state.kind = kind; state.level = level;
  $("demoBtnLabel").textContent = `${demo} · ${level}`;
  renderDemoPopChips();
  setLoading(true);
  try {
    const res = await window.pywebview.api.load_demo(demo, kind, level);
    await hydrateResultPayload(res, true);
  } finally {
    setLoading(false);
  }
}

async function callRunPipeline() {
  if (!window.pywebview?.api || state.busy) return;
  setLoading(true);
  try {
    const cfg = collectConfig();
    const res = await window.pywebview.api.apply_pipeline(cfg, exportManualMaskDataUrl());
    await hydrateResultPayload(res, false);
    showToast(`修复完成 · 耗时 ${Math.round(res.total_elapsed_ms)} ms`);
  } finally {
    setLoading(false);
  }
}

async function callAutoDiagnose() {
  if (!window.pywebview?.api || state.busy) return;
  setLoading(true);
  try {
    const res = await window.pywebview.api.auto_diagnose_and_run();
    await hydrateResultPayload(res, false);
    if (res.diagnosis_reasons?.length) {
      $("diagJsonBlock").textContent =
        "=== 智能诊断推荐理由 ===\n" +
        res.diagnosis_reasons.map(r => "• " + r).join("\n") +
        "\n\n=== 原始定量诊断 JSON ===\n" +
        JSON.stringify(res.diagnosis_initial || {}, null, 2);
    }
    showToast("已完成定量诊断并自动应用最优参数");
  } finally {
    setLoading(false);
  }
}

/* ==================== 样例弹出菜单渲染 ==================== */
let catalogDemos = ["海岸灯塔", "彩椒", "摄影师", "城市街景", "高清人像", "植物园"];
let catalogKinds = ["划痕与霉斑", "泛黄与褪色", "混合噪声", "失焦模糊", "复合混合损伤"];
let catalogLevels = ["轻度", "中度", "重度"];

function renderDemoPopChips() {
  const mk = (id, list, cur, onClick) => {
    $(id).innerHTML = list.map(item =>
      `<button class="chip ${item === cur ? "selected" : ""}">${item}</button>`
    ).join("");
    Array.from($(id).children).forEach((btn, idx) => {
      btn.onclick = () => onClick(list[idx]);
    });
  };
  mk("demoChips", catalogDemos, state.demo, (v) => callLoadDemo(v, state.kind, state.level));
  mk("kindChips", catalogKinds, state.kind, (v) => callLoadDemo(state.demo, v, state.level));
  mk("levelChips", catalogLevels, state.level, (v) => callLoadDemo(state.demo, state.kind, v));
}

function closeAllPopovers() {
  $("demoPopover").classList.remove("open");
  $("exportPopover").classList.remove("open");
}

function switchViewMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".seg-btn").forEach(b => b.classList.toggle("active", b.dataset.mode === mode));
  if (mode === "split") {
    $("splitStage").classList.remove("hidden");
    $("sideStage").classList.remove("visible");
    updateLoupes(0, 0, false);
  } else {
    $("splitStage").classList.add("hidden");
    $("sideStage").classList.add("visible");
    if (mode !== "loupe") updateLoupes(0, 0, false);
  }
  renderAllCanvases();
}

function setBrushTool(tool) {
  state.drawTool = state.drawTool === tool ? "none" : tool;
  $("btnBrush").classList.toggle("active-tool", state.drawTool === "brush");
  $("btnEraser").classList.toggle("active-tool", state.drawTool === "eraser");
  if (state.drawTool !== "none") {
    switchViewMode("side");
    $("leftCanvas").style.cursor = "crosshair";
    showToast(state.drawTool === "brush" ? "画笔已激活：在左侧原图涂抹破损区域" : "橡皮擦已激活：擦除多余手选区域");
  } else {
    $("leftCanvas").style.cursor = "default";
  }
}

/* ==================== 事件绑定与初始化 ==================== */
/* ==================== Agent 面板与 API 配置逻辑 ==================== */
let llmPresetsCache = {
  deepseek: { short_label: "DeepSeek", base_url: "https://api.deepseek.com", default_model: "deepseek-chat", models: ["deepseek-chat", "deepseek-reasoner"], requires_key: true },
  qwen: { short_label: "通义千问", base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1", default_model: "qwen-plus", models: ["qwen-plus", "qwen-max", "qwen-turbo", "qwen3-235b-a22b"], requires_key: true },
  zhipu: { short_label: "智谱 GLM", base_url: "https://open.bigmodel.cn/api/paas/v4", default_model: "glm-4-plus", models: ["glm-4-plus", "glm-4-flash", "glm-4.5"], requires_key: true },
  moonshot: { short_label: "Kimi", base_url: "https://api.moonshot.cn/v1", default_model: "kimi-k2-0711-preview", models: ["kimi-k2-0711-preview", "moonshot-v1-8k"], requires_key: true },
  doubao: { short_label: "豆包 Ark", base_url: "https://ark.cn-beijing.volces.com/api/v3", default_model: "doubao-seed-1-6-250615", models: ["doubao-seed-1-6-250615", "doubao-1-5-pro-32k-250115"], requires_key: true },
  siliconflow: { short_label: "SiliconFlow", base_url: "https://api.siliconflow.cn/v1", default_model: "deepseek-ai/DeepSeek-V3", models: ["deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-R1", "Qwen/Qwen2.5-72B-Instruct"], requires_key: true },
  openai: { short_label: "OpenAI 兼容", base_url: "https://api.openai.com/v1", default_model: "gpt-4o-mini", models: ["gpt-4o-mini", "gpt-4o", "o3-mini"], requires_key: true },
  gemini: { short_label: "Gemini", base_url: "https://generativelanguage.googleapis.com/v1beta/openai/", default_model: "gemini-2.5-flash", models: ["gemini-2.5-flash", "gemini-2.5-pro"], requires_key: true },
  ollama: { short_label: "本地 Ollama", base_url: "http://127.0.0.1:11434/v1", default_model: "qwen2.5:14b", models: ["qwen2.5:14b", "deepseek-r1:14b", "llama3.1:8b"], requires_key: false },
  custom: { short_label: "自定义模型", base_url: "", default_model: "", models: [], requires_key: true },
};

function populateLlmModelDatalist(models) {
  const dl = $("llmModelList");
  if (!dl) return;
  dl.innerHTML = (models || []).map(m => `<option value="${m}"></option>`).join("");
}

function populateInpaintModelDatalist(models) {
  const dl = $("inpaintModelList");
  if (!dl) return;
  dl.innerHTML = (models || []).map(m => `<option value="${m}"></option>`).join("");
}

let inpaintPresetsCache = {
  openai_compat: { base_url: "https://api.openai.com/v1", model: "gpt-image-1" },
  siliconflow: { base_url: "https://api.siliconflow.cn/v1", model: "black-forest-labs/FLUX.1-Fill-dev" },
  dashscope: { base_url: "https://dashscope.aliyuncs.com/api/v1/services/aigc/image2image/image-synthesis", model: "wanx2.1-imageedit" },
  custom: { base_url: "", model: "" },
};

async function refreshApiStatus() {
  if (!window.pywebview?.api) return;
  const cfg = await window.pywebview.api.get_agent_config();
  if (cfg.llm_presets) llmPresetsCache = cfg.llm_presets;
  if (cfg.inpaint_presets) inpaintPresetsCache = cfg.inpaint_presets;

  const llmLive = Boolean(cfg.has_llm ?? cfg.has_deepseek);
  const provLabel = cfg.provider_label || "大模型";
  const vlmSuffix = cfg.has_vlm ? " + 视觉看图" : "";
  $("apiDot").classList.toggle("live", llmLive);
  $("apiStatusText").textContent = llmLive
    ? `${provLabel} · ${cfg.model}${vlmSuffix}`
    : "离线仿真 · 点击配置模型 API";
  if ($("selLlmProvider")) $("selLlmProvider").value = cfg.llm_provider || "deepseek";
  $("inpBaseUrl").value = cfg.base_url || "https://api.deepseek.com";
  $("inpModel").value = cfg.model || "deepseek-chat";
  $("inpApiKey").value = cfg.api_key_masked || "";
  const curPreset = llmPresetsCache[cfg.llm_provider || "deepseek"];
  if (curPreset?.models) populateLlmModelDatalist(curPreset.models);
  $("inpVlmUrl").value = cfg.vlm_base_url || "";
  $("inpVlmModel").value = cfg.vlm_model || "";

  // 同步可选 Stage 7 局部 AI 语义精修配置
  if ($("chkEnableLocalInpaint")) $("chkEnableLocalInpaint").checked = Boolean(cfg.enable_local_ai_inpaint);
  if ($("chkAgentLocalAi")) $("chkAgentLocalAi").checked = Boolean(cfg.enable_local_ai_inpaint);
  if ($("selInpaintProvider")) $("selInpaintProvider").value = cfg.inpaint_api_provider || "openai_compat";
  if ($("inpInpaintKey")) $("inpInpaintKey").value = cfg.inpaint_key_masked || "";
  if ($("inpInpaintUrl")) $("inpInpaintUrl").value = cfg.inpaint_base_url || "https://api.openai.com/v1";
  if ($("inpInpaintModel")) $("inpInpaintModel").value = cfg.inpaint_model || "gpt-image-1";
  if ($("s7ManualStatus")) {
    $("s7ManualStatus").textContent = cfg.has_local_inpaint ? "接口就绪" : "未配置";
    $("s7ManualStatus").classList.toggle("ready", Boolean(cfg.has_local_inpaint));
  }
}

async function callRunLocalAiRefine(hintText = "") {
  if (!window.pywebview?.api || state.busy) return;
  const manualMaskUrl = exportManualMaskUrl();
  setLoading(true);
  try {
    const res = await window.pywebview.api.run_local_ai_refine(hintText, manualMaskUrl);
    if (res.status === "error") {
      showToast(res.message || "局部 AI 精修失败", 4000);
      return;
    }
    await hydrateResultPayload(res, false);
    showToast(`Stage 7 局部语义精修完成（仅重绘 ${res.edited_area_pct}% 局部区域 · ${Math.round(res.total_elapsed_ms)} ms）`, 3600);
  } finally {
    setLoading(false);
  }
}

function renderAgentTimeline(payload) {
  const wrap = $("agentTimeline");
  const isLive = payload.agent_mode === "llm_live" || payload.agent_mode === "deepseek_live";
  const vlmTag = payload.agent_vlm ? ` + 视觉 ${payload.agent_vlm}` : "";
  const modeTag = isLive
    ? `大模型在线推理（${payload.agent_provider || "LLM"} · ${payload.agent_model || ""}${vlmTag}）`
    : "离线仿真校验（配置任意兼容模型 API 后切换在线推理）";
  const usage = payload.llm_usage || {};
  let html = `<div class="agent-summary-card">
    <div style="font-weight:700;margin-bottom:4px;color:var(--accent-text)">${modeTag}</div>
    <div>${payload.agent_summary || ""}</div>
    ${usage.calls ? `<div style="margin-top:4px;font-size:10.5px;color:var(--text-muted)">LLM 调用 ${usage.calls} 次 · Tokens: ${usage.prompt_tokens + usage.completion_tokens}</div>` : ""}
  </div>`;

  for (const item of (payload.agent_timeline || [])) {
    let sub = "";
    const d = item.detail;
    if (item.agent === "Orchestrator" && d?.user_goal_summary) {
      sub = `目标：${d.user_goal_summary}`;
    } else if (item.agent === "Diagnosis" && d?.degradation_summary) {
      sub = d.degradation_summary + (d.vlm_observation ? `<br><span style="color:var(--accent-text)">👁 VLM看图：${d.vlm_observation}</span>` : "");
    } else if (item.agent === "RAG" && Array.isArray(d)) {
      sub = d.map(x => x.source).join(" / ");
    } else if (item.agent === "Planner" && d?.reasoning) {
      sub = d.reasoning;
    } else if (item.agent === "Executor" && d?.params) {
      const m = d.metrics || {};
      sub = `参数: ${JSON.stringify(d.params)}` + (m.PSNR !== undefined ? ` | PSNR ${m.PSNR.toFixed(2)} dB` : ` | 清晰度 ${(m.EdgeClarity || 0).toFixed(1)}`);
    } else if (item.agent === "Evaluator" && d) {
      sub = (d.metrics_analysis || "")
        + (d.vlm_visual_check ? `<br><span style="color:var(--accent-text)">👁 VLM看图质检：${d.vlm_visual_check}</span>` : "")
        + (d.pass === false ? ` → 回滚至 ${d.rollback_to}：${d.improvement_instructions || ""}` : "");
    } else if (typeof d === "string") {
      sub = d;
    } else if (d) {
      sub = JSON.stringify(d).slice(0, 140);
    }
    html += `<div class="tl-item">
      <div class="tl-head">
        <span class="tl-badge ${item.agent}">${item.agent}</span>
        <span class="tl-meta">R${item.round} · ${Math.round(item.elapsed_ms || 0)}ms</span>
      </div>
      <div class="tl-title">${item.title}</div>
      ${sub ? `<div class="tl-sub">${sub}</div>` : ""}
    </div>`;
  }
  wrap.innerHTML = html;
}

async function callRunAgentWorkflow() {
  if (!window.pywebview?.api || state.busy) return;
  const instruction = $("agentInstruction").value.trim();
  const group = $("selPromptGroup").value;
  const maxRounds = group === "group_c" ? 2 : 1;
  setLoading(true);
  $("btnRunAgent").disabled = true;
  $("btnRunAgent").textContent = "4-Agent 自主规划与反思中…";
  try {
    const res = await window.pywebview.api.run_agent_workflow(instruction, group, maxRounds);
    if (res.status === "error") {
      showToast(res.message || "Agent 运行失败", 3500);
      return;
    }
    await hydrateResultPayload(res, false);
    renderAgentTimeline(res);
    showToast(`Agent 修复完成（共 ${res.agent_rounds} 轮 · ${Math.round(res.total_elapsed_ms)} ms）`);
  } finally {
    setLoading(false);
    $("btnRunAgent").disabled = false;
    $("btnRunAgent").textContent = "启动 Agent 自主修复";
  }
}

function bindEvents() {
  if ($("btnToggleTheme")) $("btnToggleTheme").onclick = toggleTheme;

  // 右侧 手动精调 | Agent 助手 切换
  $("tabManualMode").onclick = () => {
    $("tabManualMode").classList.add("active");
    $("tabAgentMode").classList.remove("active");
    $("manualPanel").classList.remove("hidden");
    $("agentPanel").classList.remove("visible");
  };
  $("tabAgentMode").onclick = () => {
    $("tabAgentMode").classList.add("active");
    $("tabManualMode").classList.remove("active");
    $("manualPanel").classList.add("hidden");
    $("agentPanel").classList.add("visible");
    refreshApiStatus();
  };

  document.querySelectorAll(".q-chip").forEach(btn => {
    btn.onclick = () => { $("agentInstruction").value = btn.dataset.text; };
  });
  $("btnRunAgent").onclick = callRunAgentWorkflow;

  // API 设置弹窗（打开时自动静默检测可用模型列表，无需手动查模型名）
  const openApiModal = async () => {
    await refreshApiStatus();
    $("apiModalBackdrop").classList.add("open");
    $("apiModal").classList.add("open");
    autoDetectLlmModels(true);
    autoDetectInpaintModels(true);
  };
  const closeApiModal = () => {
    $("apiModalBackdrop").classList.remove("open");
    $("apiModal").classList.remove("open");
  };
  $("btnOpenApiModal").onclick = openApiModal;
  if ($("btnManualOpenApi")) $("btnManualOpenApi").onclick = openApiModal;
  $("btnCloseApiModal").onclick = closeApiModal;
  $("apiModalBackdrop").onclick = closeApiModal;

  if ($("selLlmProvider")) {
    $("selLlmProvider").onchange = () => {
      const key = $("selLlmProvider").value;
      const p = llmPresetsCache[key];
      if (p) {
        if (p.base_url !== undefined) $("inpBaseUrl").value = p.base_url;
        if (p.default_model !== undefined) $("inpModel").value = p.default_model;
        populateLlmModelDatalist(p.models || []);
        $("inpApiKey").placeholder = p.requires_key === false
          ? "本地 Ollama / vLLM 无需填写 API Key"
          : "sk-xxxxxxxxxxxxxxxx（填入该平台 API Key）";
      }
    };
  }

  if ($("selInpaintProvider")) {
    $("selInpaintProvider").onchange = () => {
      const p = inpaintPresetsCache[$("selInpaintProvider").value];
      if (p) {
        if (p.base_url !== undefined) $("inpInpaintUrl").value = p.base_url;
        if (p.model !== undefined) $("inpInpaintModel").value = p.model;
      }
    };
  }

  const collectApiForm = () => ({
    llm_provider: $("selLlmProvider") ? $("selLlmProvider").value : "deepseek",
    api_key: $("inpApiKey").value.trim(),
    base_url: $("inpBaseUrl").value.trim(),
    model: $("inpModel").value.trim(),
    vlm_api_key: $("inpVlmKey").value.trim(),
    vlm_base_url: $("inpVlmUrl").value.trim(),
    vlm_model: $("inpVlmModel").value.trim(),
    enable_local_ai_inpaint: $("chkEnableLocalInpaint") ? $("chkEnableLocalInpaint").checked : false,
    inpaint_api_provider: $("selInpaintProvider") ? $("selInpaintProvider").value : "openai_compat",
    inpaint_api_key: $("inpInpaintKey") ? $("inpInpaintKey").value.trim() : "",
    inpaint_base_url: $("inpInpaintUrl") ? $("inpInpaintUrl").value.trim() : "",
    inpaint_model: $("inpInpaintModel") ? $("inpInpaintModel").value.trim() : "",
  });

  const autoDetectLlmModels = async (silent = true) => {
    const keyVal = $("inpApiKey").value.trim();
    const isOllama = $("selLlmProvider")?.value === "ollama";
    if (!isOllama && !keyVal) return;
    try {
      const r = await window.pywebview.api.fetch_llm_models(collectApiForm());
      if (r.status === "success" && r.models?.length) {
        populateLlmModelDatalist(r.models);
        if (!silent) showToast(`已自动检测到 ${r.models.length} 个推理模型，可在模型框下拉选择`, 3200);
      } else if (!silent) {
        showToast(`未能自动拉取模型（可手动输入模型名）：${r.message || "接口未开放 /models"}`, 3600);
      }
    } catch (err) {
      if (!silent) showToast(`拉取模型异常: ${err?.message || err}`, 3600);
    }
  };

  const autoDetectInpaintModels = async (silent = true) => {
    const keyVal = $("inpInpaintKey")?.value?.trim();
    if (!keyVal) return;
    try {
      const r = await window.pywebview.api.fetch_inpaint_models(collectApiForm());
      if (r.models?.length) {
        populateInpaintModelDatalist(r.models);
        // 若当前为空、即将下线的 wanx-x-painting、或不在检测出的可用清单里，自动切换并保存为首位推荐模型
        const curM = $("inpInpaintModel")?.value?.trim() || "";
        const shouldAutoSwitch = !curM || curM === "wanx-x-painting" || (!r.from_fallback && !r.models.includes(curM));
        if (shouldAutoSwitch && r.recommended) {
          $("inpInpaintModel").value = r.recommended;
          await window.pywebview.api.save_agent_config(collectApiForm());
          if (!silent) showToast(`${r.message}，已自动选用 ${r.recommended}`, 3600);
        } else if (!silent) {
          showToast(`${r.message}（可在模型框下拉选择）`, 3400);
        }
      } else if (!silent) {
        showToast(`生图模型检测失败: ${r.message || "请手动填写模型名"}`, 3600);
      }
    } catch (err) {
      if (!silent) showToast(`检测生图模型异常: ${err?.message || err}`, 3600);
    }
  };

  // 粘贴/修改 API Key 失去焦点时自动静默检测该平台可用模型
  if ($("inpApiKey")) $("inpApiKey").addEventListener("change", () => autoDetectLlmModels(false));
  if ($("inpInpaintKey")) $("inpInpaintKey").addEventListener("change", () => autoDetectInpaintModels(false));

  if ($("btnFetchModels")) {
    $("btnFetchModels").onclick = async () => {
      $("btnFetchModels").disabled = true;
      $("btnFetchModels").textContent = "拉取中…";
      try {
        await autoDetectLlmModels(false);
        $("inpModel").focus();
      } finally {
        $("btnFetchModels").disabled = false;
        $("btnFetchModels").textContent = "拉取列表";
      }
    };
  }

  if ($("btnFetchInpaintModels")) {
    $("btnFetchInpaintModels").onclick = async () => {
      $("btnFetchInpaintModels").disabled = true;
      $("btnFetchInpaintModels").textContent = "检测中…";
      try {
        await autoDetectInpaintModels(false);
        $("inpInpaintModel").focus();
      } finally {
        $("btnFetchInpaintModels").disabled = false;
        $("btnFetchInpaintModels").textContent = "检测模型";
      }
    };
  }

  if ($("chkAgentLocalAi")) {
    $("chkAgentLocalAi").onchange = async () => {
      const enabled = $("chkAgentLocalAi").checked;
      if ($("chkEnableLocalInpaint")) $("chkEnableLocalInpaint").checked = enabled;
      const r = await window.pywebview.api.save_agent_config({ enable_local_ai_inpaint: enabled });
      await refreshApiStatus();
      if (enabled && !r.config?.has_local_inpaint) {
        showToast("已开启可选 Stage 7：请在「API 设置」中填入图像编辑 API Key 后生效", 3600);
      } else {
        showToast(enabled ? "已开启可选 Stage 7（Agent 将在交叉高损区自动局部精修）" : "已关闭 Stage 7（保持 100% 纯传统 6 阶段模式）");
      }
    };
  }

  if ($("btnManualLocalRefine")) {
    $("btnManualLocalRefine").onclick = () => callRunLocalAiRefine($("inpManualLocalHint")?.value?.trim() || "");
  }
  if ($("btnAgentLocalRefine")) {
    $("btnAgentLocalRefine").onclick = () => callRunLocalAiRefine($("agentInstruction")?.value?.trim() || "");
  }

  $("btnSaveApi").onclick = async () => {
    await window.pywebview.api.save_agent_config(collectApiForm());
    await refreshApiStatus();
    closeApiModal();
    showToast("已保存大模型与局部精修配置");
  };
  $("btnTestApi").onclick = async () => {
    $("btnTestApi").disabled = true;
    $("btnTestApi").textContent = "测试中…";
    try {
      const r = await window.pywebview.api.test_agent_connection(collectApiForm());
      await refreshApiStatus();
      if (r.status === "success") {
        if (r.detected_models?.length) populateLlmModelDatalist(r.detected_models);
        const extra = r.detected_models?.length ? ` · 已发现 ${r.detected_models.length} 个模型` : "";
        showToast(`${r.provider || "模型"} 连接成功 (${r.model} · ${r.elapsed_ms}ms${extra})`, 3400);
      } else {
        showToast(`连接失败: ${r.message}`, 4000);
      }
    } catch (err) {
      showToast(`测试异常: ${err?.message || err}`, 4000);
    } finally {
      $("btnTestApi").disabled = false;
      $("btnTestApi").textContent = "测试推理接口";
    }
  };
  if ($("btnTestInpaintApi")) {
    $("btnTestInpaintApi").onclick = async () => {
      $("btnTestInpaintApi").disabled = true;
      $("btnTestInpaintApi").textContent = "检测中…";
      try {
        const r = await window.pywebview.api.test_local_inpaint_api(collectApiForm());
        await refreshApiStatus();
        if (r.status === "success") {
          if (r.detected_models?.length) {
            populateInpaintModelDatalist(r.detected_models);
            const curM = $("inpInpaintModel")?.value?.trim() || "";
            if ((!curM || curM === "wanx-x-painting") && r.recommended_model) {
              $("inpInpaintModel").value = r.recommended_model;
            }
          }
          const extra = r.detected_models?.length ? ` · 已探测 ${r.detected_models.length} 个可选模型` : "";
          showToast(`${r.message} (${r.model} · ${r.elapsed_ms}ms${extra})`, 3600);
        } else {
          showToast(`图像编辑接口检测失败: ${r.message}`, 4000);
        }
      } catch (err) {
        showToast(`生图接口检测异常: ${err?.message || err}`, 4000);
      } finally {
        $("btnTestInpaintApi").disabled = false;
        $("btnTestInpaintApi").textContent = "测试生图接口";
      }
    };
  }

  // 顶栏弹出菜单
  $("btnDemoPop").onclick = (e) => {
    e.stopPropagation();
    const wasOpen = $("demoPopover").classList.contains("open");
    closeAllPopovers();
    if (!wasOpen) $("demoPopover").classList.add("open");
  };
  $("btnExportPop").onclick = (e) => {
    e.stopPropagation();
    const wasOpen = $("exportPopover").classList.contains("open");
    closeAllPopovers();
    if (!wasOpen) $("exportPopover").classList.add("open");
  };
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".popover")) closeAllPopovers();
  });

  // 视图分段切换
  document.querySelectorAll(".seg-btn").forEach(btn => {
    btn.onclick = () => switchViewMode(btn.dataset.mode);
  });

  // 右侧手风琴展开/折叠
  document.querySelectorAll(".mod-head").forEach(head => {
    head.onclick = () => head.parentElement.classList.toggle("expanded");
  });

  // 滑块与开关变更标记 dirty
  [
    ["slClarity", "valClarity"], ["slSens", "valSens"], ["slDenoise", "valDenoise"],
    ["slDeblur", "valDeblur"], ["slColor", "valColor"], ["slBrush", "valBrush"],
  ].forEach(([sid, vid]) => {
    $(sid).oninput = (e) => {
      $(vid).textContent = e.target.value;
      if (sid !== "slBrush") setDirty(true);
    };
  });

  [
    "chkClarityOn", "chkClarityProtect", "chkAutoScratch", "chkCross",
    "chkDenoiseOn", "chkDeblurOn", "chkColorOn",
    "selInpaint", "selDenoise", "selDeblur", "selColor",
  ].forEach(id => {
    $(id).onchange = () => setDirty(true);
  });

  $("chkShowMask").onchange = () => {
    if ($("chkShowMask").checked && state.mode === "split") switchViewMode("side");
    renderSideCanvases();
  };

  // 画笔控制
  $("btnBrush").onclick = () => setBrushTool("brush");
  $("btnEraser").onclick = () => setBrushTool("eraser");
  $("btnClearMask").onclick = () => {
    initManualMaskCanvas(state.imgW, state.imgH);
    renderSideCanvases();
    setDirty(true);
    showToast("已清空手动涂抹掩膜");
  };

  // 核心操作按钮
  $("btnApply").onclick = callRunPipeline;
  $("btnAutoDiagnose").onclick = callAutoDiagnose;
  $("btnReset").onclick = async () => {
    if (!window.pywebview?.api) return;
    setLoading(true);
    try {
      const res = await window.pywebview.api.reset_preset();
      await hydrateResultPayload(res, true);
      showToast("已恢复当前图像默认预设");
    } finally {
      setLoading(false);
    }
  };

  $("btnOpenPhoto").onclick = async () => {
    if (!window.pywebview?.api) return;
    setLoading(true);
    try {
      const res = await window.pywebview.api.open_external_dialog();
      if (res && res.status !== "cancelled") {
        await hydrateResultPayload(res, true);
        showToast("已导入并完成智能诊断修复");
      }
    } finally {
      setLoading(false);
    }
  };

  $("actSaveResult").onclick = async () => {
    closeAllPopovers();
    const r = await window.pywebview.api.save_result_dialog();
    if (r?.status === "success") showToast(`已保存至 ${r.path}`);
  };
  $("actSaveCompare").onclick = async () => {
    closeAllPopovers();
    const r = await window.pywebview.api.save_compare_dialog();
    if (r?.status === "success") showToast(`对比图已保存至 ${r.path}`);
  };
  $("actLoadRef").onclick = async () => {
    closeAllPopovers();
    setLoading(true);
    try {
      const res = await window.pywebview.api.open_reference_dialog();
      if (res && res.status !== "cancelled") {
        await hydrateResultPayload(res, false);
        showToast("已导入参考原图并解锁全参考指标");
      }
    } finally {
      setLoading(false);
    }
  };

  // 阶段回放切换
  $("ckptSelect").onchange = async (e) => {
    const idx = Number(e.target.value);
    state.activeCkptIdx = idx;
    const ck = state.checkpoints[idx];
    if (!ck) return;
    state.imgResult = await loadImageObj(ck.image_url);
    $("rightTag").textContent = ck.label;
    updateMetricsUI(state.checkpoints[0]?.metrics, ck.metrics);
    renderAllCanvases();
  };

  // 拉帘拖动事件
  const splitBox = $("splitBox");
  const updateSplit = (clientX) => {
    const rect = $("splitCanvas").getBoundingClientRect();
    state.splitRatio = Math.max(0.03, Math.min(0.97, (clientX - rect.left) / Math.max(1, rect.width)));
    renderSplitCanvas();
  };
  splitBox.addEventListener("mousedown", (e) => { state.draggingSplit = true; updateSplit(e.clientX); });
  window.addEventListener("mousemove", (e) => { if (state.draggingSplit) updateSplit(e.clientX); });
  window.addEventListener("mouseup", () => { state.draggingSplit = false; });

  // 左画布手绘涂抹 & 放大镜
  const lc = $("leftCanvas");
  const rc = $("rightCanvas");
  const canvasPt = (canvas, e) => {
    const rect = canvas.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / Math.max(1, rect.width);
    const ny = (e.clientY - rect.top) / Math.max(1, rect.height);
    return { x: nx * state.imgW, y: ny * state.imgH, nx, ny };
  };
  lc.addEventListener("mousedown", (e) => {
    if (state.drawTool !== "none" && state.mode === "side") {
      state.drawing = true;
      const pt = canvasPt(lc, e);
      state.lastDrawPt = pt;
      paintManualStroke(pt, pt);
    }
  });
  lc.addEventListener("mousemove", (e) => {
    const pt = canvasPt(lc, e);
    if (state.drawing && state.lastDrawPt) {
      paintManualStroke(state.lastDrawPt, pt);
      state.lastDrawPt = pt;
      setDirty(true);
    }
    if (state.mode === "loupe") updateLoupes(pt.nx, pt.ny, true);
  });
  rc.addEventListener("mousemove", (e) => {
    if (state.mode === "loupe") {
      const pt = canvasPt(rc, e);
      updateLoupes(pt.nx, pt.ny, true);
    }
  });
  window.addEventListener("mouseup", () => { state.drawing = false; state.lastDrawPt = null; });
  lc.addEventListener("mouseleave", () => updateLoupes(0, 0, false));
  rc.addEventListener("mouseleave", () => updateLoupes(0, 0, false));

  // 空格键瞬切原图对比（Lightroom 同款高频快捷键）
  window.addEventListener("keydown", (e) => {
    if (e.code === "Space" && !e.repeat && !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) {
      e.preventDefault();
      state.spaceHeld = true;
      $("spaceBadge").classList.add("show");
      renderAllCanvases();
    }
  });
  window.addEventListener("keyup", (e) => {
    if (e.code === "Space" && state.spaceHeld) {
      state.spaceHeld = false;
      $("spaceBadge").classList.remove("show");
      renderAllCanvases();
    }
  });

  // 拖拽本地图片直接导入
  const stArea = $("stageArea");
  stArea.addEventListener("dragover", (e) => { e.preventDefault(); stArea.classList.add("drag-over"); });
  stArea.addEventListener("dragleave", () => stArea.classList.remove("drag-over"));
  stArea.addEventListener("drop", async (e) => {
    e.preventDefault();
    stArea.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      setLoading(true);
      try {
        const res = await window.pywebview.api.load_dropped_image(file.name, reader.result);
        await hydrateResultPayload(res, true);
        showToast(`已拖入并诊断：${file.name}`);
      } finally {
        setLoading(false);
      }
    };
    reader.readAsDataURL(file);
  });

  // 评测与 Agent 日志滑出抽屉
  const openDrawer = () => {
    $("drawerBackdrop").classList.add("open");
    $("analyticsDrawer").classList.add("open");
  };
  const closeDrawer = () => {
    $("drawerBackdrop").classList.remove("open");
    $("analyticsDrawer").classList.remove("open");
  };
  $("btnOpenDrawer").onclick = openDrawer;
  $("hudMetricsTrigger").onclick = openDrawer;
  $("btnCloseDrawer").onclick = closeDrawer;
  $("drawerBackdrop").onclick = closeDrawer;

  document.querySelectorAll(".dtab-btn").forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll(".dtab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.dtab;
      ["metrics", "diagnosis", "agent"].forEach(t => {
        $(`dtab-${t}`).style.display = t === target ? "block" : "none";
      });
    };
  });

  window.addEventListener("resize", () => renderAllCanvases());
}

async function bootstrap() {
  bindEvents();
  if (!window.pywebview?.api) return;
  const meta = await window.pywebview.api.get_catalog();
  if (meta?.demos?.length) catalogDemos = meta.demos;
  if (meta?.kinds?.length) catalogKinds = meta.kinds;
  renderDemoPopChips();
  await refreshApiStatus();
  await callLoadDemo(catalogDemos[0], "复合混合损伤", "中度");
}

let _bootstrapped = false;
async function safeBootstrap() {
  if (_bootstrapped) return;
  _bootstrapped = true;
  await bootstrap();
}

if (window.pywebview && window.pywebview.api) {
  safeBootstrap();
} else {
  window.addEventListener("pywebviewready", safeBootstrap);
}
