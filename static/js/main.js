/**
 * Atelier DIP — Frontend Controller
 * Manages image uploads, sample loading, goal-driven dynamic parameters,
 * Fetch API communication with Flask, sequential chaining, and PNG download.
 */

(() => {
  "use strict";

  // -------------------------------------------------------------------------
  // 11 Goal-Driven DIP Catalog
  // -------------------------------------------------------------------------
  const GOALS = [
    {
      id: "grayscale",
      title: "Convert to Grayscale",
      tag: "LUMA",
      methods: [
        {
          op: "grayscale",
          label: "ITU-R BT.601 Luminance (0.299R + 0.587G + 0.114B)",
          note: "Converts RGB channels into single-channel perceptual luminance.",
          params: [],
        },
      ],
    },
    {
      id: "binary",
      title: "Black & White (Binary)",
      tag: "THRESH",
      methods: [
        {
          op: "binary",
          label: "Global Intensity Thresholding",
          note: "Auto-converts RGB to grayscale first. Pixels >= T become 255; < T become 0.",
          params: [
            {
              key: "threshold",
              label: "Threshold (T)",
              type: "range",
              min: 0,
              max: 255,
              step: 1,
              default: 128,
            },
          ],
        },
      ],
    },
    {
      id: "brightness",
      title: "Brighter / Darker",
      tag: "BIAS",
      methods: [
        {
          op: "brightness",
          label: "Linear Intensity Shift",
          note: "Adds a constant bias (-100 to +100) and clips pixel intensities to [0, 255].",
          params: [
            {
              key: "bias",
              label: "Brightness Bias",
              type: "range",
              min: -100,
              max: 100,
              step: 1,
              default: 30,
              format: (v) => (Number(v) > 0 ? `+${v}` : `${v}`),
            },
          ],
        },
      ],
    },
    {
      id: "contrast",
      title: "Improve Contrast",
      tag: "2 METHODS",
      methods: [
        {
          op: "contrast_stretch",
          label: "Contrast Stretching (Min-Max Normalization)",
          note: "Linearly expands the observed [min, max] intensity range to fill [0, 255].",
          params: [],
        },
        {
          op: "hist_eq",
          label: "Histogram Equalization (PDF / CDF Mapping)",
          note: "Computes histogram, PDF, and CDF from scratch; equalizes luminance on RGB images.",
          params: [],
        },
      ],
    },
    {
      id: "gamma",
      title: "Fix Dark / Bright Image",
      tag: "GAMMA",
      methods: [
        {
          op: "gamma",
          label: "Power-Law Gamma Correction",
          note: "s = 255 * (r / 255)^gamma. Values < 1.0 lift shadows; > 1.0 tame highlights.",
          params: [
            {
              key: "gamma",
              label: "Gamma (\u03b3)",
              type: "range",
              min: 0.1,
              max: 3.0,
              step: 0.05,
              default: 0.6,
              format: (v) => Number(v).toFixed(2),
            },
          ],
        },
      ],
    },
    {
      id: "denoise",
      title: "Remove Noise",
      tag: "2 METHODS",
      methods: [
        {
          op: "median",
          label: "Median Filter (Ideal for Salt & Pepper)",
          note: "Sorts local sliding neighborhoods and selects the median intensity.",
          params: [
            {
              key: "ksize",
              label: "Kernel Size",
              type: "segmented",
              options: [
                { value: "3", label: "3 \u00d7 3" },
                { value: "5", label: "5 \u00d7 5" },
              ],
              default: "3",
            },
          ],
        },
        {
          op: "average",
          label: "Average (Mean) Filter",
          note: "Replaces each pixel with the arithmetic mean of its spatial neighborhood.",
          params: [
            {
              key: "ksize",
              label: "Kernel Size",
              type: "segmented",
              options: [
                { value: "3", label: "3 \u00d7 3" },
                { value: "5", label: "5 \u00d7 5" },
              ],
              default: "3",
            },
          ],
        },
      ],
    },
    {
      id: "blur",
      title: "Blur / Smooth",
      tag: "3 METHODS",
      methods: [
        {
          op: "average",
          label: "Spatial Average (Box) Filter",
          note: "Uniform spatial convolution kernel for gentle local smoothing.",
          params: [
            {
              key: "ksize",
              label: "Kernel Size",
              type: "segmented",
              options: [
                { value: "3", label: "3 \u00d7 3" },
                { value: "5", label: "5 \u00d7 5" },
              ],
              default: "5",
            },
          ],
        },
        {
          op: "glpf",
          label: "Gaussian Low-Pass Filter (Frequency FFT)",
          note: "Smooth radial attenuation H(u,v) = exp(-D^2 / (2*D0^2)) with zero ringing.",
          params: [
            {
              key: "d0",
              label: "Cutoff Frequency (D0)",
              type: "range",
              min: 5,
              max: 180,
              step: 1,
              default: 35,
            },
          ],
        },
        {
          op: "blpf",
          label: "Butterworth Low-Pass Filter (Frequency FFT)",
          note: "Configurable roll-off steepness via order n: H = 1 / (1 + (D/D0)^(2n)).",
          params: [
            {
              key: "d0",
              label: "Cutoff Frequency (D0)",
              type: "range",
              min: 5,
              max: 180,
              step: 1,
              default: 35,
            },
            {
              key: "order",
              label: "Butterworth Order (n)",
              type: "range",
              min: 1,
              max: 6,
              step: 1,
              default: 2,
            },
          ],
        },
      ],
    },
    {
      id: "edges",
      title: "Detect Edges",
      tag: "2 METHODS",
      methods: [
        {
          op: "sobel",
          label: "Sobel Gradient Operator (Gx & Gy)",
          note: "Auto-converts to grayscale. Computes sqrt(Gx^2 + Gy^2) directional gradients.",
          params: [],
        },
        {
          op: "laplacian",
          label: "Laplacian Second-Derivative Filter",
          note: "Auto-converts to grayscale. Highlights rapid intensity transitions isotropically.",
          params: [
            {
              key: "variant",
              label: "Kernel Connectivity",
              type: "segmented",
              options: [
                { value: "4-connected", label: "4-Conn" },
                { value: "8-connected", label: "8-Conn" },
              ],
              default: "4-connected",
            },
          ],
        },
      ],
    },
    {
      id: "sharpen",
      title: "Sharpen",
      tag: "FFT",
      methods: [
        {
          op: "butterworth_sharpen",
          label: "Butterworth High-Pass Sharpening",
          note: "High-boost transfer 1 + k * H_hp(u,v) preserves overall tone while crisping edges.",
          params: [
            {
              key: "d0",
              label: "Cutoff Frequency (D0)",
              type: "range",
              min: 5,
              max: 160,
              step: 1,
              default: 35,
            },
            {
              key: "order",
              label: "Butterworth Order (n)",
              type: "range",
              min: 1,
              max: 6,
              step: 1,
              default: 2,
            },
            {
              key: "boost",
              label: "Boost Factor (k)",
              type: "range",
              min: 0.2,
              max: 3.0,
              step: 0.1,
              default: 1.5,
              format: (v) => Number(v).toFixed(1),
            },
          ],
        },
      ],
    },
    {
      id: "frequency",
      title: "Frequency Filters",
      tag: "4 METHODS",
      methods: [
        {
          op: "ilpf",
          label: "Ideal Low-Pass Filter (ILPF)",
          note: "Sharp frequency cutoff passing D(u,v) <= D0; exhibits classic ringing.",
          params: [
            {
              key: "d0",
              label: "Cutoff Frequency (D0)",
              type: "range",
              min: 5,
              max: 180,
              step: 1,
              default: 35,
            },
          ],
        },
        {
          op: "ihpf",
          label: "Ideal High-Pass Filter (IHPF)",
          note: "Sharp high-pass cutoff removing low frequencies inside D0.",
          params: [
            {
              key: "d0",
              label: "Cutoff Frequency (D0)",
              type: "range",
              min: 5,
              max: 180,
              step: 1,
              default: 35,
            },
          ],
        },
        {
          op: "glpf",
          label: "Gaussian Low-Pass Filter (GLPF)",
          note: "Smooth Gaussian attenuation in frequency space with no ringing.",
          params: [
            {
              key: "d0",
              label: "Cutoff Frequency (D0)",
              type: "range",
              min: 5,
              max: 180,
              step: 1,
              default: 35,
            },
          ],
        },
        {
          op: "ghpf",
          label: "Gaussian High-Pass Filter (GHPF)",
          note: "Complementary 1 - H_glpf(u,v) isolating fine edges and textures.",
          params: [
            {
              key: "d0",
              label: "Cutoff Frequency (D0)",
              type: "range",
              min: 5,
              max: 180,
              step: 1,
              default: 35,
            },
          ],
        },
      ],
    },
    {
      id: "segment",
      title: "Separate Objects",
      tag: "2 METHODS",
      methods: [
        {
          op: "edge_morphology",
          label: "Edge Segmentation + Morphological Hole Filling",
          note: "Detects closed contours via Sobel, seals gaps, and fills interior holes via iterative geodesic dilation.",
          params: [
            {
              key: "edge_threshold",
              label: "Edge Sensitivity (T)",
              type: "range",
              min: 10,
              max: 150,
              step: 1,
              default: 35,
            },
          ],
        },
        {
          op: "knn_color",
          label: "KNN Color Segmentation (RGB Clustering)",
          note: "Clusters pixels into K color centroids from scratch using Euclidean RGB distance.",
          params: [
            {
              key: "k",
              label: "Number of Clusters (K)",
              type: "range",
              min: 2,
              max: 12,
              step: 1,
              default: 4,
            },
          ],
        },
      ],
    },
  ];

  // -------------------------------------------------------------------------
  // Application State & DOM References
  // -------------------------------------------------------------------------
  const state = {
    originalBlob: null,
    originalFilename: "image.png",
    originalUrl: null,
    currentResultBlob: null,
    currentResultUrl: null,
    activeGoalId: GOALS[0].id,
    activeMethodIdx: 0,
    paramValues: {},
    pipelineSteps: [],
    isProcessing: false,
  };

  const els = {
    uploadStage: document.getElementById("uploadStage"),
    workspaceStage: document.getElementById("workspaceStage"),
    mastheadActions: document.getElementById("mastheadActions"),
    fileInput: document.getElementById("fileInput"),
    dropZone: document.getElementById("dropZone"),
    browseBtn: document.getElementById("browseBtn"),
    changeImageBtn: document.getElementById("changeImageBtn"),
    resetOriginalBtn: document.getElementById("resetOriginalBtn"),

    goalList: document.getElementById("goalList"),
    methodBlock: document.getElementById("methodBlock"),
    methodSelect: document.getElementById("methodSelect"),
    paramsBlock: document.getElementById("paramsBlock"),
    paramsHeading: document.getElementById("paramsHeading"),
    paramsContainer: document.getElementById("paramsContainer"),
    algorithmNote: document.getElementById("algorithmNote"),

    chainToggle: document.getElementById("chainToggle"),
    applyBtn: document.getElementById("applyBtn"),
    saltPepperBtn: document.getElementById("saltPepperBtn"),
    gaussianNoiseBtn: document.getElementById("gaussianNoiseBtn"),

    pipelineTrail: document.getElementById("pipelineTrail"),
    statusFeedback: document.getElementById("statusFeedback"),

    originalPreview: document.getElementById("originalPreview"),
    originalName: document.getElementById("originalName"),
    originalMeta: document.getElementById("originalMeta"),

    resultPreview: document.getElementById("resultPreview"),
    resultPlaceholder: document.getElementById("resultPlaceholder"),
    resultSubtitle: document.getElementById("resultSubtitle"),
    resultMeta: document.getElementById("resultMeta"),
    loadingOverlay: document.getElementById("loadingOverlay"),
    timingNote: document.getElementById("timingNote"),
    downloadBtn: document.getElementById("downloadBtn"),
  };

  // -------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------
  function getActiveGoal() {
    return GOALS.find((g) => g.id === state.activeGoalId) || GOALS[0];
  }

  function getActiveMethod() {
    const goal = getActiveGoal();
    return goal.methods[state.activeMethodIdx] || goal.methods[0];
  }

  function setStatus(message, isError = false) {
    els.statusFeedback.textContent = message;
    els.statusFeedback.classList.toggle("error", Boolean(isError));
  }

  function setLoading(loading) {
    state.isProcessing = loading;
    els.loadingOverlay.hidden = !loading;
    els.applyBtn.disabled = loading;
    els.saltPepperBtn.disabled = loading;
    els.gaussianNoiseBtn.disabled = loading;
  }

  function renderMetaBadges(container, width, height, mode) {
    container.innerHTML = "";
    const dimBadge = document.createElement("span");
    dimBadge.className = "badge mono";
    dimBadge.textContent = `${width} \u00d7 ${height} px`;

    const modeBadge = document.createElement("span");
    modeBadge.className = "badge mono";
    modeBadge.textContent = mode;

    container.appendChild(dimBadge);
    container.appendChild(modeBadge);
  }

  function renderPipelineTrail() {
    els.pipelineTrail.innerHTML = "";
    const originChip = document.createElement("span");
    originChip.className = "trail-chip trail-origin";
    originChip.textContent = "Original";
    els.pipelineTrail.appendChild(originChip);

    state.pipelineSteps.forEach((stepLabel) => {
      const arrow = document.createElement("span");
      arrow.className = "trail-arrow";
      arrow.textContent = "\u2192";
      els.pipelineTrail.appendChild(arrow);

      const chip = document.createElement("span");
      chip.className = "trail-chip";
      chip.textContent = stepLabel;
      els.pipelineTrail.appendChild(chip);
    });
  }

  async function dataUrlToBlob(dataUrl) {
    const res = await fetch(dataUrl);
    return res.blob();
  }

  function detectClientColorMode(imgEl) {
    try {
      const canvas = document.createElement("canvas");
      const sampleW = Math.min(imgEl.naturalWidth, 128);
      const sampleH = Math.min(imgEl.naturalHeight, 128);
      canvas.width = sampleW;
      canvas.height = sampleH;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(imgEl, 0, 0, sampleW, sampleH);
      const data = ctx.getImageData(0, 0, sampleW, sampleH).data;
      for (let i = 0; i < data.length; i += 4) {
        if (data[i] !== data[i + 1] || data[i + 1] !== data[i + 2]) {
          return "RGB";
        }
      }
      return "Grayscale";
    } catch {
      return "RGB";
    }
  }

  // -------------------------------------------------------------------------
  // Render Goal Selector & Dynamic Parameters
  // -------------------------------------------------------------------------
  function renderGoals() {
    els.goalList.innerHTML = "";
    GOALS.forEach((goal) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "goal-item" + (goal.id === state.activeGoalId ? " active" : "");
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", goal.id === state.activeGoalId ? "true" : "false");

      const titleSpan = document.createElement("span");
      titleSpan.textContent = goal.title;

      const tagSpan = document.createElement("span");
      tagSpan.className = "goal-tag";
      tagSpan.textContent = goal.tag;

      btn.appendChild(titleSpan);
      btn.appendChild(tagSpan);

      btn.addEventListener("click", () => {
        if (state.activeGoalId !== goal.id) {
          state.activeGoalId = goal.id;
          state.activeMethodIdx = 0;
          renderGoals();
          renderMethods();
          renderParams();
        }
      });

      els.goalList.appendChild(btn);
    });
  }

  function renderMethods() {
    const goal = getActiveGoal();
    els.methodSelect.innerHTML = "";

    goal.methods.forEach((m, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = m.label;
      els.methodSelect.appendChild(opt);
    });

    els.methodSelect.value = String(state.activeMethodIdx);
    els.methodBlock.hidden = goal.methods.length <= 1;
  }

  function renderParams() {
    const method = getActiveMethod();
    els.paramsContainer.innerHTML = "";
    els.algorithmNote.textContent = method.note || "";
    state.paramValues = {};

    if (!method.params || method.params.length === 0) {
      els.paramsHeading.textContent = "ALGORITHM NOTES";
      return;
    }

    els.paramsHeading.textContent = "PARAMETERS";

    method.params.forEach((param) => {
      state.paramValues[param.key] = param.default;

      const field = document.createElement("div");
      field.className = "param-field";

      const header = document.createElement("div");
      header.className = "param-header";

      const labelEl = document.createElement("label");
      labelEl.textContent = param.label;

      header.appendChild(labelEl);

      if (param.type === "range") {
        const valueBadge = document.createElement("span");
        valueBadge.className = "param-value";
        const formatFn = param.format || ((v) => String(v));
        valueBadge.textContent = formatFn(param.default);
        header.appendChild(valueBadge);

        const input = document.createElement("input");
        input.type = "range";
        input.className = "editorial-range";
        input.min = String(param.min);
        input.max = String(param.max);
        input.step = String(param.step);
        input.value = String(param.default);
        input.id = `param_${param.key}`;
        labelEl.setAttribute("for", input.id);

        input.addEventListener("input", () => {
          state.paramValues[param.key] = input.value;
          valueBadge.textContent = formatFn(input.value);
        });

        field.appendChild(header);
        field.appendChild(input);
      } else if (param.type === "segmented") {
        const segGroup = document.createElement("div");
        segGroup.className = "segmented-group";

        param.options.forEach((opt) => {
          const segBtn = document.createElement("button");
          segBtn.type = "button";
          segBtn.className =
            "segmented-btn" + (opt.value === String(param.default) ? " active" : "");
          segBtn.textContent = opt.label;
          segBtn.addEventListener("click", () => {
            state.paramValues[param.key] = opt.value;
            segGroup.querySelectorAll(".segmented-btn").forEach((b) => {
              b.classList.toggle("active", b === segBtn);
            });
          });
          segGroup.appendChild(segBtn);
        });

        field.appendChild(header);
        field.appendChild(segGroup);
      }

      els.paramsContainer.appendChild(field);
    });
  }

  // -------------------------------------------------------------------------
  // Image Loading & Workspace Transition
  // -------------------------------------------------------------------------
  function loadSourceImage(blob, displayName) {
    if (state.originalUrl) {
      URL.revokeObjectURL(state.originalUrl);
    }
    state.originalBlob = blob;
    state.originalFilename = displayName || "uploaded-image.png";
    state.originalUrl = URL.createObjectURL(blob);

    els.originalName.textContent = state.originalFilename;
    els.originalPreview.onload = () => {
      const mode = detectClientColorMode(els.originalPreview);
      renderMetaBadges(
        els.originalMeta,
        els.originalPreview.naturalWidth,
        els.originalPreview.naturalHeight,
        mode
      );
    };
    els.originalPreview.src = state.originalUrl;

    resetResultState();

    els.uploadStage.hidden = true;
    els.workspaceStage.hidden = false;
    els.mastheadActions.hidden = false;
    setStatus("Source loaded. Choose a goal and apply an operation.");
  }

  function resetResultState() {
    if (state.currentResultUrl && state.currentResultUrl.startsWith("blob:")) {
      URL.revokeObjectURL(state.currentResultUrl);
    }
    state.currentResultBlob = null;
    state.currentResultUrl = null;
    state.pipelineSteps = [];
    els.chainToggle.checked = false;

    els.resultPreview.hidden = true;
    els.resultPreview.removeAttribute("src");
    els.resultPlaceholder.hidden = false;
    els.resultSubtitle.textContent = "Select a goal and click Apply";
    els.resultMeta.innerHTML = '<span class="badge mono">\u2014 \u00d7 \u2014 px</span><span class="badge mono">\u2014</span>';
    els.timingNote.textContent = "Ready";
    els.downloadBtn.disabled = true;
    els.resetOriginalBtn.disabled = true;
    renderPipelineTrail();
  }

  function handleFileSelected(file) {
    if (!file) return;
    if (!["image/jpeg", "image/jpg", "image/png"].includes(file.type)) {
      setStatus("Please upload a JPG or PNG image file.", true);
      return;
    }
    loadSourceImage(file, file.name);
  }

  async function loadSampleImage(sampleId, title) {
    try {
      const res = await fetch(`/sample/${encodeURIComponent(sampleId)}`);
      if (!res.ok) throw new Error("Could not load sample image.");
      const blob = await res.blob();
      loadSourceImage(blob, `${title} (Sample)`);
    } catch (err) {
      setStatus(err.message || "Failed to fetch sample image.", true);
    }
  }

  // -------------------------------------------------------------------------
  // Processing & Noise Endpoints
  // -------------------------------------------------------------------------
  async function applyCurrentOperation() {
    if (!state.originalBlob || state.isProcessing) return;

    const method = getActiveMethod();
    const useChaining = els.chainToggle.checked && state.currentResultBlob !== null;
    const sourceBlob = useChaining ? state.currentResultBlob : state.originalBlob;

    const formData = new FormData();
    formData.append("image", sourceBlob, state.originalFilename);
    formData.append("operation", method.op);

    Object.entries(state.paramValues).forEach(([k, v]) => {
      formData.append(k, String(v));
    });

    setLoading(true);
    setStatus(`Running ${method.label}\u2026`);

    try {
      const res = await fetch("/process", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Processing request failed.");
      }

      await updateProcessedOutput(data, useChaining);
      setStatus(`Completed: ${data.operation_label}`);
    } catch (err) {
      setStatus(err.message || "An error occurred during processing.", true);
    } finally {
      setLoading(false);
    }
  }

  async function injectNoise(noiseType) {
    if (!state.originalBlob || state.isProcessing) return;

    const useCurrent = els.chainToggle.checked && state.currentResultBlob !== null;
    const sourceBlob = useCurrent ? state.currentResultBlob : state.originalBlob;

    const formData = new FormData();
    formData.append("image", sourceBlob, state.originalFilename);
    formData.append("noise_type", noiseType);

    setLoading(true);
    setStatus("Injecting synthetic test noise\u2026");

    try {
      const res = await fetch("/add-noise", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Failed to add noise.");
      }

      await updateProcessedOutput(data, useCurrent);
      // Automatically enable chaining so user can immediately test Median/Average denoising
      els.chainToggle.checked = true;
      setStatus(`${data.operation_label} applied — Chaining enabled for denoising.`);
    } catch (err) {
      setStatus(err.message || "Could not inject noise.", true);
    } finally {
      setLoading(false);
    }
  }

  async function updateProcessedOutput(data, wasChained) {
    const resultBlob = await dataUrlToBlob(data.image);
    if (state.currentResultUrl && state.currentResultUrl.startsWith("blob:")) {
      URL.revokeObjectURL(state.currentResultUrl);
    }

    state.currentResultBlob = resultBlob;
    state.currentResultUrl = URL.createObjectURL(resultBlob);

    els.resultPlaceholder.hidden = true;
    els.resultPreview.hidden = false;
    els.resultPreview.src = state.currentResultUrl;

    els.resultSubtitle.textContent = data.operation_label;
    renderMetaBadges(els.resultMeta, data.width, data.height, data.mode);
    els.timingNote.textContent = `Processed in ${data.elapsed_ms} ms`;

    els.downloadBtn.disabled = false;
    els.resetOriginalBtn.disabled = false;

    if (wasChained) {
      state.pipelineSteps.push(data.operation_label);
    } else {
      state.pipelineSteps = [data.operation_label];
    }
    renderPipelineTrail();
  }

  function downloadResult() {
    if (!state.currentResultUrl) return;
    const link = document.createElement("a");
    const baseName = state.originalFilename.replace(/\.[^.]+$/, "");
    link.href = state.currentResultUrl;
    link.download = `${baseName}-dip-result.png`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  // -------------------------------------------------------------------------
  // Event Listeners & Init
  // -------------------------------------------------------------------------
  els.browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    els.fileInput.click();
  });

  els.changeImageBtn.addEventListener("click", () => {
    els.fileInput.click();
  });

  els.fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelected(e.target.files[0]);
      e.target.value = "";
    }
  });

  els.dropZone.addEventListener("click", () => els.fileInput.click());
  els.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((evtName) => {
    els.dropZone.addEventListener(evtName, (e) => {
      e.preventDefault();
      els.dropZone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evtName) => {
    els.dropZone.addEventListener(evtName, (e) => {
      e.preventDefault();
      els.dropZone.classList.remove("drag-over");
    });
  });

  els.dropZone.addEventListener("drop", (e) => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files[0]) {
      handleFileSelected(files[0]);
    }
  });

  document.querySelectorAll(".sample-card").forEach((card) => {
    card.addEventListener("click", () => {
      const sampleId = card.getAttribute("data-sample");
      const titleEl = card.querySelector(".sample-title");
      loadSampleImage(sampleId, titleEl ? titleEl.textContent : sampleId);
    });
  });

  els.methodSelect.addEventListener("change", () => {
    state.activeMethodIdx = Number(els.methodSelect.value) || 0;
    renderParams();
  });

  els.applyBtn.addEventListener("click", applyCurrentOperation);
  els.saltPepperBtn.addEventListener("click", () => injectNoise("salt_pepper"));
  els.gaussianNoiseBtn.addEventListener("click", () => injectNoise("gaussian"));

  els.resetOriginalBtn.addEventListener("click", () => {
    resetResultState();
    setStatus("Reset to original source image.");
  });

  els.downloadBtn.addEventListener("click", downloadResult);

  // Initial render
  renderGoals();
  renderMethods();
  renderParams();
})();
