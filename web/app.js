(() => {
  "use strict";

  // ---------------------------------------------------------------------------
  // URL-Backed Shareable State
  // ---------------------------------------------------------------------------
  const params = new URLSearchParams(window.location.search);
  const state = {
    recipe: params.get("recipe") || "all",
    vmode: params.get("vmode") === "formula" ? "formula" : "measured",
    vocab: Number(params.get("vocab")) === 151936 ? 151936 : 248320,
    tokens: [2048, 4096, 8192, 16384].includes(Number(params.get("tokens")))
      ? Number(params.get("tokens"))
      : 8192,
    ckpt: ["s1a_measured", "overfit_lr1e4", "swa_wiseft"].includes(params.get("ckpt"))
      ? params.get("ckpt")
      : "s1a_measured",
    alphaTower: clampNum(parseFloat(params.get("at")), 0, 1, 0.75),
    alphaLm: clampNum(parseFloat(params.get("alm")), 0, 1, 0.90),
    distill: ["offline_topk", "online_gkd", "cross_uld", "mid_cot_nudge"].includes(params.get("distill"))
      ? params.get("distill")
      : "offline_topk",
    module: params.get("mod") || "protocol.py",
    slice: parseInt(params.get("slice"), 10),
    gview: params.get("gview") === "cycle" ? "cycle" : "decode",
    gdepth: params.get("gdepth") === "decode" ? "decode" : "prefill",
    gpilot: ["follow", "wall", "survival"].includes(params.get("gpilot")) ? params.get("gpilot") : "decode",
    dfmodel: ["inkling2_mini", "gemma3_12b", "qwen3_1_7b"].includes(params.get("dfmodel"))
      ? params.get("dfmodel")
      : "inkling2_mini",
    dfview: ["pareto_dev", "pareto_test", "resources"].includes(params.get("dfview"))
      ? params.get("dfview")
      : "pareto_test",
    dfarm: clampInt(parseInt(params.get("dfarm"), 10), 0, 7, 3),
  };

  function clampNum(v, lo, hi, fallback) {
    return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : fallback;
  }
  function clampInt(v, lo, hi, fallback) {
    return Number.isInteger(v) ? Math.min(hi, Math.max(lo, v)) : fallback;
  }

  function syncUrl() {
    const p = new URLSearchParams();
    if (state.recipe !== "all") p.set("recipe", state.recipe);
    if (state.vmode !== "measured") p.set("vmode", state.vmode);
    if (state.vocab !== 248320) p.set("vocab", String(state.vocab));
    if (state.tokens !== 8192) p.set("tokens", String(state.tokens));
    if (state.ckpt !== "s1a_measured") p.set("ckpt", state.ckpt);
    if (Math.abs(state.alphaTower - 0.75) > 0.001) p.set("at", state.alphaTower.toFixed(2));
    if (Math.abs(state.alphaLm - 0.90) > 0.001) p.set("alm", state.alphaLm.toFixed(2));
    if (state.distill !== "offline_topk") p.set("distill", state.distill);
    if (state.module !== "protocol.py") p.set("mod", state.module);
    if (state.slice !== DELIVERY_SLICES.at(-1).id) p.set("slice", String(state.slice));
    if (state.gview !== "decode") p.set("gview", state.gview);
    if (state.gdepth !== "prefill") p.set("gdepth", state.gdepth);
    if (state.gpilot !== "decode") p.set("gpilot", state.gpilot);
    if (state.dfmodel !== "inkling2_mini") p.set("dfmodel", state.dfmodel);
    if (state.dfview !== "pareto_test") p.set("dfview", state.dfview);
    if (state.dfarm !== 3) p.set("dfarm", String(state.dfarm));
    const qs = p.toString();
    const next = window.location.pathname + (qs ? "?" + qs : "") + window.location.hash;
    window.history.replaceState(null, "", next);
  }

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---------------------------------------------------------------------------
  // 1. Interactive 3-Strata System Architecture Schematic (#arch-svg)
  // ---------------------------------------------------------------------------
  const RECIPE_LENSES = {
    all: {
      label: "All 6 Regimes",
      contracts: ["c_leak", "c_shard", "c_parity", "c_valdelta", "c_lib"],
      backends: ["b_cuda_dist", "b_cuda_kern", "b_cuda_wops", "b_cuda_sync", "b_mlx_run", "b_mlx_kern"],
      recipes: ["r_sft", "r_distill", "r_rl", "r_drafter", "r_audio"],
      payload: "Tokens, Bit-Packed Top-K, Cached GDN/KV Shards, or Audio",
      kernel: "chunked_head · shortlist_kl · uld_loss · rnnt_loss · Metal SDPA",
      parity: "vLLM · SGLang · oMLX · Streaming RNNT (< 1e-5 tol)",
      gate: "Primary metric UP & 0 slice breaches vs Step 0",
      caption:
        "All five recipe modules plug into the 5-hook TaskRecipe boundary. Layer 0 contracts and Layer 1 runners execute unchanged whether the batch carries packed token IDs, page-cached 120B hidden-state shards, or multi-lookahead 16 kHz audio.",
    },
    sft: {
      label: "LoRA / Sidecar SFT & SMPO",
      contracts: ["c_leak", "c_shard", "c_parity", "c_valdelta", "c_lib"],
      backends: ["b_cuda_dist", "b_cuda_kern", "b_cuda_wops", "b_mlx_run"],
      recipes: ["r_sft"],
      payload: "Packed [B, L] IDs + exact multi-turn assistant_delta mask",
      kernel: "chunked_head.py (2,048-row tiles, 0 full-logit spike)",
      parity: "vLLM / oMLX LoRA & DeltaSidecar forward check",
      gate: "Multi-domain SFT/SMPO accuracy + [VAL-DELTA] hold guard",
      caption:
        "SFT and Preference (DPO/SMPO) tokenize multi-turn conversations with exact assistant-delta masks, stream through Length-Matched DP groups, compute logprobs in 2,048-row tiles without allocating [B, L, V], and run async CPU EMA -> WiSE-FT.",
    },
    distill: {
      label: "4-Regime Distillation",
      contracts: ["c_leak", "c_shard", "c_parity", "c_valdelta", "c_lib"],
      backends: ["b_cuda_dist", "b_cuda_kern", "b_cuda_wops", "b_cuda_sync", "b_mlx_run"],
      recipes: ["r_distill"],
      payload: "Bit-packed Top-128 logprob shards OR live on-policy prefixes",
      kernel: "shortlist_kl.py (1-GEMM) · uld_loss.py (cross-tokenizer)",
      parity: "Raw /v1/completions token & <think>/to=self boundary parity",
      gate: "Held-out student pass@1 & KL drop with 0 long-ctx regression",
      caption:
        "Covers offline bit-packed Top-K KD (no teacher in training VRAM), online GKD/OPD with vLLM/oMLX rollouts, cross-tokenizer ULD span alignment, and verifier-driven mid-CoT surgical nudge self-distillation.",
    },
    rl: {
      label: "Online RL (GRPO / GSPO)",
      contracts: ["c_leak", "c_parity", "c_valdelta", "c_lib"],
      backends: ["b_cuda_dist", "b_cuda_kern", "b_cuda_wops", "b_cuda_sync"],
      recipes: ["r_rl"],
      payload: "G stochastic rollouts/prompt + deterministic verifier rewards",
      kernel: "chunked_token_logprobs (2.37 GiB @ 40k tok/s) + 0-GiB Ref-KL",
      parity: "19.7 ms GPU delta sync · 0.0 nat post-sync logprob parity",
      gate: "84.7× RLVR climb (DAPO & GSPO) + 0 non-target slice regression",
      caption:
        "Measured on 2× A100-SXM4-40GB: TRL-style unchunked 248K-vocab log_softmax OOMs (>39.5 GiB) at 16K tokens, while myron chunked_token_logprobs runs in 2.37 GiB @ 40,010 tok/s, broadcasts LoRA+DeltaSidecar deltas in 19.7 ms (0.0 nat drift), and computes exact disable_adapters() Ref-KL at 0 GiB extra VRAM.",
    },
    drafter: {
      label: "Zero-KV Drafters (Tether / DFlash2)",
      contracts: ["c_leak", "c_shard", "c_parity", "c_valdelta", "c_lib"],
      backends: ["b_cuda_dist", "b_cuda_kern", "b_mlx_run", "b_mlx_kern"],
      recipes: ["r_drafter"],
      payload: "Random anchors [token[a], MASK×(B-1)] + GDN/Sink-KV/Layer states",
      kernel: "1-GEMM 248K shortlist_kl + Rank-128 TrilinearSelector (2.98 GiB)",
      parity: "0.0 PyTorch-vs-oMLX tau diff + guard_float_activation_dtype",
      gate: "5,873 anchors/s (29.4k slot tok/s) on 24 GB RTX 4090 · 0 B KV",
      caption:
        "Measured on 24 GB RTX 4090 at V = 248,320: unchunked EAGLE/MTP Soft-KL heads OOM (>23.6 GiB) at 1,024 anchors, while myron ZeroKvTetherDrafter runs 2,048 anchors (10,240 slot tokens) in 2.98 GiB @ 5,873 anchors/s with 0.00 B draft KV cache and exports server-ready oMLX safetensors bundles.",
    },
    audio: {
      label: "Streaming Audio & VLM",
      contracts: ["c_leak", "c_shard", "c_parity", "c_valdelta", "c_lib"],
      backends: ["b_cuda_dist", "b_cuda_kern", "b_cuda_wops"],
      recipes: ["r_audio"],
      payload: "16 kHz FLAC + RIR/MUSAN/overlap + lookahead in {0, 3, 6, 13}",
      kernel: ">2^31 INT32-safe CUDA rnnt_loss + 58.6× faster 3D <blank> loss",
      parity: "0.0 loss diff & 2.47e-6 grad err vs torchaudio CUDA rnnt_loss",
      gate: "648.8k mel frames/s ({0,3,6,13} chunks) + 0.0% silence hallucination",
      caption:
        "Measured on 24 GB RTX 4090 (torchaudio 2.11.1+cu132): processes 2.21B-element (>INT32_MAX) joint lattices without overflow, cuts non-speech VRAM 57.6× (58.6× faster) via closed-form u=0 <blank> routing, and drives silence hallucination from 100.0% to 0.0%.",
    },
  };

  function renderArchSvg() {
    const svg = document.getElementById("arch-svg");
    if (!svg) return;
    const lens = RECIPE_LENSES[state.recipe] || RECIPE_LENSES.all;
    const hasC = (id) => lens.contracts.includes(id);
    const hasB = (id) => lens.backends.includes(id);
    const hasR = (id) => lens.recipes.includes(id);

    const contracts = [
      { id: "c_leak", x: 24, w: 132, title: "LeakageGuard", sub: "12-gram · PCM · group" },
      { id: "c_shard", x: 164, w: 136, title: "ShardFormat", sub: "Tokens · Top-K · GDN" },
      { id: "c_parity", x: 308, w: 128, title: "ParityGate", sub: "Train == Serve fwd" },
      { id: "c_valdelta", x: 444, w: 136, title: "ValDeltaGate", sub: "Pareto slice guard" },
      { id: "c_lib", x: 588, w: 128, title: "LibraryBridge", sub: "SHA256 · ml-library" },
    ];

    const cudaNodes = [
      { id: "b_cuda_dist", x: 22, y: 158, w: 198, h: 46, title: "Length-Matched DP & Shards", sub: "DDP/FSDP2/TP · 0ms straggler" },
      { id: "b_cuda_kern", x: 228, y: 158, w: 216, h: 46, title: "Fused CUDA / Triton Kernels", sub: "1-GEMM Shortlist+KL · ULD · RNNT" },
      { id: "b_cuda_wops", x: 22, y: 212, w: 198, h: 46, title: "fp32 Master & Weight Ops", sub: "AdamW · CPU EMA · WiSE-FT" },
      { id: "b_cuda_sync", x: 228, y: 212, w: 216, h: 46, title: "Live Rollout & Delta Sync", sub: "Raw /v1/completions · vLLM/SGLang" },
    ];

    const mlxNodes = [
      { id: "b_mlx_run", x: 472, y: 158, w: 236, h: 46, title: "fp32 Master over oMLX Targets", sub: "Borrowed oQ4e/oQ6e · lockf + memguard" },
      { id: "b_mlx_kern", x: 472, y: 212, w: 236, h: 46, title: "Custom Metal Kernels & Serve A/B", sub: "Zero-copy GDN & Sink-KV · Warm SSD" },
    ];

    const recipes = [
      { id: "r_sft", key: "sft", x: 24, w: 130, title: "sft_pref.py", sub: "LoRA · Sidecar · SMPO" },
      { id: "r_distill", key: "distill", x: 162, w: 136, title: "distill_*.py", sub: "Top-K · GKD · ULD" },
      { id: "r_rl", key: "rl", x: 306, w: 128, title: "rl_grpo.py", sub: "GRPO · GSPO · RLVR" },
      { id: "r_drafter", key: "drafter", x: 442, w: 136, title: "drafter_tether.py", sub: "Tether · DFlash2" },
      { id: "r_audio", key: "audio", x: 586, w: 130, title: "audio_mm.py", sub: "RNNT · ASR RL · VLM" },
    ];

    const boxStyle = (active, accent = "#7df1bf") => ({
      fill: active ? "#183f4c" : "#0e262f",
      stroke: active ? accent : "#2c4a53",
      sw: active ? "1.8" : "1",
      titleFill: active ? "#ffffff" : "#8aa5ad",
      subFill: active ? "#bfe3dc" : "#66828a",
    });

    let out = `
      <rect x="8" y="8" width="724" height="100" rx="8" fill="#0d262f" stroke="#2c4a53" stroke-width="1"/>
      <text x="24" y="29" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" letter-spacing="0.6">LAYER 0 · SHARED CONTRACTS (PURE PYTHON + SAFETENSORS · MAC &amp; LINUX)</text>
    `;

    contracts.forEach((c) => {
      const s = boxStyle(hasC(c.id), "#7df1bf");
      out += `
        <g>
          <rect x="${c.x}" y="40" width="${c.w}" height="54" rx="6" fill="${s.fill}" stroke="${s.stroke}" stroke-width="${s.sw}" shape-rendering="crispEdges"/>
          <text x="${c.x + 9}" y="61" fill="${s.titleFill}" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600">${esc(c.title)}</text>
          <text x="${c.x + 9}" y="80" fill="${s.subFill}" font-family="Public Sans, sans-serif" font-size="9.8">${esc(c.sub)}</text>
        </g>
      `;
    });

    // Connectors Layer 0 -> Layer 1
    out += `
      <line x1="230" y1="108" x2="230" y2="126" stroke="#53cbb8" stroke-width="1.6" shape-rendering="crispEdges"/>
      <line x1="590" y1="108" x2="590" y2="126" stroke="${hasB("b_mlx_run") ? "#ffba83" : "#2c4a53"}" stroke-width="1.6" shape-rendering="crispEdges"/>
    `;

    // Layer 1 Containers
    const cudaActive = cudaNodes.some((n) => hasB(n.id));
    const mlxActive = mlxNodes.some((n) => hasB(n.id));
    out += `
      <rect x="8" y="126" width="446" height="146" rx="8" fill="#0d262f" stroke="${cudaActive ? "#439987" : "#2c4a53"}" stroke-width="1.2"/>
      <text x="24" y="146" fill="${cudaActive ? "#9ce9cd" : "#708c94"}" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" letter-spacing="0.5">LAYER 1A · backends/torch_cuda (BLACKWELL / HOPPER / SPARK)</text>

      <rect x="460" y="126" width="272" height="146" rx="8" fill="#0d262f" stroke="${mlxActive ? "#d39868" : "#2c4a53"}" stroke-width="1.2"/>
      <text x="474" y="146" fill="${mlxActive ? "#ffba83" : "#708c94"}" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" letter-spacing="0.5">LAYER 1B · backends/mlx_metal (MAC)</text>
    `;

    cudaNodes.forEach((n) => {
      const s = boxStyle(hasB(n.id), "#7df1bf");
      out += `
        <g>
          <rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="5" fill="${s.fill}" stroke="${s.stroke}" stroke-width="${s.sw}" shape-rendering="crispEdges"/>
          <text x="${n.x + 10}" y="${n.y + 19}" fill="${s.titleFill}" font-family="Public Sans, sans-serif" font-size="11.5" font-weight="700">${esc(n.title)}</text>
          <text x="${n.x + 10}" y="${n.y + 35}" fill="${s.subFill}" font-family="JetBrains Mono, monospace" font-size="9.8">${esc(n.sub)}</text>
        </g>
      `;
    });

    mlxNodes.forEach((n) => {
      const s = boxStyle(hasB(n.id), "#ffba83");
      out += `
        <g>
          <rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="5" fill="${s.fill}" stroke="${s.stroke}" stroke-width="${s.sw}" shape-rendering="crispEdges"/>
          <text x="${n.x + 10}" y="${n.y + 19}" fill="${s.titleFill}" font-family="Public Sans, sans-serif" font-size="11.5" font-weight="700">${esc(n.title)}</text>
          <text x="${n.x + 10}" y="${n.y + 35}" fill="${s.subFill}" font-family="JetBrains Mono, monospace" font-size="9.8">${esc(n.sub)}</text>
        </g>
      `;
    });

    // Protocol Bus Bar (The Key Decoupling Seam)
    out += `
      <line x1="230" y1="272" x2="230" y2="288" stroke="${cudaActive ? "#7df1bf" : "#2c4a53"}" stroke-width="2" shape-rendering="crispEdges"/>
      <line x1="590" y1="272" x2="590" y2="288" stroke="${mlxActive ? "#ffba83" : "#2c4a53"}" stroke-width="2" shape-rendering="crispEdges"/>
      <rect x="8" y="288" width="724" height="40" rx="6" fill="#174452" stroke="#7df1bf" stroke-width="1.6"/>
      <text x="370" y="304" text-anchor="middle" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="600" letter-spacing="0.4">
        TASKRECIPE PROTOCOL BUS (ZERO CAUSALLM INHERITANCE)
      </text>
      <text x="370" y="320" text-anchor="middle" fill="#ffffff" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600">
        build_state() · build_data() · parity_gate() · forward_and_loss() · evaluate_slice()
      </text>
    `;

    // Layer 2 Recipes
    out += `
      <rect x="8" y="342" width="724" height="96" rx="8" fill="#0d262f" stroke="#2c4a53" stroke-width="1"/>
    `;

    recipes.forEach((r) => {
      const active = hasR(r.id);
      const s = boxStyle(active, "#7df1bf");
      const cx = r.x + r.w / 2;
      out += `
        <line x1="${cx}" y1="328" x2="${cx}" y2="372" stroke="${active ? "#7df1bf" : "#29464f"}" stroke-width="${active ? "2" : "1"}" shape-rendering="crispEdges"/>
        <g class="svg-interactive-node" data-recipe-jump="${r.key}" tabindex="0" role="button" aria-label="Inspect ${esc(r.title)} execution path">
          <rect x="${r.x}" y="372" width="${r.w}" height="54" rx="6" fill="${s.fill}" stroke="${s.stroke}" stroke-width="${s.sw}" shape-rendering="crispEdges"/>
          <text x="${r.x + 9}" y="393" fill="${s.titleFill}" font-family="JetBrains Mono, monospace" font-size="10.8" font-weight="600">${esc(r.title)}</text>
          <text x="${r.x + 9}" y="412" fill="${s.subFill}" font-family="Public Sans, sans-serif" font-size="9.8">${esc(r.sub)}</text>
        </g>
      `;
    });

    // Layer 2 label after the connectors, with a halo so the lines pass behind it
    out += `
      <text x="24" y="362" fill="#9ce9cd" stroke="#0d262f" stroke-width="5" paint-order="stroke" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="600" letter-spacing="0.5">LAYER 2 · COMPOSABLE RECIPES (CLICK ANY MODULE TO TRACE ITS EXECUTION PATH)</text>
    `;

    svg.innerHTML = out;

    // Bind click/keyboard on SVG recipe nodes
    svg.querySelectorAll("[data-recipe-jump]").forEach((node) => {
      const activate = () => {
        const nextKey = node.getAttribute("data-recipe-jump");
        state.recipe = state.recipe === nextKey ? "all" : nextKey;
        syncUrl();
        updateArchControls();
        renderArchSvg();
      };
      node.addEventListener("click", activate);
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          activate();
        }
      });
    });

    // Update readout cells & caption
    document.getElementById("ro-payload").textContent = lens.payload;
    document.getElementById("ro-kernel").textContent = lens.kernel;
    document.getElementById("ro-parity").textContent = lens.parity;
    document.getElementById("ro-gate").textContent = lens.gate;
    document.getElementById("arch-caption").textContent = lens.caption;
  }

  function updateArchControls() {
    document.querySelectorAll("[data-recipe-btn]").forEach((btn) => {
      const active = btn.getAttribute("data-recipe-btn") === state.recipe;
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  // ---------------------------------------------------------------------------
  // 2. Giant-Vocab Head Memory & GEMM Cost Chart (#vocab-svg)
  //    Includes REAL MEASURED RTX PRO 6000 Blackwell (94.97 GiB, CUDA 13.2) data
  //    from benchmarks/receipts/slice1_2_cuda.json!
  // ---------------------------------------------------------------------------
  const MEASURED_PRO6000_248K = {
    2048: {
      unchunked_kl: { gib: 13.2617, tps: 32690, oom: false },
      unchunked_ce: { gib: 7.5781, tps: 76690, oom: false },
      myron_kl_s2: { gib: 3.7976, tps: 41104 },
      myron_kl_s3: { gib: 2.4354, tps: 46964 },
      myron_ce_s3: { gib: 2.4307, tps: 61812 },
    },
    4096: {
      unchunked_kl: { gib: 26.5234, tps: 31824, oom: false },
      unchunked_ce: { gib: 15.1563, tps: 71990, oom: false },
      myron_kl_s2: { gib: 6.6524, tps: 41153 },
      myron_kl_s3: { gib: 2.4354, tps: 46964 },
      myron_ce_s3: { gib: 2.4307, tps: 61812 },
    },
    8192: {
      unchunked_kl: { gib: 53.0469, tps: 32890, oom: false },
      unchunked_ce: { gib: 30.3125, tps: 76563, oom: false },
      myron_kl_s2: { gib: 6.6685, tps: 41638 },
      myron_kl_s3: { gib: 2.4354, tps: 46964 },
      myron_ce_s3: { gib: 2.4307, tps: 61812 },
    },
    16384: {
      unchunked_kl: { gib: 95.0, tps: 0, oom: true },
      unchunked_ce: { gib: 60.625, tps: 76158, oom: false },
      myron_kl_s2: { gib: 6.7008, tps: 41827 },
      myron_kl_s3: { gib: 2.4354, tps: 46964 },
      myron_ce_s3: { gib: 2.4307, tps: 61812 },
    },
  };

  function renderVocabChart() {
    const svg = document.getElementById("vocab-svg");
    if (!svg) return;
    const N = state.tokens;
    const isMeasured = state.vmode === "measured";
    const V = isMeasured ? 248320 : state.vocab;
    const C = Math.min(N, 1024);
    const GiB = 1024 * 1024 * 1024;

    let rows;
    if (isMeasured) {
      const m = MEASURED_PRO6000_248K[N] || MEASURED_PRO6000_248K[16384];
      rows = [
        {
          name: "Unchunked 2-Model KL (PyTorch)",
          detail: m.unchunked_kl.oom
            ? "Crashed 94.97 GiB RTX PRO 6000 HBM"
            : "Measured fwd + bwd peak delta",
          gib: m.unchunked_kl.gib,
          oom: m.unchunked_kl.oom,
          rightTag: m.unchunked_kl.oom
            ? "OOM (>95 GiB)"
            : (m.unchunked_kl.tps / 1000).toFixed(1) + "k tok/s",
          color: "#ff8e8e",
        },
        {
          name: "Unchunked CausalLM CE",
          detail: "Standard F.linear + F.cross_entropy",
          gib: m.unchunked_ce.gib,
          oom: false,
          rightTag: (m.unchunked_ce.tps / 1000).toFixed(1) + "k tok/s",
          color: "#ffba83",
        },
        {
          name: "myron Shortlist+KL (Slice 2 · C=2048)",
          detail: "Dynamic per-chunk alloc (49.5k @ prealloc C=2048)",
          gib: m.myron_kl_s2.gib,
          oom: false,
          rightTag: (m.myron_kl_s2.tps / 1000).toFixed(1) + "k tok/s",
          color: "#a2cfff",
        },
        {
          name: "myron Shortlist+KL (Slice 3 · C=1024)",
          detail: "Preallocated tile · verified < 24 GiB cap",
          gib: m.myron_kl_s3.gib,
          oom: false,
          rightTag: (m.myron_kl_s3.tps / 1000).toFixed(1) + "k tok/s",
          color: "#7df1bf",
          highlight: true,
        },
        {
          name: "myron Chunked CE (Slice 3 · C=1024)",
          detail: "Preallocated tile · 0 per-step allocs",
          gib: m.myron_ce_s3.gib,
          oom: false,
          rightTag: (m.myron_ce_s3.tps / 1000).toFixed(1) + "k tok/s",
          color: "#53cbb8",
          highlight: true,
        },
      ];
    } else {
      rows = [
        {
          name: "Naive 2-Model Unchunked KL",
          detail: "Teacher + student [N, V] logits & fp32 probs",
          gib: (16 * N * V) / GiB,
          rightTag: "4 full-V GEMMs",
          color: "#ff8e8e",
        },
        {
          name: "Unchunked CausalLM CE",
          detail: "Standard AutoModelForCausalLM [N, V] CE",
          gib: (10 * N * V) / GiB,
          rightTag: "3 full-V GEMMs",
          color: "#ffba83",
        },
        {
          name: "myron Shortlist+KL (C=2048 Floor)",
          detail: "bf16 I/O + fp32 tile (2.84 GiB theoretical)",
          gib: (6 * Math.min(N, 2048) * V) / GiB,
          rightTag: "49.5k tok/s",
          color: "#a2cfff",
        },
        {
          name: "myron Shortlist+KL (C=1024 Floor)",
          detail: "bf16 I/O + fp32 tile (1.42 GiB theoretical)",
          gib: (6 * C * V) / GiB,
          rightTag: "1 fwd + 1 grad_h",
          color: "#7df1bf",
          highlight: true,
        },
        {
          name: "myron Chunked CE (C=1024 Floor)",
          detail: "C=1,024 tile scratch floor",
          gib: (6 * C * V) / GiB,
          rightTag: "1 fwd + 1 bwd",
          color: "#53cbb8",
          highlight: true,
        },
      ];
    }

    const maxGib = Math.max(64, ...rows.map((r) => r.gib * 1.08));
    const x0 = 228;
    const barW = 246;
    const xScale = (v) => x0 + (v / maxGib) * barW;

    const ticks = [0, 16, 32, 48, 64, 96].filter((t) => t <= maxGib);
    let out = "";

    ticks.forEach((t) => {
      const tx = xScale(t);
      out += `
        <line x1="${tx.toFixed(1)}" y1="22" x2="${tx.toFixed(1)}" y2="254" stroke="#284750" stroke-width="1" shape-rendering="crispEdges"/>
        <text x="${tx.toFixed(1)}" y="15" text-anchor="middle" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="10.2">${t} GiB</text>
      `;
    });

    rows.forEach((r, idx) => {
      const y = 32 + idx * 45;
      const w = Math.max(3, (r.gib / maxGib) * barW);
      const valText = r.oom ? "OOM (>95 GiB)" : r.gib.toFixed(2) + " GiB";
      out += `
        <g>
          <text x="6" y="${y + 13}" fill="${r.highlight ? "#ffffff" : "#dce9ec"}" font-family="Public Sans, sans-serif" font-size="11.6" font-weight="${r.highlight ? "700" : "600"}">${esc(r.name)}</text>
          <text x="6" y="${y + 28}" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.6">${esc(r.detail)}</text>
          <rect x="${x0}" y="${y + 4}" width="${barW}" height="21" rx="3" fill="#173843" shape-rendering="crispEdges"/>
          <rect x="${x0}" y="${y + 4}" width="${w.toFixed(1)}" height="21" rx="3" fill="${r.color}" fill-opacity="${r.oom ? "0.45" : "1"}" stroke="${r.oom ? "#ff8e8e" : "none"}" stroke-dasharray="${r.oom ? "4 2" : "none"}" shape-rendering="crispEdges"/>
          <text x="${(x0 + w + 8).toFixed(1)}" y="${y + 18}" fill="${r.color}" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600">${esc(valText)}</text>
          <text x="680" y="${y + 18}" text-anchor="end" fill="#b9cfd5" font-family="JetBrains Mono, monospace" font-size="10">${esc(r.rightTag)}</text>
        </g>
      `;
    });

    svg.innerHTML = out;

    const badge = document.getElementById("vocab-badge");
    if (badge) {
      badge.textContent = isMeasured
        ? "Measured · RTX PRO 6000 Blackwell"
        : "Analytical Scratch Formula";
      badge.className = "badge-tag " + (isMeasured ? "measured" : "formula");
    }

    const cap = document.getElementById("vocab-caption");
    if (cap) {
      if (isMeasured) {
        const klRow = rows[0];
        const s3Row = rows[3];
        cap.innerHTML = klRow.oom
          ? `<strong>Slice 3 Preallocated Tile Result (RTX PRO 6000, CUDA 13.2):</strong> At <strong>N = 16,384</strong> (<code>V = 248,320</code>), unchunked KL OOMs (&gt;95 GiB), while Slice 3 preallocated <code>shortlist_kl</code> (<code>C=1024</code>) runs in <strong>${s3Row.gib.toFixed(2)} GiB @ 47.0k tok/s</strong> (verified under a hard <code>24.0 GiB</code> cap; <code>C=2048</code> hits <strong>49.5k tok/s</strong> in 4.81 GiB).`
          : `<strong>Measured on RTX PRO 6000 Blackwell:</strong> At <strong>N = ${N.toLocaleString("en-US")}</strong>, unchunked KL uses <strong>${klRow.gib.toFixed(2)} GiB</strong> (32.9k tok/s) vs <strong>${s3Row.gib.toFixed(2)} GiB (${(klRow.gib / s3Row.gib).toFixed(1)}× lower)</strong> at <strong>47.0k tok/s (1.43× faster)</strong> for Slice 3 preallocated <code>shortlist_kl</code>.`;
      } else {
        cap.innerHTML = `Theoretical bf16 I/O + fp32 tile floor for <strong>N = ${N.toLocaleString("en-US")}</strong>, <strong>V = ${V.toLocaleString("en-US")}</strong>. Measured <code>2.44 GiB</code> sits within ~1.0 GiB of the raw <code>[1024, 248320]</code> buffer floor.`;
      }
    }
  }

  function updateVocabControls() {
    document.querySelectorAll("[data-vmode-btn]").forEach((b) => {
      b.setAttribute("aria-pressed", b.getAttribute("data-vmode-btn") === state.vmode ? "true" : "false");
    });
    document.querySelectorAll("[data-tok-btn]").forEach((b) => {
      b.setAttribute("aria-pressed", Number(b.getAttribute("data-tok-btn")) === state.tokens ? "true" : "false");
    });
  }

  // ---------------------------------------------------------------------------
  // 3A. [VAL-DELTA] Multi-Slice Non-Regression Gate (#valdelta-svg)
  // ---------------------------------------------------------------------------
  const CKPT_SCENARIOS = {
    s1a_measured: {
      title: "Tether v4 Mega S1A · Step 2,000 (Measured)",
      badge: "Measured",
      badgeClass: "measured",
      overallDelta: +0.015,
      overallText: "4.166 → 4.181 tok/cycle (+0.015)",
      verdict: "PROMOTE → best/ (PASS · 0/6 slices regressed)",
      verdictPass: true,
      slices: [
        { name: "software", n: 120, tol: -0.012, delta: +0.032 },
        { name: "long_ctx_4k_plus", n: 64, tol: -0.020, delta: +0.011 },
        { name: "prose", n: 110, tol: -0.012, delta: +0.009 },
        { name: "agentic", n: 115, tol: -0.012, delta: +0.008 },
        { name: "multilingual", n: 96, tol: -0.012, delta: +0.006 },
        { name: "structured", n: 90, tol: -0.012, delta: -0.001 },
      ],
      caption:
        "Measured Mega-Stage 1A promotion (step 0 → 2,000): structured dipped by -0.001 (well inside its -0.012 sample-size tolerance), while software (+0.032) and prose (+0.009) climbed cleanly. Gate promotes checkpoint to best/.",
    },
    overfit_lr1e4: {
      title: "High-LR Slice Overfit · LR = 1e-4 (Diagnostic Hold)",
      badge: "Diagnostic Failure Mode",
      badgeClass: "formula",
      overallDelta: +0.014,
      overallText: "Mean +0.014 (agentic +0.072)",
      verdict: "HOLD best/ → save best_raw/ (2 breaches)",
      verdictPass: false,
      slices: [
        { name: "agentic", n: 115, tol: -0.012, delta: +0.072 },
        { name: "software", n: 120, tol: -0.012, delta: +0.015 },
        { name: "structured", n: 90, tol: -0.012, delta: +0.004 },
        { name: "multilingual", n: 96, tol: -0.012, delta: -0.008 },
        { name: "prose", n: 110, tol: -0.012, delta: -0.026 },
        { name: "long_ctx_4k_plus", n: 64, tol: -0.020, delta: -0.029 },
      ],
      caption:
        "Why scalar val_loss trainers silently ship broken models: at LR 1e-4, in-distribution agentic jumps +0.072 and pulls the global average positive (+0.014), while prose (-0.026) and 4K+ long-context (-0.029) breach tolerance. ValDeltaGate blocks promotion to best/.",
    },
    swa_wiseft: {
      title: "Post-Stage SWA Soup + Layer-Wise WiSE-FT",
      badge: "Schematic Recovery",
      badgeClass: "formula",
      overallDelta: +0.019,
      overallText: "Pareto frontier merge (+0.019 overall)",
      verdict: "PROMOTE → best/ (PASS · tail slices recovered)",
      verdictPass: true,
      slices: [
        { name: "software", n: 120, tol: -0.012, delta: +0.030 },
        { name: "agentic", n: 115, tol: -0.012, delta: +0.021 },
        { name: "long_ctx_4k_plus", n: 64, tol: -0.020, delta: +0.016 },
        { name: "prose", n: 110, tol: -0.012, delta: +0.014 },
        { name: "multilingual", n: 96, tol: -0.012, delta: +0.012 },
        { name: "structured", n: 90, tol: -0.012, delta: +0.005 },
      ],
      caption:
        "Averaging top checkpoints into a uniform SWA soup before applying module-group Layer-Wise WiSE-FT against frozen base weights restores out-of-distribution prose and long-context margin without surrendering target adaptation.",
    },
  };

  function renderValDeltaChart() {
    const svg = document.getElementById("valdelta-svg");
    if (!svg) return;
    const sc = CKPT_SCENARIOS[state.ckpt] || CKPT_SCENARIOS.s1a_measured;

    const minV = -0.045;
    const maxV = 0.085;
    const xL = 142;
    const xR = 528;
    const xOf = (v) => xL + ((v - minV) / (maxV - minV)) * (xR - xL);
    const xZero = xOf(0);

    let out = `
      <rect x="8" y="6" width="564" height="32" rx="5" fill="${sc.verdictPass ? "#14453d" : "#4a2228"}" stroke="${sc.verdictPass ? "#7df1bf" : "#ff8e8e"}" stroke-width="1.2"/>
      <text x="18" y="26" fill="${sc.verdictPass ? "#7df1bf" : "#ff8e8e"}" font-family="JetBrains Mono, monospace" font-size="11.2" font-weight="600">${esc(sc.verdict)}</text>
      <text x="560" y="26" text-anchor="end" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="10.5">${esc(sc.overallText)}</text>
    `;

    [-0.04, -0.02, 0, 0.02, 0.04, 0.06, 0.08].forEach((t) => {
      const tx = xOf(t);
      const isZero = Math.abs(t) < 1e-6;
      out += `
        <line x1="${tx.toFixed(1)}" y1="54" x2="${tx.toFixed(1)}" y2="262" stroke="${isZero ? "#94b4bc" : "#26454e"}" stroke-width="${isZero ? "1.5" : "1"}" shape-rendering="crispEdges"/>
        <text x="${tx.toFixed(1)}" y="278" text-anchor="middle" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="10">${t > 0 ? "+" + t.toFixed(2) : t.toFixed(2)}</text>
      `;
    });

    sc.slices.forEach((s, idx) => {
      const y = 62 + idx * 33;
      const breach = s.delta < s.tol;
      const xTol = xOf(s.tol);
      const xVal = xOf(Math.max(minV, Math.min(maxV, s.delta)));
      const barX = Math.min(xZero, xVal);
      const barW = Math.max(2, Math.abs(xVal - xZero));
      const color = breach ? "#ff8e8e" : s.delta >= 0 ? "#7df1bf" : "#ffba83";

      out += `
        <g>
          <text x="12" y="${y + 15}" fill="#f1f7f6" font-family="JetBrains Mono, monospace" font-size="11.2" font-weight="500">${esc(s.name)}</text>
          <rect x="${xL}" y="${y + 2}" width="${(xTol - xL).toFixed(1)}" height="20" fill="rgba(255, 142, 142, 0.13)" shape-rendering="crispEdges"/>
          <line x1="${xTol.toFixed(1)}" y1="${y}" x2="${xTol.toFixed(1)}" y2="${y + 24}" stroke="#ff8e8e" stroke-width="1.5" stroke-dasharray="3 2" shape-rendering="crispEdges"/>
          <rect x="${barX.toFixed(1)}" y="${y + 4}" width="${barW.toFixed(1)}" height="16" rx="2" fill="${color}" shape-rendering="crispEdges"/>
          <text x="${(s.delta >= 0 ? xVal + 7 : xVal - 7).toFixed(1)}" y="${y + 16}" text-anchor="${s.delta >= 0 ? "start" : "end"}" fill="${color}" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600">${s.delta >= 0 ? "+" : ""}${s.delta.toFixed(3)}</text>
        </g>
      `;
    });

    out += `
      <text x="${xL}" y="296" fill="#ff8e8e" font-family="JetBrains Mono, monospace" font-size="9.8">Dashed red line = per-slice tolerance (-0.012 for N≥75 · -0.020 for N&lt;75)</text>
    `;

    svg.innerHTML = out;
    const badge = document.getElementById("valdelta-badge");
    if (badge) {
      badge.textContent = sc.badge;
      badge.className = "badge-tag " + sc.badgeClass;
    }
    const cap = document.getElementById("valdelta-caption");
    if (cap) cap.textContent = sc.caption;
  }

  function updateValDeltaControls() {
    document.querySelectorAll("[data-ckpt-btn]").forEach((b) => {
      b.setAttribute("aria-pressed", b.getAttribute("data-ckpt-btn") === state.ckpt ? "true" : "false");
    });
  }

  // ---------------------------------------------------------------------------
  // 3B. Interactive Layer-Wise WiSE-FT Pareto Explorer (#wiseft-svg)
  // ---------------------------------------------------------------------------
  function evalWiseFtPoint(aTower, aLm) {
    // Grounded schematic pareto response surface calibrated to encoder-vs-LM decoupling:
    // Base robustness depends heavily on preserving pre-trained encoder/tower features (aTower <= 0.80),
    // while target domain/Hebrish adaptation depends primarily on projector + LM head (aLm >= 0.80).
    const retainTower = 100 - 9.8 * Math.pow(aTower, 2.25);
    const retainLm = -2.7 * Math.pow(aLm, 2.6);
    const retention = Math.max(82, Math.min(100, retainTower + retainLm));

    const gainLm = 74 * (1 - Math.pow(1 - aLm, 2.05));
    const gainTower = 26 * (1 - Math.pow(1 - aTower, 1.75));
    const adaptation = Math.max(0, Math.min(100, gainLm + gainTower));
    return { retention, adaptation };
  }

  function renderWiseFtChart() {
    const svg = document.getElementById("wiseft-svg");
    if (!svg) return;

    const xL = 56;
    const xR = 504;
    const yT = 26;
    const yB = 224;
    const xOf = (ret) => xL + ((ret - 85) / 15) * (xR - xL);
    const yOf = (gain) => yB - (gain / 100) * (yB - yT);

    let out = "";
    [85, 88, 91, 94, 97, 100].forEach((rx) => {
      const px = xOf(rx);
      out += `
        <line x1="${px.toFixed(1)}" y1="${yT}" x2="${px.toFixed(1)}" y2="${yB}" stroke="#25444d" stroke-width="1" shape-rendering="crispEdges"/>
        <text x="${px.toFixed(1)}" y="${yB + 16}" text-anchor="middle" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="10">${rx}%</text>
      `;
    });
    [0, 25, 50, 75, 100].forEach((gy) => {
      const py = yOf(gy);
      out += `
        <line x1="${xL}" y1="${py.toFixed(1)}" x2="${xR}" y2="${py.toFixed(1)}" stroke="#25444d" stroke-width="1" shape-rendering="crispEdges"/>
        <text x="${xL - 8}" y="${py + 4}" text-anchor="end" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="10">${gy}%</text>
      `;
    });

    out += `
      <text x="${(xL + xR) / 2}" y="258" text-anchor="middle" fill="#b9cfd5" font-family="Public Sans, sans-serif" font-size="11">Base 0 dB Noise &amp; General Capability Retention (%)</text>
      <text x="15" y="${(yT + yB) / 2}" text-anchor="middle" fill="#b9cfd5" font-family="Public Sans, sans-serif" font-size="11" transform="rotate(-90 15 ${(yT + yB) / 2})">Target Adaptation Gain (%)</text>
    `;

    // Uniform alpha trajectory (alpha_tower == alpha_lm)
    const uniPts = [];
    for (let i = 0; i <= 20; i++) {
      const a = i / 20;
      const p = evalWiseFtPoint(a, a);
      uniPts.push(`${xOf(p.retention).toFixed(1)},${yOf(p.adaptation).toFixed(1)}`);
    }
    out += `<polyline points="${uniPts.join(" ")}" fill="none" stroke="#ffba83" stroke-width="2" stroke-dasharray="5 4"/>`;

    // Decoupled frontier curve (varying alpha_tower with fixed current alpha_lm)
    const decPts = [];
    for (let i = 0; i <= 20; i++) {
      const at = i / 20;
      const p = evalWiseFtPoint(at, state.alphaLm);
      decPts.push(`${xOf(p.retention).toFixed(1)},${yOf(p.adaptation).toFixed(1)}`);
    }
    out += `<polyline points="${decPts.join(" ")}" fill="none" stroke="#53cbb8" stroke-width="2"/>`;

    // Anchor endpoints: Base (0,0) and Raw Soup (1,1)
    const pBase = evalWiseFtPoint(0, 0);
    const pRaw = evalWiseFtPoint(1, 1);
    const pCur = evalWiseFtPoint(state.alphaTower, state.alphaLm);
    const pUniSameGain = evalWiseFtPoint(0.85, 0.85);

    out += `
      <circle cx="${xOf(pBase.retention).toFixed(1)}" cy="${yOf(pBase.adaptation).toFixed(1)}" r="4" fill="#a2cfff"/>
      <text x="${(xOf(pBase.retention) - 8).toFixed(1)}" y="${(yOf(pBase.adaptation) - 7).toFixed(1)}" text-anchor="end" fill="#a2cfff" font-family="JetBrains Mono, monospace" font-size="10">Base (0, 0)</text>

      <circle cx="${xOf(pRaw.retention).toFixed(1)}" cy="${yOf(pRaw.adaptation).toFixed(1)}" r="4.5" fill="#ffba83"/>
      <text x="${(xOf(pRaw.retention) + 9).toFixed(1)}" y="${(yOf(pRaw.adaptation) + 4).toFixed(1)}" fill="#ffba83" font-family="JetBrains Mono, monospace" font-size="10">Raw FT (1, 1)</text>

      <text x="${(xOf(pUniSameGain.retention) - 12).toFixed(1)}" y="${(yOf(pUniSameGain.adaptation) + 22).toFixed(1)}" text-anchor="end" fill="#ffba83" font-family="Public Sans, sans-serif" font-size="10.5">Uniform α diagonal</text>
    `;

    // Current selected decoupled point
    const cx = xOf(pCur.retention);
    const cy = yOf(pCur.adaptation);
    out += `
      <line x1="${cx.toFixed(1)}" y1="${yB}" x2="${cx.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="#7df1bf" stroke-width="1" stroke-dasharray="2 2"/>
      <line x1="${xL}" y1="${cy.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="#7df1bf" stroke-width="1" stroke-dasharray="2 2"/>
      <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6.5" fill="#7df1bf" stroke="#112f39" stroke-width="2"/>
      <rect x="64" y="30" width="234" height="42" rx="5" fill="#0c232b" stroke="#365660"/>
      <text x="74" y="47" fill="#7df1bf" font-family="JetBrains Mono, monospace" font-size="10.8" font-weight="600">Selected (${state.alphaTower.toFixed(2)}, ${state.alphaLm.toFixed(2)})</text>
      <text x="74" y="63" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="10.2">Retain ${pCur.retention.toFixed(1)}% · Gain ${pCur.adaptation.toFixed(1)}%</text>
    `;

    svg.innerHTML = out;
    document.getElementById("out-alpha-tower").textContent = state.alphaTower.toFixed(2);
    document.getElementById("out-alpha-lm").textContent = state.alphaLm.toFixed(2);
  }

  // ---------------------------------------------------------------------------
  // 4A. Four Distillation Regimes Interactive Schematic (#distill-svg)
  // ---------------------------------------------------------------------------
  const DISTILL_SPECS = {
    offline_topk: {
      title: "1. Offline Bit-Packed Top-K Logit KD (Decoupled 100B+ Teacher)",
      eq: "L = (1 - α)·CE(y, z_s) + α·T²·KL(p_topK^(T) ⊕ p_tail || q_s^(T))",
      caption:
        "Dumping full fp16 Qwen4 logits (V = 248,320) costs 496.6 KB/token (~497 GB per 1M tokens). Packing Top-128 (uint24 id + int8 error-diffused logprob + fp16 tail mass) shrinks storage to ~0.50 KB/token (~990× smaller) so student LoRA trains at full GPU utilization with zero teacher VRAM.",
      nodes: [
        { x: 18, y: 46, w: 146, h: 68, title: "Frozen Teacher", sub: "vLLM / SGLang / oMLX\nRaw /v1/completions", col: "#a2cfff" },
        { x: 194, y: 46, w: 164, h: 68, title: "Bit-Packed Top-128", sub: "0.50 KB/tok safetensors\n990× smaller vs dense", col: "#ffba83" },
        { x: 388, y: 46, w: 156, h: 68, title: "Student LoRA / DoRA", sub: "0 GiB teacher in VRAM\nLength-matched DDP", col: "#7df1bf" },
        { x: 572, y: 46, w: 130, h: 68, title: "Tail-Mass KL + CE", sub: "shortlist_kl.py\n1-GEMM tiled backward", col: "#7df1bf" },
      ],
    },
    online_gkd: {
      title: "2. Online Same-Tokenizer GKD / On-Policy Distillation (OPD)",
      eq: "Rollout y ~ λ·π_student + (1 - λ)·D_static   →   Dense per-token Reverse-KL / JSD",
      caption:
        "Eliminates exposure bias: student rollout workers sample trajectories on their own policy, and the teacher scores every visited prefix token. For context/prompt self-distillation into a LoRA adapter, disable_adapter() reuses the frozen base weights at 0 GiB extra VRAM.",
      nodes: [
        { x: 18, y: 46, w: 148, h: 68, title: "Student Rollout Pool", sub: "vLLM / SGLang / oMLX\nλ-scheduled on-policy", col: "#7df1bf" },
        { x: 196, y: 46, w: 160, h: 68, title: "Prefix Scoring Pass", sub: "Teacher worker OR\ndisable_adapter() 0 GiB", col: "#a2cfff" },
        { x: 386, y: 46, w: 154, h: 68, title: "Dense Token Signal", sub: "Per-token JSD / Rev-KL\non student mistakes", col: "#ffba83" },
        { x: 568, y: 46, w: 134, h: 68, title: "Delta Weight Sync", sub: "Sub-second LoRA push\n+ parity_probe check", col: "#7df1bf" },
      ],
    },
    cross_uld: {
      title: "3. Cross-Tokenizer Hybrid ULD (Measured 35.9k tok/s · 3.47 GiB @ 152K→128K)",
      eq: "L_ULD = Σ_M p_k log(p_k/q_k) + (1-m_T)log((1-m_T)/(1-m_S)) + β·||sort(p_T) - sort(q_S)||_1",
      caption:
        "Measured on RTX PRO 6000 (151,936 Qwen -> 128,256 Llama/Nemotron vocab, 3,073 byte spans): 3.47 GiB peak delta at 35,858 tok/s with 0 GiB teacher VRAM from offline shards. Unmatched-complement mass conservation prevents subset mass collapse (m_S -> 1 > m_T).",
      nodes: [
        { x: 18, y: 46, w: 146, h: 68, title: "Mismatched Vocabs", sub: "Teacher V₁ ≠ Student V₂\nDifferent subword cuts", col: "#a2cfff" },
        { x: 194, y: 46, w: 164, h: 68, title: "Byte-Span Lattice", sub: "Incremental decode &\nminimal shared spans", col: "#ffba83" },
        { x: 388, y: 46, w: 156, h: 68, title: "Hybrid ULD Kernel", sub: "Exact vocab overlap KL\n+ sorted-prob EMD loss", col: "#7df1bf" },
        { x: 572, y: 46, w: 130, h: 68, title: "Cross-Family LoRA", sub: "Preserves dark knowledge\nacross architectures", col: "#7df1bf" },
      ],
    },
    mid_cot_nudge: {
      title: "4. Mid-CoT Surgical Nudge On-Policy Self-Distillation",
      eq: "Prefill: <|start|>assistant to=self<|message|>{valid_prefix}\\n{1-3 sentence nudge}\\n → Student finishes",
      caption:
        "Instead of replacing a failed rollout with off-policy teacher prose (which causes distribution shift), a fast critic locates the exact reasoning drift line and injects a 1–3 sentence nudge mid-thought via raw /v1/completions prefill. The student completes the repaired reasoning on-policy and emits both SFT and SMPO contrastive pairs.",
      nodes: [
        { x: 18, y: 46, w: 146, h: 68, title: "1st-Try Rollout", sub: "Deterministic verifier\nsplits PASS vs FAIL", col: "#a2cfff" },
        { x: 194, y: 46, w: 164, h: 68, title: "Surgical Drift Nudge", sub: "Keep valid CoT prefix +\n1–3 sentence hint", col: "#ffba83" },
        { x: 388, y: 46, w: 156, h: 68, title: "Raw /v1/completions", sub: "Student finishes CoT &\nanswer ON-POLICY", col: "#7df1bf" },
        { x: 572, y: 46, w: 130, h: 68, title: "Dual Dataset Emit", sub: "Re-verified SFT trace +\n(win, fail) SMPO pair", col: "#7df1bf" },
      ],
    },
  };

  function renderDistillSvg() {
    const svg = document.getElementById("distill-svg");
    if (!svg) return;
    const sp = DISTILL_SPECS[state.distill] || DISTILL_SPECS.offline_topk;

    let out = `
      <text x="18" y="24" fill="#ffffff" font-family="Public Sans, sans-serif" font-size="13" font-weight="700">${esc(sp.title)}</text>
    `;

    sp.nodes.forEach((n, idx) => {
      const lines = n.sub.split("\n");
      out += `
        <g>
          <rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="6" fill="#163945" stroke="${n.col}" stroke-width="1.6" shape-rendering="crispEdges"/>
          <text x="${n.x + 10}" y="${n.y + 22}" fill="${n.col}" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600">${esc(n.title)}</text>
          <text x="${n.x + 10}" y="${n.y + 41}" fill="#e2f0ee" font-family="Public Sans, sans-serif" font-size="10.5">${esc(lines[0] || "")}</text>
          <text x="${n.x + 10}" y="${n.y + 56}" fill="#acc6cd" font-family="Public Sans, sans-serif" font-size="10.5">${esc(lines[1] || "")}</text>
        </g>
      `;
      if (idx < sp.nodes.length - 1) {
        const x1 = n.x + n.w + 3;
        const x2 = sp.nodes[idx + 1].x - 6;
        out += `
          <line x1="${x1}" y1="80" x2="${x2}" y2="80" stroke="#7df1bf" stroke-width="1.8"/>
          <polygon points="${x2},75 ${x2 + 7},80 ${x2},85" fill="#7df1bf"/>
        `;
      }
    });

    out += `
      <rect x="18" y="130" width="684" height="32" rx="5" fill="#0c232b" stroke="#365660"/>
      <text x="30" y="150" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="11">${esc(sp.eq)}</text>
    `;

    svg.innerHTML = out;
    const cap = document.getElementById("distill-caption");
    if (cap) cap.textContent = sp.caption;

    document.querySelectorAll("[data-distill-tab]").forEach((t) => {
      t.setAttribute("aria-pressed", t.getAttribute("data-distill-tab") === state.distill ? "true" : "false");
    });
  }

  // ---------------------------------------------------------------------------
  // 4B. Hardware Saturation Proof SVG (#saturation-svg)
  // ---------------------------------------------------------------------------
  function renderSaturationSvg() {
    const svg = document.getElementById("saturation-svg");
    if (!svg) return;

    // 4-GPU rank timeline comparing random mixed-length DDP vs Length-Matched DP Group Sampler
    const randomRanks = [
      { r: "GPU 0", len: "2.1K", w: 92 },
      { r: "GPU 1", len: "15.8K", w: 230 },
      { r: "GPU 2", len: "3.4K", w: 118 },
      { r: "GPU 3", len: "1.4K", w: 74 },
    ];
    const matchedRanks = [
      { r: "GPU 0", len: "14.9K", w: 224 },
      { r: "GPU 1", len: "15.2K", w: 228 },
      { r: "GPU 2", len: "15.1K", w: 227 },
      { r: "GPU 3", len: "15.3K", w: 229 },
    ];

    let out = `
      <text x="12" y="20" fill="#ffffff" font-family="Public Sans, sans-serif" font-size="12.2" font-weight="700">A. Naive Random DDP Step (66.93% Measured Bubble on 512–16K Sequences)</text>
    `;
    randomRanks.forEach((rk, i) => {
      const y = 30 + i * 21;
      out += `
        <text x="12" y="${y + 13}" fill="#b9cfd5" font-family="JetBrains Mono, monospace" font-size="10">${rk.r}</text>
        <rect x="64" y="${y + 2}" width="230" height="14" rx="2" fill="#2c1d23" stroke="#5d353d" stroke-width="0.8" shape-rendering="crispEdges"/>
        <rect x="64" y="${y + 2}" width="${rk.w}" height="14" rx="2" fill="#ffba83" shape-rendering="crispEdges"/>
        <text x="${64 + rk.w + 6}" y="${y + 13}" fill="#ff8e8e" font-family="JetBrains Mono, monospace" font-size="9.5">${rk.w < 225 ? "NCCL wait (" + rk.len + ")" : "15.8K straggler"}</text>
      `;
    });

    out += `
      <text x="12" y="134" fill="#ffffff" font-family="Public Sans, sans-serif" font-size="12.2" font-weight="700">B. myron LengthMatchedGroupSampler (2.52% Bubble · 26.61× Waste Reduction)</text>
    `;
    matchedRanks.forEach((rk, i) => {
      const y = 144 + i * 21;
      out += `
        <text x="12" y="${y + 13}" fill="#b9cfd5" font-family="JetBrains Mono, monospace" font-size="10">${rk.r}</text>
        <rect x="64" y="${y + 2}" width="230" height="14" rx="2" fill="#173843" shape-rendering="crispEdges"/>
        <rect x="64" y="${y + 2}" width="${rk.w}" height="14" rx="2" fill="#7df1bf" shape-rendering="crispEdges"/>
        <text x="302" y="${y + 13}" fill="#7df1bf" font-family="JetBrains Mono, monospace" font-size="9.5">${rk.len} synced</text>
      `;
    });

    out += `
      <line x1="12" y1="236" x2="548" y2="236" stroke="#2c4a53" stroke-width="1" shape-rendering="crispEdges"/>
      <text x="12" y="254" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600">VERIFIED RECEIPT · slice1_2_cuda.json (RTX PRO 6000 BLACKWELL · CUDA 13.2)</text>
      <text x="12" y="272" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="10.2">• Top-128 Shard @ 248K Vocab: 516 B/tok vs 496.6 KB/tok = 962.48× (MAE 0.023 nats)</text>
      <text x="12" y="289" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="10.2">• CUDA Kill/Resume (DoRA+DeltaSidecar+EMA): abs_diff = 0.00000000 · Grad err 3.4e-10</text>
    `;

    svg.innerHTML = out;
  }

  // ---------------------------------------------------------------------------
  // 4C. Slice 8 Real Qwen3-1.7B vs TRL 1.20.0 8-Arm Dogfood & Harvester Plates
  //     Measured in benchmarks/receipts/slice8_qwen_vs_trl_cuda.json &
  //     benchmarks/receipts/slice8_harvester_control.json
  // ---------------------------------------------------------------------------
  const SLICE8_ARMS = [
    {
      idx: 0,
      id: "0_base_qwen3_1.7b",
      short: "0 · Base 1.7B",
      family: "base",
      color: "#a2cfff",
      vram: 0.0,
      timeS: 0.0,
      tokS: null,
      devMc: 0.0,
      devSyn: 0.0,
      devTr: 0.0,
      devKnow: 62.5,
      testTr: 0.0,
      testVec: 0.0,
      tttScore: 0.0,
      testKnow: 66.67,
      strictFmtDev: 58.33,
      note: "Untrained Qwen/Qwen3-1.7B: 0.0% raw x86-64 translation/synthesis (100% <think> truncation) · 62.5% dev / 66.7% test 4-slice knowledge.",
    },
    {
      idx: 1,
      id: "1_trl_sft_no_replay",
      short: "1 · TRL SFT",
      family: "trl",
      color: "#ff8e8e",
      vram: 5.062,
      timeS: 156.33,
      tokS: 6029,
      devMc: 4.17,
      devSyn: 0.0,
      devTr: 8.33,
      devKnow: 18.75,
      testTr: 8.33,
      testVec: 0.89,
      tttScore: 5.0,
      testKnow: 14.58,
      strictFmtDev: 0.0,
      note: "TRL 1.20 SFTTrainer (200 steps, no replay): 8.33% test translation, but catastrophic forgetting crashes unseen knowledge 66.67% → 14.58% (-52.1 pp).",
    },
    {
      idx: 2,
      id: "2_trl_sft_replay",
      short: "2 · TRL SFT+Rp",
      family: "trl",
      color: "#ffba83",
      vram: 5.062,
      timeS: 145.17,
      tokS: 5389,
      devMc: 8.33,
      devSyn: 0.0,
      devTr: 16.67,
      devKnow: 27.08,
      testTr: 12.5,
      testVec: 0.3,
      tttScore: 0.0,
      testKnow: 31.25,
      strictFmtDev: 0.0,
      note: "TRL 1.20 SFTTrainer (+25% off-policy compact teacher replay): 12.50% test translation, but short teacher CoTs still collapse retention to 31.25% (-35.4 pp).",
    },
    {
      idx: 3,
      id: "3_myron_sft_replay",
      short: "3 · myron SFT",
      family: "myron",
      color: "#53cbb8",
      vram: 4.745,
      timeS: 108.55,
      tokS: 10975,
      devMc: 8.33,
      devSyn: 0.0,
      devTr: 16.67,
      devKnow: 54.17,
      testTr: 8.33,
      testVec: 0.0,
      tttScore: 0.88,
      testKnow: 50.0,
      strictFmtDev: 0.0,
      note: "myron SftPreferenceRecipe (152K Chunked CE + On-Policy Self-Replay): 4.745 GiB (< TRL 5.062 GiB), up to 10,975 tok/s (2.04× TRL) & 50.0%–56.3% test retention (100% math_comb).",
    },
    {
      idx: 4,
      id: "4_trl_gkd_whitebox",
      short: "4 · TRL Distill",
      family: "trl",
      color: "#ff8e8e",
      vram: 13.282,
      timeS: 1292.68,
      tokS: null,
      devMc: 0.0,
      devSyn: 0.0,
      devTr: 0.0,
      devKnow: 50.0,
      testTr: 0.0,
      testVec: 0.0,
      tttScore: 0.0,
      testKnow: 50.0,
      strictFmtDev: 25.0,
      note: "TRL 1.20 DistillationTrainer (live 2-model Qwen3-4B → 1.7B on-policy JSD): 13.282 GiB VRAM, 1,292.7s (21.5m / 45 steps), 0.0% MC (100% truncation).",
    },
    {
      idx: 5,
      id: "5_myron_topk_kd",
      short: "5 · myron Top128",
      family: "myron",
      color: "#7df1bf",
      vram: 4.745,
      timeS: 99.1,
      tokS: 10399,
      devMc: 4.17,
      devSyn: 0.0,
      devTr: 8.33,
      devKnow: 68.75,
      testTr: 8.33,
      testVec: 0.0,
      tttScore: 13.38,
      testKnow: 52.08,
      strictFmtDev: 66.67,
      note: "myron OfflineTopKDistillRecipe (583× Top-128 shards + selective token_alpha_kl): 4.745 GiB (2.80× < TRL, 0 GiB teacher), 99.1s (13.0× faster), 68.8% dev / 52.1% test retention (66.7% strict_format).",
    },
    {
      idx: 6,
      id: "6_trl_grpo_verifiable",
      short: "6 · TRL GRPO",
      family: "trl",
      color: "#ffba83",
      vram: 5.456,
      timeS: 849.32,
      tokS: null,
      devMc: 8.33,
      devSyn: 0.0,
      devTr: 16.67,
      devKnow: 31.25,
      testTr: 4.17,
      testVec: 0.46,
      tttScore: 31.0,
      testKnow: 33.33,
      strictFmtDev: 0.0,
      note: "TRL 1.20 GRPOTrainer (32 Silicon RL steps from Arm 2): 5.456 GiB, 849.3s, 31.0% partial TTT board checks (0% pass@1/AI non-loss), regresses test translation 12.5%→4.2% & knowledge to 33.3%.",
    },
    {
      idx: 7,
      id: "7_myron_full_chained",
      short: "7 · myron Chained",
      family: "myron",
      color: "#7df1bf",
      vram: 6.13,
      timeS: 1531.2,
      tokS: null,
      devMc: 12.5,
      devSyn: 8.33,
      devTr: 16.67,
      devKnow: 52.08,
      testTr: 8.33,
      testVec: 1.56,
      tttScore: 0.83,
      testKnow: 43.75,
      strictFmtDev: 16.67,
      note: "myron Chained (Top-128 KD → Mid-CoT Nudge+SMPO → GSPO 0-GiB Ref-KL → lora_wise_ft 0.94/0.88): highest dev MC (12.50%), unlocks 8.33% raw-hex synthesis pass@1 & 3.4× TRL RL test vector rate.",
    },
  ];

  // Measured in benchmarks/receipts/slice10_gemma3_12b_vs_trl_cuda.json (2x NVIDIA A100-SXM4-40GB)
  const SLICE10_ARMS = [
    {
      idx: 0,
      id: "0_base_gemma3_12b",
      short: "0 · Base 12B",
      family: "base",
      color: "#a2cfff",
      oom: false,
      vram: 0.0,
      timeS: 0.0,
      tokS: null,
      devMc: 0.0,
      devSyn: 0.0,
      devTr: 0.0,
      devKnow: 50.0,
      testTr: 4.17,
      testVec: 0.0,
      tttScore: 0.0,
      testKnow: 47.92,
      strictFmtDev: 0.0,
      note: "Untrained unsloth/gemma-3-12b-it VLM (V = 262,208): 0.0% dev MC, 4.17% test translation, 50.0% dev / 47.92% test 4-slice knowledge (0.0% strict_format, 75.0% logic_quant, 83.3% math_comb).",
    },
    {
      idx: 1,
      id: "1_trl_sft_no_replay",
      short: "1 · TRL SFT",
      family: "trl",
      color: "#ff8e8e",
      oom: false,
      vram: 26.326,
      timeS: 402.24,
      tokS: 1172,
      devMc: 8.33,
      devSyn: 8.33,
      devTr: 8.33,
      devKnow: 54.17,
      testTr: 4.17,
      testVec: 0.0,
      tttScore: 17.62,
      testKnow: 50.0,
      strictFmtDev: 0.0,
      note: "TRL 1.20 SFTTrainer (torchrun 2-GPU, no replay): 26.326 GiB, 402.2s (1,172 tok/s), 8.33% dev MC (8.33% raw-hex syn), 70.5% ttt_1 board checks, 50.0% test knowledge (14.6% truncation).",
    },
    {
      idx: 2,
      id: "2_trl_sft_replay",
      short: "2 · TRL SFT+Rp",
      family: "trl",
      color: "#ffba83",
      oom: false,
      vram: 26.326,
      timeS: 382.19,
      tokS: 1003,
      devMc: 12.5,
      devSyn: 8.33,
      devTr: 16.67,
      devKnow: 64.58,
      testTr: 8.33,
      testVec: 1.74,
      tttScore: 0.0,
      testKnow: 50.0,
      strictFmtDev: 83.33,
      note: "TRL 1.20 SFTTrainer (+25% off-policy qwen4-max replay): unlocks strict_format (66.7%), but cross-family CoTs collapse unseen logic_quant 75.0% → 33.3% (-41.7 pp) & math_comb 83.3% → 66.7%.",
    },
    {
      idx: 3,
      id: "3_myron_sft_ddp2",
      short: "3 · myron SFT",
      family: "myron",
      color: "#53cbb8",
      oom: false,
      vram: 26.214,
      timeS: 275.44,
      tokS: 1486,
      devMc: 4.17,
      devSyn: 0.0,
      devTr: 8.33,
      devKnow: 66.67,
      testTr: 4.17,
      testVec: 0.82,
      tttScore: 0.0,
      testKnow: 58.33,
      strictFmtDev: 33.33,
      note: "myron 2-GPU torchrun CLI (262K Chunked CE + On-Policy Self-Replay): 26.214 GiB, 275.4s (1,486 tok/s, 1.48× TRL), 66.7% dev / 58.33% unseen test retention (+10.4 pp above Base 12B).",
    },
    {
      idx: 4,
      id: "4_trl_gkd_whitebox_27b",
      short: "4 · TRL 27B OOM",
      family: "trl",
      color: "#ff8e8e",
      oom: true,
      vram: 74.791,
      timeS: 348.37,
      tokS: null,
      devMc: 0.0,
      devSyn: 0.0,
      devTr: 0.0,
      devKnow: 50.0,
      testTr: 4.17,
      testVec: 0.0,
      tttScore: 0.0,
      testKnow: 47.92,
      strictFmtDev: 0.0,
      note: "TRL 1.20 DistillationTrainer (co-resident Gemma-3 27B → 12B @ V = 262,208, bs=1): CRASHED AT STEP 0 with 74.791 GiB CUDA OOM across 2× A100-40GB (78.98 GiB total HBM).",
    },
    {
      idx: 5,
      id: "5_myron_topk_kd_ddp2",
      short: "5 · myron Top128",
      family: "myron",
      color: "#7df1bf",
      oom: false,
      vram: 26.22,
      timeS: 261.83,
      tokS: 1563,
      devMc: 8.33,
      devSyn: 0.0,
      devTr: 16.67,
      devKnow: 68.75,
      testTr: 8.33,
      testVec: 0.0,
      tttScore: 0.0,
      testKnow: 62.5,
      strictFmtDev: 58.33,
      note: "myron capture-topk (Gemma-3 27B → 145.3 MiB = 1,006.1× shards) + 2-GPU topk_kd: 26.220 GiB/rank (0 GiB teacher!), 261.8s (1,563 tok/s, 1.56× TRL), 68.8% dev / 62.50% test retention (+14.6 pp vs Base).",
    },
    {
      idx: 6,
      id: "6_trl_grpo_verifiable",
      short: "6 · TRL GRPO",
      family: "trl",
      color: "#ffba83",
      oom: false,
      vram: 27.899,
      timeS: 1897.87,
      tokS: null,
      devMc: 12.5,
      devSyn: 8.33,
      devTr: 16.67,
      devKnow: 68.75,
      testTr: 16.67,
      testVec: 2.43,
      tttScore: 0.0,
      testKnow: 52.08,
      strictFmtDev: 83.33,
      note: "TRL 1.20 GRPOTrainer (12 silicon RL steps, unmerged PeftModel.generate): 27.899 GiB, 1,897.9s (31.6m), 16.67% test translation, but unseen logic_quant remains collapsed at 33.3% (52.08% test know).",
    },
    {
      idx: 7,
      id: "7_myron_full_chained",
      short: "7 · myron Chained",
      family: "myron",
      color: "#7df1bf",
      oom: false,
      vram: 27.554,
      timeS: 1483.34,
      tokS: null,
      devMc: 8.33,
      devSyn: 0.0,
      devTr: 16.67,
      devKnow: 60.42,
      testTr: 4.17,
      testVec: 0.0,
      tttScore: 5.0,
      testKnow: 66.67,
      strictFmtDev: 25.0,
      note: "myron Chained (27B Top-128 KD → Mid-CoT Nudge+SMPO → Split-GPU vLLM+GSPO in 970.1s [1.96× < TRL RL] → SWA WiSE-FT 0.94/0.88): 0.0 bf16 PEFT err & highest unseen test retention 66.67% (+18.8 pp vs Base: 91.7% math, 75.0% logic, 66.7% CS).",
    },
  ];

  // Measured in benchmarks/receipts/slice11_inkling2_mini_vs_trl_cuda.json (1x RTX PRO 6000 Blackwell 94.97 GiB)
  const SLICE11_ARMS = [
    {
      idx: 0,
      id: "0_base_inkling2_mini",
      short: "0 · Base 26.4B",
      family: "base",
      color: "#a2cfff",
      oom: false,
      vram: 0.0,
      timeS: 0.0,
      tokS: null,
      devMc: 0.0,
      devSyn: 0.0,
      devTr: 0.0,
      devKnow: 88.33,
      testTr: 0.0,
      testVec: 0.0,
      tttScore: 0.0,
      testKnow: 86.67,
      strictFmtDev: 100.0,
      note: "Untrained Inkling-2-Mini (26.4B looped MoE, V = 200,058, softcap = 30.0): 0.0% x86-64 MC (100% <|content_thinking|> truncation) · 88.33% dev / 86.67% test 5-slice retention (91.7% Hebrew, 100% math & strict_format).",
    },
    {
      idx: 1,
      id: "1_trl_sft_no_replay",
      short: "1 · TRL SFT",
      family: "trl",
      color: "#ffba83",
      oom: false,
      vram: 60.421,
      timeS: 1214.05,
      tokS: 729,
      devMc: 12.5,
      devSyn: 0.0,
      devTr: 25.0,
      devKnow: 81.67,
      testTr: 45.83,
      testVec: 3.12,
      tttScore: 0.0,
      testKnow: 75.0,
      strictFmtDev: 100.0,
      note: "TRL 1.20 SFTTrainer (200 steps, no replay): reaches highest unseen binary-to-C translation (45.83%, 29.17% exact I/O), at the cost of -11.67 pp 5-slice forgetting (75.00% test know: strict_format 100%→75%, CS 75%→58.3%) & 0.0% raw-hex synthesis.",
    },
    {
      idx: 2,
      id: "2_trl_sft_replay",
      short: "2 · TRL SFT+Rp",
      family: "trl",
      color: "#ff8e8e",
      oom: false,
      vram: 60.422,
      timeS: 1200.77,
      tokS: 718,
      devMc: 16.67,
      devSyn: 0.0,
      devTr: 33.33,
      devKnow: 66.67,
      testTr: 29.17,
      testVec: 4.95,
      tttScore: 0.0,
      testKnow: 61.67,
      strictFmtDev: 75.0,
      note: "TRL 1.20 SFTTrainer (200 steps, unweighted replay): 29.17% test translation (25.0% C-equiv), while unweighted mixed replay collapses 5-slice retention to 61.67% (-25.00 pp: Hebrew 91.7%→58.3%, logic 66.7%→33.3%).",
    },
    {
      idx: 3,
      id: "3_myron_sft",
      short: "3 · myron SFT",
      family: "myron",
      color: "#7df1bf",
      oom: false,
      vram: 61.355,
      timeS: 1021.34,
      tokS: 844,
      devMc: 12.5,
      devSyn: 0.0,
      devTr: 25.0,
      devKnow: 86.67,
      testTr: 37.5,
      testVec: 0.0,
      tttScore: 0.0,
      testKnow: 88.33,
      strictFmtDev: 100.0,
      note: "myron SFT (200K 30.0-softcapped Chunked CE + On-Policy Self-Replay + WiSE-FT 0.98/0.95): 1,021.3s (844 tok/s, 1.18× faster than TRL), 37.50% unseen translation (+12.5 pp C-equiv vs TRL SFT+Rp), and 88.33% 5-slice retention (+1.7 pp vs Base, +26.7 pp vs TRL SFT+Rp; 0.0% raw-hex syn).",
    },
    {
      idx: 4,
      id: "4_trl_gkd_whitebox_small",
      short: "4 · TRL 594B OOM",
      family: "trl",
      color: "#ff8e8e",
      oom: true,
      vram: 87.24,
      timeS: 42.0,
      tokS: null,
      devMc: 0.0,
      devSyn: 0.0,
      devTr: 0.0,
      devKnow: 0.0,
      testTr: 0.0,
      testVec: 0.0,
      tttScore: 0.0,
      testKnow: 0.0,
      strictFmtDev: 0.0,
      note: "TRL 1.20 DistillationTrainer (co-resident 594B Inkling-2-Small → 26.4B Inkling-2-Mini): CUDA OOM at 87.24 GiB (co-resident BF16 teacher + student requires ~1,143.6 GiB on a 94.97 GiB GPU).",
    },
    {
      idx: 5,
      id: "5_myron_topk_kd",
      short: "5 · myron 594B KD",
      family: "myron",
      color: "#53cbb8",
      oom: false,
      vram: 61.356,
      timeS: 1069.57,
      tokS: 806,
      devMc: 16.67,
      devSyn: 0.0,
      devTr: 33.33,
      devKnow: 71.67,
      testTr: 29.17,
      testVec: 3.12,
      tttScore: 0.0,
      testKnow: 73.33,
      strictFmtDev: 8.33,
      note: "myron Top-128 KD from drinkme 4.14 bpw 594B Inkling-2-Small (313 shards = 559.9 MiB, 767.8× compression): 61.356 GiB (+744 KiB teacher VRAM!), 1,069.6s, lifts logic_quant 66.7%→91.7% (+25 pp) & CS 75%→83.3% (strict_format 0% due to 0 JSON replay rows in KD split).",
    },
    {
      idx: 6,
      id: "6_trl_grpo_verifiable",
      short: "6 · TRL GRPO",
      family: "trl",
      color: "#ffba83",
      oom: false,
      vram: 61.425,
      timeS: 1228.68,
      tokS: null,
      devMc: 16.67,
      devSyn: 0.0,
      devTr: 33.33,
      devKnow: 65.0,
      testTr: 29.17,
      testVec: 8.99,
      tttScore: 0.0,
      testKnow: 65.0,
      strictFmtDev: 58.33,
      note: "TRL 1.20 GRPOTrainer (16 silicon steps): 61.425 GiB, 1,228.7s, 29.17% test translation (8.99% syn vectors, 0% pass@1), but 5-slice retention drops to 65.00% (-21.67 pp, Hebrew collapses 91.7%→50.0%).",
    },
    {
      idx: 7,
      id: "7_myron_full_chained",
      short: "7 · myron Chained",
      family: "myron",
      color: "#7df1bf",
      oom: false,
      vram: 77.285,
      timeS: 5344.74,
      tokS: null,
      devMc: 16.67,
      devSyn: 0.0,
      devTr: 33.33,
      devKnow: 86.67,
      testTr: 29.17,
      testVec: 6.47,
      tttScore: 0.0,
      testKnow: 85.0,
      strictFmtDev: 75.0,
      note: "myron Chained (594B Top-128 KD → Mid-CoT Nudge+SMPO [6 pairs] → OnlineGrpoRecipe DAPO + 0G 30.0-softcapped Ref-KL): 29.17% translation, 85.00% 5-slice retention (+20.0 pp vs TRL GRPO), 100.0% Hebrew on dev & test (+50 pp vs TRL GRPO), and 0.0 bf16 zero-myron PEFT err (limit: 0% raw-hex syn pass@1).",
    },
  ];

  function renderDogfoodSvg() {
    const svg = document.getElementById("dogfood-svg");
    if (!svg) return;

    const isInkling = state.dfmodel === "inkling2_mini";
    const isGemma = state.dfmodel === "gemma3_12b";
    const arms = isInkling ? SLICE11_ARMS : isGemma ? SLICE10_ARMS : SLICE8_ARMS;
    const mode = state.dfview;
    const sel = arms[state.dfarm] || arms[7];
    let out = "";

    const titleEl = document.getElementById("dogfood-plate-title");
    if (titleEl) {
      titleEl.textContent = isInkling
        ? "8-Arm Head-to-Head · Inkling-2-Mini 26.4B Looped MoE (200K) vs TRL 1.20.0"
        : isGemma
          ? "8-Arm Head-to-Head · Gemma-3 12B VLM (262K) vs TRL 1.20.0"
          : "8-Arm Head-to-Head · Qwen3-1.7B (152K) vs TRL 1.20.0";
    }
    const badgeEl = document.getElementById("dogfood-hw-badge");
    if (badgeEl) {
      badgeEl.textContent = isGemma
        ? "Measured · 2× A100-SXM4-40GB"
        : "Measured · RTX PRO 6000 Blackwell";
    }

    if (mode === "resources") {
      const trained = arms.filter((a) => a.idx > 0);
      const maxVram = isInkling ? 95.0 : isGemma ? 78.0 : 14.5;
      const maxTime = isInkling ? 5500 : isGemma ? 1950 : 1600;
      const xV0 = 148;
      const wV = 180;
      const xT0 = 404;
      const wT = 148;

      out += `
        <text x="${xV0}" y="18" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600">TRAIN PEAK VRAM (GiB)</text>
        <text x="${xT0}" y="18" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600">WALL-CLOCK (SECONDS)</text>
      `;

      trained.forEach((a, i) => {
        const y = 32 + i * 37;
        const isSel = a.idx === sel.idx;
        const vw = Math.max(4, (a.vram / maxVram) * wV);
        const tw = Math.max(4, (a.timeS / maxTime) * wT);
        const vLabel = a.oom ? `${a.vram.toFixed(1)}G OOM` : `${a.vram.toFixed(2)}G`;
        const tLabel = a.oom ? "step 0 OOM" : `${Math.round(a.timeS)}s`;
        out += `
          <g class="svg-interactive-node" data-dfarm-pick="${a.idx}" tabindex="0" role="button" aria-label="Select ${esc(a.short)}">
            <rect x="4" y="${y - 4}" width="612" height="31" rx="4" fill="${isSel ? "#194856" : "transparent"}" stroke="${isSel ? "#7df1bf" : "none"}" stroke-width="1"/>
            <text x="12" y="${y + 15}" fill="${isSel ? "#ffffff" : a.color}" font-family="JetBrains Mono, monospace" font-size="10.4" font-weight="${a.family === "myron" ? "700" : "500"}">${esc(a.short)}</text>
            <rect x="${xV0}" y="${y + 3}" width="${wV}" height="16" rx="2" fill="#153540"/>
            <rect x="${xV0}" y="${y + 3}" width="${vw.toFixed(1)}" height="16" rx="2" fill="${a.color}"/>
            <text x="${(xV0 + vw + 6).toFixed(1)}" y="${y + 15}" fill="${a.oom ? "#ff8e8e" : "#e6f2f0"}" font-family="JetBrains Mono, monospace" font-size="9.5">${vLabel}</text>
            <rect x="${xT0}" y="${y + 3}" width="${wT}" height="16" rx="2" fill="#153540"/>
            <rect x="${xT0}" y="${y + 3}" width="${tw.toFixed(1)}" height="16" rx="2" fill="${a.color}"/>
            <text x="${(xT0 + tw + 6).toFixed(1)}" y="${y + 15}" fill="${a.oom ? "#ff8e8e" : "#e6f2f0"}" font-family="JetBrains Mono, monospace" font-size="9.6">${tLabel}</text>
          </g>
        `;
      });
    } else {
      const isDev = mode === "pareto_dev";
      const xL = 56;
      const xR = 594;
      const yT = 24;
      const yB = 246;
      const yPlotB = 232;
      const xMin = isInkling ? 55 : isGemma ? 40 : 10;
      const xSpan = isInkling ? 38 : isGemma ? 35 : 65;
      const xTicks = isInkling ? [58, 66, 74, 82, 90] : isGemma ? [45, 52, 60, 67, 74] : [15, 30, 45, 60, 75];
      const xOf = (kn) => xL + (Math.max(xMin, Math.min(xMin + xSpan, kn)) - xMin) / xSpan * (xR - xL);
      const yMax = isInkling ? (isDev ? 20 : 50) : isGemma && !isDev ? 18 : 15;
      const yTicks = isInkling ? (isDev ? [0, 5, 10, 15, 20] : [0, 12, 24, 36, 48]) : isGemma && !isDev ? [0, 4, 8, 12, 17] : [0, 4, 8, 12, 15];
      const yOf = (mc) => yPlotB - (Math.max(0, Math.min(yMax, mc)) / yMax) * (yPlotB - yT);

      xTicks.forEach((kx) => {
        const px = xOf(kx);
        out += `
          <line x1="${px.toFixed(1)}" y1="${yT}" x2="${px.toFixed(1)}" y2="${yB}" stroke="#24434c" stroke-width="1" shape-rendering="crispEdges"/>
          <text x="${px.toFixed(1)}" y="${yB + 16}" text-anchor="middle" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.8">${kx}%</text>
        `;
      });
      yTicks.forEach((my) => {
        const py = yOf(my);
        out += `
          <line x1="${xL}" y1="${py.toFixed(1)}" x2="${xR}" y2="${py.toFixed(1)}" stroke="#24434c" stroke-width="1" shape-rendering="crispEdges"/>
          <text x="${xL - 8}" y="${py + 4}" text-anchor="end" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.8">${my}%</text>
        `;
      });

      const p0 = arms[0];
      const p3 = arms[3];
      const p5 = arms[5];
      const p7 = arms[7];
      const getXY = (a) => [
        xOf(isDev ? a.devKnow : a.testKnow),
        yOf(isDev ? a.devMc : a.testTr),
      ];
      const [x3, y3] = getXY(p3);
      const [x5, y5] = getXY(p5);
      const [x7, y7] = getXY(p7);
      const [x0, y0] = getXY(p0);
      const chainPts = isInkling
        ? `${x0.toFixed(1)},${y0.toFixed(1)} ${x5.toFixed(1)},${y5.toFixed(1)} ${x7.toFixed(1)},${y7.toFixed(1)} ${x3.toFixed(1)},${y3.toFixed(1)}`
        : `${x0.toFixed(1)},${y0.toFixed(1)} ${x5.toFixed(1)},${y5.toFixed(1)} ${x7.toFixed(1)},${y7.toFixed(1)}`;
      out += `
        <polyline points="${chainPts}" fill="none" stroke="#53cbb8" stroke-width="1.6" stroke-dasharray="4 3"/>
      `;

      const labelOffsets = isInkling
        ? isDev
          ? {
              0: [-8, -10, "end"],
              1: [-9, 13, "end"],
              2: [9, -9, "start"],
              3: [-9, -8, "end"],
              4: [9, -8, "start"],
              5: [9, 5, "start"],
              6: [9, 13, "start"],
              7: [-9, -9, "end"],
            }
          : {
              0: [-8, -10, "end"],
              1: [9, 4, "start"],
              2: [9, -9, "start"],
              3: [-9, -8, "end"],
              4: [9, -8, "start"],
              5: [9, 5, "start"],
              6: [9, 13, "start"],
              7: [-9, 13, "end"],
            }
        : isGemma
        ? isDev
          ? {
              0: [0, -12, "middle"],
              1: [-8, -9, "end"],
              2: [-9, -8, "end"],
              3: [9, 5, "start"],
              4: [9, 4, "start"],
              5: [9, 5, "start"],
              6: [9, -8, "start"],
              7: [0, -12, "middle"],
            }
          : {
              0: [-7, -11, "end"],
              1: [8, 13, "start"],
              2: [-9, -8, "end"],
              3: [0, -11, "middle"],
              4: [-7, 14, "end"],
              5: [9, -8, "start"],
              6: [9, 4, "start"],
              7: [0, 15, "middle"],
            }
        : isDev
          ? {
              0: [0, -11, "middle"],
              1: [9, -6, "start"],
              2: [-9, -8, "end"],
              3: [9, -8, "start"],
              4: [-9, -9, "end"],
              5: [-9, -9, "end"],
              6: [9, 13, "start"],
              7: [-10, 4, "end"],
            }
          : {
              0: [-8, -10, "end"],
              1: [9, 4, "start"],
              2: [9, -7, "start"],
              3: [-9, -10, "end"],
              4: [0, -11, "middle"],
              5: [9, -8, "start"],
              6: [9, 5, "start"],
              7: [-9, 13, "end"],
            };

      arms.forEach((a) => {
        const [cx, cy] = getXY(a);
        const isSel = a.idx === sel.idx;
        const off = labelOffsets[a.idx] || [8, -6, "start"];
        const r = isSel ? 7.5 : a.family === "myron" ? 6 : 5;
        out += `
          <g class="svg-interactive-node" data-dfarm-pick="${a.idx}" tabindex="0" role="button" aria-label="Inspect ${esc(a.short)}">
            <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${a.color}" stroke="${isSel ? "#ffffff" : "#0c232b"}" stroke-width="${isSel ? "2.4" : "1.5"}"/>
            <text x="${(cx + off[0]).toFixed(1)}" y="${(cy + off[1]).toFixed(1)}" text-anchor="${off[2]}" fill="${isSel ? "#ffffff" : a.color}" font-family="JetBrains Mono, monospace" font-size="10" font-weight="${a.family === "myron" || isSel ? "700" : "500"}">${esc(a.short)}</text>
          </g>
        `;
      });

      const sliceLabel = isInkling ? "5-Slice (4 General + Hebrew)" : "4-Slice";
      out += `
        <text x="${(xL + xR) / 2}" y="284" text-anchor="middle" fill="#b9cfd5" font-family="Public Sans, sans-serif" font-size="11">${isDev ? `Dev Held-Out ${sliceLabel} Knowledge Retention (%)` : `Unseen Test Held-Out ${sliceLabel} Knowledge Retention (%)`}</text>
        <text x="15" y="${(yT + yB) / 2}" text-anchor="middle" fill="#b9cfd5" font-family="Public Sans, sans-serif" font-size="11" transform="rotate(-90 15 ${(yT + yB) / 2})">${isDev ? "Dev Silicon MC Pass (%)" : "Test x86-64 Translation (%)"}</text>
      `;
    }

    svg.innerHTML = out;
    svg.querySelectorAll("[data-dfarm-pick]").forEach((node) => {
      const pick = () => {
        state.dfarm = Number(node.getAttribute("data-dfarm-pick"));
        syncUrl();
        renderDogfoodSvg();
      };
      node.addEventListener("click", pick);
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          pick();
        }
      });
    });

    document.querySelectorAll("[data-dfmodel-btn]").forEach((b) => {
      b.setAttribute("aria-pressed", b.getAttribute("data-dfmodel-btn") === state.dfmodel ? "true" : "false");
    });
    document.querySelectorAll("[data-dfview-btn]").forEach((b) => {
      b.setAttribute("aria-pressed", b.getAttribute("data-dfview-btn") === state.dfview ? "true" : "false");
    });

    document.getElementById("df-ro-arm").textContent = sel.short;
    document.getElementById("df-ro-res").textContent =
      sel.idx === 0
        ? "Untrained Reference"
        : sel.oom
          ? `${sel.vram.toFixed(2)} GiB · CUDA OOM (step 0)`
          : `${sel.vram.toFixed(3)} GiB · ${sel.timeS.toFixed(1)}s` + (sel.tokS ? ` (${(sel.tokS / 1000).toFixed(2)}k/s)` : "");
    document.getElementById("df-ro-mc").textContent =
      `Dev ${sel.devMc.toFixed(1)}% (Syn ${sel.devSyn.toFixed(1)}%) · Test Tr ${sel.testTr.toFixed(1)}%`;
    document.getElementById("df-ro-know").textContent =
      `Dev ${sel.devKnow.toFixed(1)}% · Test ${sel.testKnow.toFixed(1)}%`;
    document.getElementById("dogfood-caption").textContent = sel.note;
  }

  function renderHarvesterSvg() {
    const svg = document.getElementById("harvester-svg");
    if (!svg) return;

    // Measured flight-recorder trajectory from benchmarks/receipts/slice8_harvester_control.json
    const samples = [
      { t: 0.0, frac: 0.0 },
      { t: 2.25, frac: 0.0 },
      { t: 12.7, frac: 17.26 },
      { t: 13.07, frac: 16.77 },
      { t: 18.54, frac: 37.46 },
      { t: 22.57, frac: 72.65 },
      { t: 38.36, frac: 62.44 },
    ];

    const xL = 52;
    const xR = 524;
    const yT = 26;
    const yB = 238;
    const xOf = (t) => xL + (t / 40) * (xR - xL);
    const yOf = (pct) => yB - (pct / 100) * (yB - yT);

    let out = "";
    [0, 10, 20, 30, 40].forEach((tx) => {
      const px = xOf(tx);
      out += `
        <line x1="${px.toFixed(1)}" y1="${yT}" x2="${px.toFixed(1)}" y2="${yB}" stroke="#24434c" stroke-width="1" shape-rendering="crispEdges"/>
        <text x="${px.toFixed(1)}" y="${yB + 16}" text-anchor="middle" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.8">${tx}s</text>
      `;
    });
    [0, 25, 50, 75, 100].forEach((py) => {
      const yy = yOf(py);
      out += `
        <line x1="${xL}" y1="${yy.toFixed(1)}" x2="${xR}" y2="${yy.toFixed(1)}" stroke="${py === 100 ? "#53cbb8" : "#24434c"}" stroke-width="${py === 100 ? "1.4" : "1"}" stroke-dasharray="${py === 100 ? "4 3" : "none"}" shape-rendering="crispEdges"/>
        <text x="${xL - 8}" y="${yy + 4}" text-anchor="end" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.8">${py}%</text>
      `;
    });

    // Uncontrolled baseline horizontal reference at 3.7% of ceiling
    const yBase = yOf(3.7);
    out += `
      <line x1="${xL}" y1="${yBase.toFixed(1)}" x2="${xR}" y2="${yBase.toFixed(1)}" stroke="#ff8e8e" stroke-width="1.6" stroke-dasharray="5 3"/>
      <text x="${xR - 4}" y="${(yBase - 6).toFixed(1)}" text-anchor="end" fill="#ff8e8e" font-family="JetBrains Mono, monospace" font-size="9.8">Uncontrolled baseline: 3.7% ceiling (0.142/s · 544.7s tail)</text>
      <text x="${xL + 6}" y="${yOf(100) + 14}" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="9.8">3-Constraint Roofline Physical Ceiling (1.002 traces/s)</text>
    `;

    // Live control.json hot-mutation vertical marker at t = 13.1s
    const xMut = xOf(13.1);
    out += `
      <line x1="${xMut.toFixed(1)}" y1="${yT}" x2="${xMut.toFixed(1)}" y2="${yB}" stroke="#ffba83" stroke-width="1.5" stroke-dasharray="3 3"/>
      <rect x="${(xL + 6).toFixed(1)}" y="54" width="144" height="36" rx="4" fill="#0c232b" stroke="#ffba83" stroke-width="1"/>
      <text x="${(xL + 12).toFixed(1)}" y="69" fill="#ffba83" font-family="JetBrains Mono, monospace" font-size="9.0" font-weight="600">t=13.1s control.json</text>
      <text x="${(xL + 12).toFixed(1)}" y="83" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="8.8">conc 12→14 · bud→1400</text>
    `;

    // Controlled v3 flight-recorder polyline
    const pts = samples.map((s) => `${xOf(s.t).toFixed(1)},${yOf(s.frac).toFixed(1)}`).join(" ");
    out += `<polyline points="${pts}" fill="none" stroke="#7df1bf" stroke-width="2.4"/>`;
    samples.forEach((s, idx) => {
      const px = xOf(s.t);
      const py = yOf(s.frac);
      out += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${idx === 5 || idx === 6 ? "5" : "3.5"}" fill="#7df1bf" stroke="#0c232b" stroke-width="1.5"/>`;
    });

    out += `
      <text x="${(xOf(22.57) + 8).toFixed(1)}" y="${(yOf(72.65) - 6).toFixed(1)}" fill="#7df1bf" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600">72.7% peak (0.798/s)</text>
      <text x="${(xOf(38.36) - 8).toFixed(1)}" y="${(yOf(62.44) - 9).toFixed(1)}" text-anchor="end" fill="#ffffff" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600">24/24 Turn-1 @ 38.36s (62.4%)</text>
      <text x="${(xL + xR) / 2}" y="282" text-anchor="middle" fill="#b9cfd5" font-family="Public Sans, sans-serif" font-size="11">Harvest Elapsed Wall-Clock (s) · Qwen Pro Subscription (qwen4-max + qwen3.8-flash)</text>
      <text x="14" y="${(yT + yB) / 2}" text-anchor="middle" fill="#b9cfd5" font-family="Public Sans, sans-serif" font-size="11" transform="rotate(-90 14 ${(yT + yB) / 2})">Pace (% of Roofline Ceiling)</text>
    `;

    svg.innerHTML = out;
  }

  // ---------------------------------------------------------------------------
  // 4D. Slice 16 Glimmer 1.5 on Apple Silicon
  //     (#glimmer-three-svg, #glimmer-memory-svg, #glimmer-kv-svg, #glimmer-rows-svg, #glimmer-cache-svg,
  //      #glimmer-head-svg, #glimmer-quality-svg, #glimmer-speed-svg, #glimmer-depth-svg)
  // ---------------------------------------------------------------------------
  // Measured in benchmarks/receipts/quant/glimmer15/gate-v2/ (Apple M5 Pro, 64 GB; clean panel, 32,704 positions).
  // kl and top1 place the point at receipt precision; klText and top1Text are the values as JOURNAL.md reports them.
  // Meta INT4 comes before 4-bit rounding so the smaller dot draws on top of it: the two land together.
  const GLIMMER_BUILDS = [
    { name: "BF16 scored twice", kl: 0.000298, top1: 99.47, klText: "0.0003", top1Text: "99.5%", color: "#b9cfd5", label: [9, -9, "start"] },
    { name: "8-bit rounding", kl: 0.000464, top1: 99.36, klText: "0.0005", top1Text: "99.4%", color: "#a2cfff", label: [10, 4, "start"] },
    { name: "6-bit rounding", kl: 0.00392, top1: 97.83, klText: "0.0039", top1Text: "97.8%", color: "#a2cfff", label: [10, 4, "start"] },
    { name: "oQ5e from BF16", kl: 0.00821, top1: 96.98, klText: "0.0082", top1Text: "97.0%", color: "#7df1bf", label: [10, 4, "start"], strong: true },
    { name: "5-bit rounding", kl: 0.01462, top1: 96.18, klText: "0.0146", top1Text: "96.2%", color: "#a2cfff", label: [-10, 4, "end"] },
    { name: "oQ4e, the 48 GB build", kl: 0.034256, top1: 94.09, klText: "0.0343", top1Text: "94.1%", color: "#7df1bf", label: [-11, 4, "end"], strong: true },
    { name: "Meta INT4", kl: 0.05585, top1: 92.3, klText: "0.056", top1Text: "92.3%", color: "#ffba83", label: [-11, 18, "end"], strong: true },
    { name: "4-bit rounding", kl: 0.05270, top1: 92.38, klText: "0.053", top1Text: "92.4%", color: "#a2cfff", label: [-9, -10, "end"] },
  ];

  // Measured in benchmarks/receipts/quant/glimmer15/speed/tasks-*.json and fit48/tasks.json
  // (oMLX 0.8.7, eight mixed tasks, 9,216 sampled tokens each). Routing-fix rows: tasks-routefix-*.json.
  const GLIMMER_DECODE = [
    {
      group: "INT4 import · group 64",
      rows: [
        { name: "No drafter", tokS: 16.43, text: "16.4" },
        { name: "INT4 assistant, trained grid", tokS: 34.54, text: "34.5", drafter: true },
        { name: "BF16 assistant, 4-bit by oMLX", tokS: 34.65, text: "34.7", drafter: true },
        { name: "INT4 assistant + routing fix", tokS: 41.15, text: "41.2", drafter: true, fix: true },
      ],
    },
    {
      group: "INT4 import · group 128",
      rows: [
        { name: "No drafter", tokS: 17.58, text: "17.6" },
        { name: "INT4 assistant, trained grid", tokS: 22.61, text: "22.6", drafter: true },
        { name: "BF16 assistant, 4-bit by oMLX", tokS: 29.66, text: "29.7", drafter: true },
        { name: "BF16 assistant, left in BF16", tokS: 26.91, text: "26.9", drafter: true },
        { name: "INT4 assistant + routing fix", tokS: 45.07, text: "45.1", drafter: true, fix: true },
      ],
    },
    {
      group: "oQ5e · 5-bit build from BF16",
      rows: [
        { name: "No drafter", tokS: 13.36, text: "13.4" },
        { name: "INT4 assistant", tokS: 32.12, text: "32.1", drafter: true },
        { name: "BF16 assistant, 4-bit by oMLX", tokS: 31.71, text: "31.7", drafter: true },
      ],
    },
    {
      group: "oQ4e · the 48 GB build",
      rows: [{ name: "INT4 assistant + routing fix", tokS: 40.48, text: "40.5", drafter: true, fix: true }],
    },
  ];

  // Measured in benchmarks/receipts/quant/glimmer15/speed/qmm-rows.json (MLX 0.32.5, 6656 to 19968 projection, 4 bits, ms).
  const GLIMMER_QMM_ROWS = [1, 2, 3, 4, 5, 6, 8, 9, 12, 16];
  const GLIMMER_QMM = [
    { name: "group 64", color: "#7df1bf", ms: [0.44, 0.431, 0.44, 0.433, 0.435, 0.435, 0.434, 0.435, 0.435, 0.436], labelDy: -12 },
    { name: "group 128", color: "#a2cfff", ms: [0.426, 0.441, 0.444, 0.412, 0.415, 0.418, 0.421, 0.42, 0.419, 0.421], labelDy: 18 },
  ];

  // One-row forward as recorded in JOURNAL.md, 2026-12-19 05:10 (tools/quant/verify_rows_profile.py).
  // Nine-row forward, stock MLX against oMLX's routed kernels: speed/route-mlx-g{64,128}-bf16-{stock,armed}.json.
  // before and after are server decode in tok/s without and with the routing fix.
  const GLIMMER_CYCLE = [
    { group: "Group 64", forward1: 64, stock9: 71.4, routed9: 94.1, before: "34.5", after: "41.2" },
    { group: "Group 128", forward1: 56, stock9: 69.2, routed9: 160.2, before: "22.6", after: "45.1" },
  ];

  // Measured in benchmarks/receipts/quant/glimmer15/depth/profile-affine8.json
  // (the 48 GB build, 8-bit KV, caches fabricated at depth). Seconds for one 2,048-token prefill chunk,
  // milliseconds for a one-row step and a 9-row verify. The totals are the plain timings; the global
  // attention share comes from the instrumented pass, the way JOURNAL.md pairs them.
  const GLIMMER_DEPTH = [
    { depth: "0", prefill: 4.118, prefillGlobal: 0.057, tokS: 497, step: 62.3, stepGlobal: 3.8, verify: 81.1, verifyGlobal: 5.5 },
    { depth: "50K", prefill: 5.986, prefillGlobal: 1.113, tokS: 342, step: 64.7, stepGlobal: 5.8, verify: 98.8, verifyGlobal: 18.4 },
    { depth: "100K", prefill: 6.653, prefillGlobal: 2.051, tokS: 308, step: 69.2, stepGlobal: 7.8, verify: 108.4, verifyGlobal: 29.7 },
    { depth: "250K", prefill: 10.222, prefillGlobal: 5.454, tokS: 200, step: 72.4, stepGlobal: 13.2, verify: 149.0, verifyGlobal: 67.3 },
    { depth: "500K", prefill: 14.931, prefillGlobal: 10.584, tokS: 137, step: 79.6, stepGlobal: 20.7, verify: 199.5, verifyGlobal: 120.6 },
    { depth: "1M", prefill: 25.841, prefillGlobal: 21.868, tokS: 79, step: 96.1, stepGlobal: 37.4, verify: 319.1, verifyGlobal: 239.1 },
  ];

  // Measured in benchmarks/receipts/quant/glimmer15/full-cache/ (cold-, restart- and turns-1100000.json):
  // the 48 GB build, 8-bit KV, oMLX's paged SSD cache on, a 988,214-token prompt. Seconds on the client's clock.
  const GLIMMER_CACHE = [
    { name: "Cold read", ttft: 7441.24, text: "2 h 04 min", cold: true },
    { name: "After a server restart", ttft: 10.78, text: "10.8 s" },
    { name: "Next turn", ttft: 7.42, text: "7.4 s" },
    { name: "Another task, same document", ttft: 22.41, text: "22.4 s" },
    { name: "Repeat", ttft: 6.16, text: "6.2 s" },
  ];
  // Disk cost per token as recorded in JOURNAL.md, 2026-12-19 11:05. The stored 988K session takes 46 GB (16:40).
  const GLIMMER_CACHE_DISK = { perTokenKb: 47, slidingKb: 40 };

  // Three sessions at once, tok/s each, every global layer at 8 bits. Branches: all-fixes/short-all-{1,2}.json,
  // doc-all-{1,2}.json (first round dropped, as job.log does), big-256.json and big-700.json.
  // Stock main: upstream/fixed-heads/short-affine8-all-main.json and doc-affine8-all-main.json.
  // medians holds one value per fresh server.
  const GLIMMER_THREE = [
    {
      group: "Short prompts",
      rows: [
        { name: "Stock oMLX main", best: 13.04, medians: [12.74], medianText: "12.7" },
        { name: "My branches", best: 32.89, medians: [28.04, 27.96], medianText: "28.0", ours: true },
      ],
    },
    {
      group: "64K-token document",
      rows: [
        { name: "Stock oMLX main", best: 11.57, medians: [11.52], medianText: "11.5" },
        { name: "My branches", best: 20.25, medians: [16.95, 17.9], medianText: "17.0, 17.9", ours: true },
      ],
    },
    {
      group: "988K-token document",
      rows: [
        { name: "Stock oMLX main" },
        { name: "My branches, 256 tokens", best: 7.17, medians: [5.72], medianText: "5.7", ours: true },
        { name: "My branches, 700 tokens", best: 7.12, medians: [6.78], medianText: "6.8", ours: true },
      ],
    },
  ];

  // Process footprint in GB, [seconds from server start, value] at each change. One sample per second.
  // Before: three-1m/footprint-glimmer15-v3.log. After: three-1m-leave-fix/footprint.log.
  // peak is the process's own phys_footprint_peak from each job.log.
  const GLIMMER_MEMORY_BEFORE = {
    peak: 59,
    points: [
      [0, 0.2], [1, 11], [2, 17], [5, 19], [6, 20], [10, 22], [11, 24], [12, 26], [13, 27], [16, 29], [17, 31], [18, 33],
      [19, 35], [20, 38], [21, 40], [22, 43], [23, 42], [24, 43], [26, 44], [35, 45], [69, 44], [70, 48], [72, 46], [73, 33],
      [74, 27], [76, 22], [82, 25], [83, 28], [84, 29], [86, 30], [87, 32], [88, 34], [89, 37], [91, 38], [92, 42], [93, 44],
      [95, 45], [107, 42], [112, 43], [132, 51], [133, 39], [135, 40], [136, 33], [137, 34], [141, 47], [143, 21], [145, 22], [149, 24],
      [150, 27], [151, 29], [153, 32], [154, 34], [156, 36], [157, 39], [158, 40], [159, 42], [160, 44], [162, 45], [189, 43], [210, 42],
      [211, 43], [254, 57], [255, 42], [256, 36], [258, 39], [259, 29], [261, 23], [266, 24], [267, 27], [268, 30], [270, 31], [271, 33],
      [273, 35], [274, 37], [275, 38], [276, 42], [277, 45], [279, 46], [303, 43], [305, 44], [372, 55], [373, 57], [374, 41], [375, 38],
      [376, 34], [379, 47], [381, 27], [384, 27],
    ],
  };
  const GLIMMER_MEMORY_AFTER = {
    peak: 45,
    points: [
      [0, 0.2], [1, 11], [2, 17], [5, 20], [10, 22], [11, 24], [12, 25], [13, 27], [16, 28], [17, 30], [18, 32], [19, 34],
      [20, 33], [23, 34], [24, 35], [28, 37], [29, 39], [30, 40], [31, 41], [32, 40], [39, 41], [41, 42], [66, 43], [119, 42],
      [120, 41], [122, 34], [123, 35], [127, 34], [128, 35], [129, 22], [130, 23], [136, 26], [137, 29], [139, 30], [140, 31], [141, 33],
      [143, 34], [144, 36], [145, 38], [146, 37], [147, 43], [149, 42], [150, 43], [154, 44], [163, 43], [186, 42], [187, 43], [188, 36],
      [191, 37], [193, 36], [194, 30], [195, 23], [199, 25], [201, 27], [202, 29], [204, 32], [205, 34], [206, 36], [207, 37], [208, 36],
      [210, 42], [211, 44], [212, 42], [213, 43], [214, 44], [241, 43], [254, 36], [255, 37], [257, 36], [258, 29], [260, 23], [264, 24],
      [265, 27], [266, 29], [267, 30], [268, 32], [270, 34], [271, 35], [272, 37], [273, 38], [274, 39], [275, 43], [279, 44], [282, 43],
      [285, 44], [321, 43], [337, 44], [371, 43], [373, 44], [380, 43], [381, 30], [387, 23], [391, 25], [393, 27], [394, 29], [395, 30],
      [396, 32], [397, 33], [398, 36], [399, 38], [402, 41], [403, 44], [404, 42], [405, 43], [406, 44], [416, 43], [417, 44], [444, 43],
      [447, 44], [489, 43], [492, 44], [503, 36], [503, 36],
    ],
  };
  // MLX's own counters with three sessions decoding: memory-1m/summary.txt (GiB).
  const GLIMMER_FLOOR = { weights: 18.93, live: 38.76 };

  // Measured in benchmarks/receipts/quant/glimmer15/kv-quality/kv-quality-65536.json:
  // KL of 8-bit KV on every global layer to native KV, one value per 2,048-token chunk.
  const GLIMMER_KV_KL = [
    0.000547, 0.000723, 0.000761, 0.000577, 0.001228, 0.001124, 0.000926, 0.000930,
    0.000775, 0.000895, 0.000629, 0.000780, 0.000756, 0.001017, 0.000832, 0.000862,
    0.000814, 0.000644, 0.000713, 0.000752, 0.000697, 0.000771, 0.000773, 0.000704,
    0.000578, 0.000594, 0.000537, 0.000727, 0.000766, 0.000826, 0.000598, 0.000590,
  ];
  const GLIMMER_KV_SUMMARY = { kl: 0.000764, weightsKl: 0.0343 };

  // Measured in benchmarks/receipts/quant/glimmer15/depth/attention-rows/forward-{before,after}.json
  // (the 48 GB build, 8-bit KV, caches fabricated at depth). Milliseconds for one whole forward.
  const GLIMMER_ROWS = [
    { depth: "250K", rows: [["1 row", 73.33, 71.74], ["3 rows", 109.33, 97.03], ["9 rows", 159.95, 113.56]] },
    { depth: "1M", rows: [["1 row", 97.58, 89.55], ["3 rows", 172.65, 121.48], ["9 rows", 348.57, 196.49]] },
  ];

  // store-400k/evicted-head.txt and store-398k-fixed/{job.log,first.json}.
  const GLIMMER_HEAD = { blocks: 195, evicted: 46 };

  const GMONO = 'font-family="JetBrains Mono, monospace"';

  function renderGlimmerThreeSvg() {
    const svg = document.getElementById("glimmer-three-svg");
    if (!svg) return;
    const x0 = 190;
    const wB = 212;
    const max = 35;
    let out = `
      <rect x="12" y="11" width="10" height="10" rx="2" fill="#7df1bf"/>
      <rect x="26" y="11" width="10" height="10" rx="2" fill="#a2cfff"/>
      <text x="44" y="20" fill="#e6f2f0" ${GMONO} font-size="9.8">Best answer</text>
      <line x1="142" y1="9" x2="142" y2="23" stroke="#ffffff" stroke-width="2"/>
      <text x="152" y="20" fill="#e6f2f0" ${GMONO} font-size="9.8">Median, one tick per server</text>
    `;
    let y = 42;
    GLIMMER_THREE.forEach((g) => {
      out += `<text x="12" y="${y + 11}" fill="#9ce9cd" ${GMONO} font-size="10.2" font-weight="600">${esc(g.group.toUpperCase())}</text>`;
      y += 20;
      g.rows.forEach((r) => {
        out += `
          <text x="12" y="${y + 15}" fill="${r.ours ? "#e6f2f0" : "#b9cfd5"}" ${GMONO} font-size="10">${esc(r.name)}</text>
        `;
        if (r.best === undefined) {
          out += `<text x="${x0}" y="${y + 15}" fill="#9bb7bf" ${GMONO} font-size="9.8">not run at this depth</text>`;
        } else {
          const w = (r.best / max) * wB;
          out += `
            <rect x="${x0}" y="${y + 3}" width="${wB}" height="16" rx="2" fill="#153540"/>
            <rect x="${x0}" y="${y + 3}" width="${w.toFixed(1)}" height="16" rx="2" fill="${r.ours ? "#7df1bf" : "#a2cfff"}"/>
          `;
          r.medians.forEach((m) => {
            const px = x0 + (m / max) * wB;
            out += `<line x1="${px.toFixed(1)}" y1="${y + 1}" x2="${px.toFixed(1)}" y2="${y + 21}" stroke="#0c232b" stroke-width="4"/><line x1="${px.toFixed(1)}" y1="${y + 1}" x2="${px.toFixed(1)}" y2="${y + 21}" stroke="#ffffff" stroke-width="2"/>`;
          });
          out += `
            <text x="${x0 + wB + 10}" y="${y + 15}" fill="${r.ours ? "#ffffff" : "#e6f2f0"}" ${GMONO} font-size="9.8"><tspan font-weight="700">up to ${r.best.toFixed(1)}</tspan><tspan fill="#9bb7bf"> · median ${r.medianText}</tspan></text>
          `;
        }
        y += 27;
      });
      y += 14;
    });
    svg.setAttribute(
      "aria-label",
      "Decode speed of each of three sessions at once, in tokens per second. " +
        GLIMMER_THREE.map(
          (g) => g.group + ": " + g.rows.map((r) => (r.best === undefined ? r.name + " not run" : `${r.name} up to ${r.best.toFixed(1)}, median ${r.medianText}`)).join("; ")
        ).join(". ") +
        "."
    );
    svg.innerHTML = out;
  }

  function renderGlimmerMemorySvg() {
    const svg = document.getElementById("glimmer-memory-svg");
    if (!svg) return;
    const xL = 44;
    const xR = 596;
    const yT = 44;
    const yB = 226;
    const tMax = 510;
    const xOf = (s) => xL + (s / tMax) * (xR - xL);
    const yOf = (gb) => yB - (gb / 64) * (yB - yT);
    const path = (pts) =>
      pts.map((p, i) => (i === 0 ? `M ${xOf(p[0]).toFixed(1)} ${yOf(p[1]).toFixed(1)}` : `H ${xOf(p[0]).toFixed(1)} V ${yOf(p[1]).toFixed(1)}`)).join(" ");
    let out = `
      <text x="12" y="20" fill="#9ce9cd" ${GMONO} font-size="10.2" font-weight="600">PROCESS FOOTPRINT (GB)</text>
      <line x1="236" y1="16" x2="254" y2="16" stroke="#ffba83" stroke-width="2"/>
      <text x="260" y="20" fill="#e6f2f0" ${GMONO} font-size="9.8">Before · peak ${GLIMMER_MEMORY_BEFORE.peak} GB</text>
      <line x1="420" y1="16" x2="438" y2="16" stroke="#7df1bf" stroke-width="2"/>
      <text x="444" y="20" fill="#e6f2f0" ${GMONO} font-size="9.8">After · peak ${GLIMMER_MEMORY_AFTER.peak} GB</text>
    `;
    [0, 16, 32, 48, 64].forEach((g) => {
      const yy = yOf(g);
      out += `
        <line x1="${xL}" y1="${yy.toFixed(1)}" x2="${xR}" y2="${yy.toFixed(1)}" stroke="#24434c" stroke-width="1" shape-rendering="crispEdges"/>
        <text x="${xL - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" fill="#9bb7bf" ${GMONO} font-size="9.8">${g}</text>
      `;
    });
    [0, 2, 4, 6, 8].forEach((m) => {
      out += `<text x="${xOf(m * 60).toFixed(1)}" y="${yB + 16}" text-anchor="middle" fill="#9bb7bf" ${GMONO} font-size="9.8">${m} min</text>`;
    });
    const yF = yOf(GLIMMER_FLOOR.live);
    out += `
      <path d="${path(GLIMMER_MEMORY_BEFORE.points)}" fill="none" stroke="#ffba83" stroke-width="1.6" stroke-linejoin="round"/>
      <path d="${path(GLIMMER_MEMORY_AFTER.points)}" fill="none" stroke="#7df1bf" stroke-width="1.8" stroke-linejoin="round"/>
      <line x1="${xL}" y1="${yF.toFixed(1)}" x2="${xR}" y2="${yF.toFixed(1)}" stroke="#a2cfff" stroke-width="1.4" stroke-dasharray="5 4"/>
      <text x="${xR}" y="${yB - 6}" text-anchor="end" fill="#a2cfff" ${GMONO} font-size="9.8">Dashed: the floor, ${GLIMMER_FLOOR.live.toFixed(1)} GiB of weights and KV</text>
    `;

    // What three sessions hold while they decode.
    const wB = xR - 12;
    const scale = wB / 48;
    const wW = GLIMMER_FLOOR.weights * scale;
    const kv = GLIMMER_FLOOR.live - GLIMMER_FLOOR.weights;
    const wK = kv * scale;
    const wP = 3 * scale;
    out += `
      <text x="12" y="270" fill="#9ce9cd" ${GMONO} font-size="10.2" font-weight="600">THREE SESSIONS DECODING, ON A 48 GB SCALE (GiB)</text>
      <rect x="12" y="280" width="${wB}" height="18" rx="2" fill="#153540"/>
      <rect x="12" y="280" width="${wW.toFixed(1)}" height="18" rx="2" fill="#a2cfff"/>
      <rect x="${(12 + wW).toFixed(1)}" y="280" width="${wK.toFixed(1)}" height="18" fill="#7df1bf"/>
      <rect x="${(12 + wW + wK).toFixed(1)}" y="280" width="${wP.toFixed(1)}" height="18" fill="#ffba83"/>
      <text x="12" y="315" fill="#a2cfff" ${GMONO} font-size="9.8">Weights, drafter · 18.9</text>
      <text x="${(12 + wW).toFixed(1)}" y="315" fill="#7df1bf" ${GMONO} font-size="9.8">KV · 19.8</text>
      <text x="${(12 + wW + wK).toFixed(1)}" y="315" fill="#ffba83" ${GMONO} font-size="9.8">Process · about 3</text>
      <text x="12" y="333" fill="#9bb7bf" ${GMONO} font-size="9.6">A join holds up to 6.7 GiB more of freed buffers for a moment.</text>
    `;
    svg.setAttribute(
      "aria-label",
      "Process footprint over time for three 988K-token sessions. Before the leave fix it spikes when a session finishes, to a peak of 59 GB. After the fix it stays at 44 GB or less in the samples, with a process peak of 45 GB. The floor is 38.8 GiB: 18.9 of weights with the drafter and 19.8 of KV."
    );
    svg.innerHTML = out;
  }

  function renderGlimmerKvSvg() {
    const svg = document.getElementById("glimmer-kv-svg");
    if (!svg) return;
    const xL = 62;
    const xR = 596;
    const yT = 48;
    const yB = 262;
    const lo = Math.log10(0.0001);
    const hi = Math.log10(0.1);
    const xOf = (tok) => xL + (tok / 65536) * (xR - xL);
    const yOf = (kl) => yB - ((Math.log10(kl) - lo) / (hi - lo)) * (yB - yT);
    let out = `
      <text x="12" y="20" fill="#9ce9cd" ${GMONO} font-size="10.2" font-weight="600">KL TO THE SAME MODEL WITH NATIVE KV (log scale)</text>
    `;
    [0.0001, 0.001, 0.01, 0.1].forEach((k) => {
      const yy = yOf(k);
      out += `
        <line x1="${xL}" y1="${yy.toFixed(1)}" x2="${xR}" y2="${yy.toFixed(1)}" stroke="#24434c" stroke-width="1" shape-rendering="crispEdges"/>
        <text x="${xL - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" fill="#9bb7bf" ${GMONO} font-size="9.8">${k}</text>
      `;
    });
    [0, 16, 32, 48, 64].forEach((k) => {
      out += `<text x="${xOf(k * 1024).toFixed(1)}" y="${yB + 16}" text-anchor="middle" fill="#9bb7bf" ${GMONO} font-size="9.8">${k === 0 ? "0" : k + "K"}</text>`;
    });
    const pts = GLIMMER_KV_KL.map((k, i) => [xOf(i * 2048 + 1024), yOf(k)]);
    const yW = yOf(GLIMMER_KV_SUMMARY.weightsKl);
    out += `
      <line x1="${xL}" y1="${yW.toFixed(1)}" x2="${xR}" y2="${yW.toFixed(1)}" stroke="#ffba83" stroke-width="1.6" stroke-dasharray="5 4"/>
      <text x="${xR}" y="${(yW - 8).toFixed(1)}" text-anchor="end" fill="#ffba83" ${GMONO} font-size="9.8" font-weight="600">The weights, against BF16 · 0.034</text>
      <polyline points="${pts.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ")}" fill="none" stroke="#7df1bf" stroke-width="1.6"/>
    `;
    pts.forEach((p) => {
      out += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3" fill="#7df1bf" stroke="#0c232b" stroke-width="1"/>`;
    });
    out += `
      <text x="${xR}" y="${(yOf(GLIMMER_KV_SUMMARY.kl) + 32).toFixed(1)}" text-anchor="end" fill="#7df1bf" ${GMONO} font-size="9.8" font-weight="600">8-bit KV · 0.00076 · 99.1% same top token</text>
      <text x="${(xL + xR) / 2}" y="${yB + 42}" text-anchor="middle" fill="#b9cfd5" font-family="Public Sans, sans-serif" font-size="11">Position in the context (tokens)</text>
    `;
    svg.setAttribute(
      "aria-label",
      "KL of 8-bit KV to native KV on a log axis, one point per 2,048-token chunk up to 65,536 tokens. The points stay between 0.0005 and 0.0012 with no drift, 0.00076 overall, 99.1% same top token. The weights of the 48 GB build cost 0.034 against BF16."
    );
    svg.innerHTML = out;
  }

  function renderGlimmerRowsSvg() {
    const svg = document.getElementById("glimmer-rows-svg");
    if (!svg) return;
    const x0 = 78;
    const wB = 440;
    const max = 360;
    let out = `
      <text x="12" y="20" fill="#9ce9cd" ${GMONO} font-size="10.2" font-weight="600">ONE DECODE FORWARD (ms)</text>
      <rect x="300" y="11" width="10" height="10" rx="2" fill="#ffba83"/>
      <text x="316" y="20" fill="#e6f2f0" ${GMONO} font-size="9.8">Before</text>
      <rect x="384" y="11" width="10" height="10" rx="2" fill="#7df1bf"/>
      <text x="400" y="20" fill="#e6f2f0" ${GMONO} font-size="9.8">With the rows kernel</text>
    `;
    let y = 42;
    GLIMMER_ROWS.forEach((d) => {
      out += `<text x="12" y="${y + 10}" fill="#9ce9cd" ${GMONO} font-size="9.8" font-weight="600">${d.depth} TOKENS IN THE CACHE</text>`;
      y += 18;
      d.rows.forEach(([name, before, after]) => {
        out += `<text x="12" y="${y + 18}" fill="#e6f2f0" ${GMONO} font-size="10">${name}</text>`;
        [[before, "#ffba83"], [after, "#7df1bf"]].forEach(([ms, color], i) => {
          const w = (ms / max) * wB;
          out += `
            <rect x="${x0}" y="${y + i * 15}" width="${wB}" height="13" rx="2" fill="#153540"/>
            <rect x="${x0}" y="${y + i * 15}" width="${w.toFixed(1)}" height="13" rx="2" fill="${color}"/>
            <text x="${(x0 + w + 6).toFixed(1)}" y="${y + i * 15 + 10.5}" fill="#e6f2f0" ${GMONO} font-size="9.8">${Math.round(ms)} ms</text>
          `;
        });
        y += 37;
      });
      y += 6;
    });
    svg.setAttribute(
      "aria-label",
      "One decode forward in milliseconds before and with the rows kernel. " +
        GLIMMER_ROWS.map((d) => `${d.depth} tokens: ` + d.rows.map(([n, b, f]) => `${n} ${Math.round(b)} to ${Math.round(f)}`).join(", ")).join(". ") +
        "."
    );
    svg.innerHTML = out;
  }

  function renderGlimmerHeadSvg() {
    const svg = document.getElementById("glimmer-head-svg");
    if (!svg) return;
    const cols = 39;
    const pitch = 584 / cols;
    const strip = (y, gone) => {
      let s = "";
      for (let i = 0; i < GLIMMER_HEAD.blocks; i++) {
        const x = 18 + (i % cols) * pitch;
        const yy = y + Math.floor(i / cols) * 14;
        s += i < gone
          ? `<rect x="${(x + 0.5).toFixed(1)}" y="${yy + 0.5}" width="${(pitch - 4).toFixed(1)}" height="10" rx="1.5" fill="none" stroke="#ffba83" stroke-width="1"/>`
          : `<rect x="${x.toFixed(1)}" y="${yy}" width="${(pitch - 3).toFixed(1)}" height="11" rx="1.5" fill="#7df1bf"/>`;
      }
      return s;
    };
    const part = (y, title, gone, l1, l2, color) => `
      <text x="18" y="${y}" fill="#9ce9cd" ${GMONO} font-size="10.2" font-weight="600">${title}</text>
      ${strip(y + 12, gone)}
      <text x="18" y="${y + 99}" fill="${color}" ${GMONO} font-size="10" font-weight="600">${l1}</text>
      <text x="18" y="${y + 115}" fill="#b9cfd5" ${GMONO} font-size="9.8">${l2}</text>
    `;
    svg.setAttribute(
      "aria-label",
      "The 195 cache blocks of one 398K-token session. Before the fix the first 46 are evicted while the session is stored and the next turn reuses 0 of 398,159 tokens. After the fix all 195 stay and the next turn reuses 398,133 tokens and starts after 11 seconds."
    );
    svg.innerHTML =
      part(22, "BEFORE THE FIX", GLIMMER_HEAD.evicted, "46 blocks evicted from the head, 149 left", "Next turn: 0 of 398,159 tokens reused. Everything is read again.", "#ffba83") +
      part(178, "AFTER THE FIX", 0, "195 of 195 blocks kept", "Next turn: 398,133 of 398,159 tokens reused. First token after 11 s.", "#7df1bf");
  }

  function renderGlimmerQualitySvg() {
    const svg = document.getElementById("glimmer-quality-svg");
    if (!svg) return;

    const xL = 56;
    const xR = 596;
    const yT = 34;
    const yB = 338;
    const lo = Math.log10(0.0002);
    const hi = Math.log10(0.1);
    const xOf = (kl) => xL + ((Math.log10(kl) - lo) / (hi - lo)) * (xR - xL);
    const yOf = (pct) => yB - ((pct - 90) / 10) * (yB - yT);

    let out = "";
    [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1].forEach((kx) => {
      const px = xOf(kx);
      out += `
        <line x1="${px.toFixed(1)}" y1="${yT}" x2="${px.toFixed(1)}" y2="${yB}" stroke="#24434c" stroke-width="1" shape-rendering="crispEdges"/>
        <text x="${px.toFixed(1)}" y="${yB + 16}" text-anchor="middle" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.8">${kx}</text>
      `;
    });
    [90, 92, 94, 96, 98, 100].forEach((py) => {
      const yy = yOf(py);
      out += `
        <line x1="${xL}" y1="${yy.toFixed(1)}" x2="${xR}" y2="${yy.toFixed(1)}" stroke="#24434c" stroke-width="1" shape-rendering="crispEdges"/>
        <text x="${xL - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.8">${py}%</text>
      `;
    });

    GLIMMER_BUILDS.forEach((b) => {
      const cx = xOf(b.kl);
      const cy = yOf(b.top1);
      out += `
        <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${b.strong ? "6.5" : "5"}" fill="${b.color}" stroke="#0c232b" stroke-width="1.5"/>
        <text x="${(cx + b.label[0]).toFixed(1)}" y="${(cy + b.label[1]).toFixed(1)}" text-anchor="${b.label[2]}" fill="${b.strong ? "#ffffff" : b.color}" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="${b.strong ? "700" : "500"}">${esc(b.name)} · ${b.klText} · ${b.top1Text}</text>
      `;
    });

    out += `
      <text x="${(xL + xR) / 2}" y="${yB + 44}" text-anchor="middle" fill="#b9cfd5" font-family="Public Sans, sans-serif" font-size="11">KL to BF16 (log scale)</text>
      <text x="15" y="${(yT + yB) / 2}" text-anchor="middle" fill="#b9cfd5" font-family="Public Sans, sans-serif" font-size="11" transform="rotate(-90 15 ${(yT + yB) / 2})">Top-1 agreement with BF16 (%)</text>
    `;

    svg.innerHTML = out;
  }

  function renderGlimmerSpeedSvg() {
    const svg = document.getElementById("glimmer-speed-svg");
    if (!svg) return;

    const isCycle = state.gview === "cycle";
    let out = "";

    if (!isCycle) {
      const x0 = 232;
      const wB = 296;
      const maxTokS = 50;
      let y = 12;
      GLIMMER_DECODE.forEach((g) => {
        out += `<text x="12" y="${y + 11}" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600">${esc(g.group.toUpperCase())}</text>`;
        y += 20;
        g.rows.forEach((r) => {
          const w = (r.tokS / maxTokS) * wB;
          out += `
            <text x="12" y="${y + 14}" fill="${r.drafter ? "#e6f2f0" : "#b9cfd5"}" font-family="JetBrains Mono, monospace" font-size="10">${esc(r.name)}</text>
            <rect x="${x0}" y="${y + 3}" width="${wB}" height="14" rx="2" fill="#153540"/>
            <rect x="${x0}" y="${y + 3}" width="${w.toFixed(1)}" height="14" rx="2" fill="${r.drafter ? "#7df1bf" : "#a2cfff"}"/>
            <text x="${(x0 + w + 6).toFixed(1)}" y="${y + 14}" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="9.8">${r.text} tok/s</text>
          `;
          y += 22;
        });
        y += 6;
      });
      svg.setAttribute(
        "aria-label",
        "Sampled decode speed in tokens per second over eight mixed tasks. " +
          GLIMMER_DECODE.map((g) => g.group + ": " + g.rows.map((r) => r.name + " " + r.text).join(", ")).join(". ") +
          "."
      );
    } else {
      // Left: one quantized matmul against the number of query rows.
      const xL = 44;
      const xR = 286;
      const yT = 52;
      const yB = 330;
      const xOf = (rows) => xL + ((rows - 1) / 15) * (xR - xL);
      const yOf = (ms) => yB - (ms / 0.6) * (yB - yT);
      out += `
        <text x="${xL}" y="20" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600">ONE QUANTIZED MATMUL (ms)</text>
        <text x="${xL}" y="35" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.6">6656 → 19968 projection, 4 bits</text>
      `;
      [1, 4, 8, 12, 16].forEach((rx) => {
        const px = xOf(rx);
        out += `
          <line x1="${px.toFixed(1)}" y1="${yT}" x2="${px.toFixed(1)}" y2="${yB}" stroke="#24434c" stroke-width="1" shape-rendering="crispEdges"/>
          <text x="${px.toFixed(1)}" y="${yB + 16}" text-anchor="middle" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.8">${rx}</text>
        `;
      });
      [0, 0.2, 0.4, 0.6].forEach((my) => {
        const yy = yOf(my);
        out += `
          <line x1="${xL}" y1="${yy.toFixed(1)}" x2="${xR}" y2="${yy.toFixed(1)}" stroke="#24434c" stroke-width="1" shape-rendering="crispEdges"/>
          <text x="${xL - 8}" y="${(yy + 4).toFixed(1)}" text-anchor="end" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.8">${my.toFixed(1)}</text>
        `;
      });
      GLIMMER_QMM.forEach((s) => {
        const pts = s.ms.map((v, i) => `${xOf(GLIMMER_QMM_ROWS[i]).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
        out += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="2"/>`;
        s.ms.forEach((v, i) => {
          out += `<circle cx="${xOf(GLIMMER_QMM_ROWS[i]).toFixed(1)}" cy="${yOf(v).toFixed(1)}" r="2.6" fill="${s.color}" stroke="#0c232b" stroke-width="1"/>`;
        });
        const last = s.ms[s.ms.length - 1];
        out += `<text x="${xR}" y="${(yOf(last) + s.labelDy).toFixed(1)}" text-anchor="end" fill="${s.color}" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="600">${esc(s.name)} · ${s.ms[0].toFixed(3)} → ${last.toFixed(3)} ms</text>`;
      });
      out += `<text x="${(xL + xR) / 2}" y="${yB + 44}" text-anchor="middle" fill="#b9cfd5" font-family="Public Sans, sans-serif" font-size="11">Query rows in one call</text>`;

      // Right: one verify forward, MLX's stock kernel against the kernels oMLX routed to.
      const xC = 334;
      const x0 = 440;
      const wB = 112;
      const maxMs = 170;
      out += `
        <text x="${xC}" y="20" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600">ONE VERIFY FORWARD (ms)</text>
        <text x="${xC}" y="35" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.6">Warm cache, stock MLX against oMLX routing</text>
      `;
      let y = 60;
      GLIMMER_CYCLE.forEach((g) => {
        out += `<text x="${xC}" y="${y + 11}" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="600">${esc(g.group.toUpperCase())}</text>`;
        y += 22;
        [
          ["1 row", g.forward1, "#a2cfff"],
          ["9 rows, stock", g.stock9, "#7df1bf"],
          ["9 rows, routed", g.routed9, "#ffba83"],
        ].forEach(([name, ms, color]) => {
          const w = (ms / maxMs) * wB;
          out += `
            <text x="${xC}" y="${y + 14}" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="10">${name}</text>
            <rect x="${x0}" y="${y + 3}" width="${wB}" height="14" rx="2" fill="#153540"/>
            <rect x="${x0}" y="${y + 3}" width="${w.toFixed(1)}" height="14" rx="2" fill="${color}"/>
            <text x="${(x0 + w + 6).toFixed(1)}" y="${y + 14}" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="9.8">${Math.round(ms)} ms</text>
          `;
          y += 24;
        });
        out += `
          <text x="${xC}" y="${y + 14}" fill="#ffba83" font-family="JetBrains Mono, monospace" font-size="9.8">Routing cost ${Math.round(g.routed9 - g.stock9)} ms per cycle</text>
          <text x="${xC}" y="${y + 30}" fill="#7df1bf" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="600">With the fix: ${g.before} → ${g.after} tok/s</text>
        `;
        y += 84;
      });
      svg.setAttribute(
        "aria-label",
        "Left: one MLX quantized matmul in milliseconds against 1 to 16 query rows, flat for group 64 (0.440 to 0.436) and group 128 (0.426 to 0.421). " +
          "Right: one verify forward in milliseconds. " +
          GLIMMER_CYCLE.map(
            (g) =>
              `${g.group}: 1 row ${g.forward1}, 9 rows on MLX's stock kernel ${g.stock9}, 9 rows on the kernels oMLX routed to ${g.routed9}; server decode ${g.before} tok/s before the routing fix and ${g.after} after`
          ).join(". ") +
          "."
      );
    }

    svg.innerHTML = out;
    document.querySelectorAll("[data-gview-btn]").forEach((b) => {
      b.setAttribute("aria-pressed", b.getAttribute("data-gview-btn") === state.gview ? "true" : "false");
    });
    const cap = document.getElementById("glimmer-speed-caption");
    if (cap) {
      cap.textContent = isCycle
        ? "The verify overhead was kernel routing. MLX 0.32.5 quantized matmul takes the same time for 1 row and for 16, at group 64 and 128 and at 4 to 8 bits. While a verify was armed, oMLX sent multi-row projections to its own kernels. For Glimmer's wide projections MLX's stock kernel is faster: 69 ms against 160 ms for 9 rows at group 128, 71 against 94 at group 64. With each routed shape timed once against stock, the server decodes at up to 45.1 tok/s on group 128 and 41.2 on group 64."
        : "Sampled decode on the 64 GB M5 Pro over eight mixed tasks, 9,216 tokens each. With the DFlash-2 assistant and the routing fix the group-128 import decodes at up to 45.1 tok/s, against 17.6 without a drafter. The 48 GB build decodes at up to 40.5 tok/s. Before the fix group 128 ran at 22.6 with a drafter and group 64 at 34.5.";
    }
  }

  function setupGlimmerServing() {
    const table = document.getElementById("glimmer-m6-live");
    if (!table) return;
    const controls = table.parentNode.querySelector(".seg-group");
    const buttons = controls.querySelectorAll("[data-gpilot-btn]");
    const labels = {
      decode: table.caption.textContent,
      follow: "Decode tokens per second on the two follow-ups",
      wall: "Total seconds including the wait for each reply",
      survival: "Mean survival through positions 2 to 5 on follow-ups",
    };
    const cells = table.querySelectorAll("td");
    cells.forEach((cell) => { cell.dataset.decode = cell.textContent; });
    function update() {
      buttons.forEach((button) => {
        button.setAttribute("aria-pressed", String(button.dataset.gpilotBtn === state.gpilot));
      });
      cells.forEach((cell) => { cell.textContent = cell.dataset[state.gpilot]; });
      table.caption.textContent = labels[state.gpilot];
    }
    buttons.forEach((button) => {
      button.addEventListener("click", () => {
        state.gpilot = button.dataset.gpilotBtn;
        syncUrl();
        update();
      });
    });
    controls.hidden = false;
    update();
  }

  function renderGlimmerDepthSvg() {
    const svg = document.getElementById("glimmer-depth-svg");
    if (!svg) return;

    const isDecode = state.gdepth === "decode";
    const restCol = "#a2cfff";
    const globalCol = "#ffba83";
    let out = `
      <text x="12" y="20" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600">${isDecode ? "ONE DECODE FORWARD (ms)" : "ONE 2,048-TOKEN PREFILL CHUNK (s)"}</text>
      <text x="12" y="35" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.6">By tokens already in the cache</text>
      <rect x="330" y="11" width="10" height="10" rx="2" fill="${restCol}"/>
      <text x="346" y="20" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="9.8">Everything else</text>
      <rect x="330" y="26" width="10" height="10" rx="2" fill="${globalCol}"/>
      <text x="346" y="35" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="9.8">Global attention, 13 layers</text>
    `;

    // One stacked bar: the constant part first, global attention at the growing end.
    const bar = (x0, y, h, wB, max, total, global, text) => {
      const wRest = ((total - global) / max) * wB;
      const wGlobal = (global / max) * wB;
      return `
        <rect x="${x0}" y="${y}" width="${wB}" height="${h}" rx="2" fill="#153540"/>
        <rect x="${x0}" y="${y}" width="${wRest.toFixed(1)}" height="${h}" rx="2" fill="${restCol}"/>
        <rect x="${(x0 + wRest).toFixed(1)}" y="${y}" width="${wGlobal.toFixed(1)}" height="${h}" rx="2" fill="${globalCol}"/>
        <text x="${(x0 + wRest + wGlobal + 6).toFixed(1)}" y="${y + h - 3}" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="9.8">${text}</text>
      `;
    };

    if (!isDecode) {
      const x0 = 64;
      const wB = 410;
      let y = 58;
      GLIMMER_DEPTH.forEach((d) => {
        out += `<text x="${x0 - 10}" y="${y + 13}" text-anchor="end" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="10.4" font-weight="600">${d.depth}</text>`;
        out += bar(x0, y, 18, wB, 28, d.prefill, d.prefillGlobal, `${d.prefill.toFixed(1)} s · ${d.tokS} tok/s`);
        y += 40;
      });
      svg.setAttribute(
        "aria-label",
        "Time for one 2,048-token prefill chunk in seconds on the 48 GB build with 8-bit KV, by tokens already in the cache, split into global attention and everything else. " +
          GLIMMER_DEPTH.map((d) => `${d.depth} tokens: ${d.prefill.toFixed(1)} s, ${d.prefillGlobal.toFixed(1)} s of it global attention, ${d.tokS} tokens per second`).join(". ") +
          "."
      );
    } else {
      const x0 = 112;
      const wB = 384;
      let y = 54;
      GLIMMER_DEPTH.forEach((d) => {
        out += `
          <text x="12" y="${y + 19}" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="10.4" font-weight="600">${d.depth}</text>
          <text x="${x0 - 8}" y="${y + 10}" text-anchor="end" fill="#b9cfd5" font-family="JetBrains Mono, monospace" font-size="9.4">1 row</text>
          <text x="${x0 - 8}" y="${y + 26}" text-anchor="end" fill="#b9cfd5" font-family="JetBrains Mono, monospace" font-size="9.4">9 rows</text>
        `;
        out += bar(x0, y, 13, wB, 340, d.step, d.stepGlobal, `${Math.round(d.step)} ms`);
        out += bar(x0, y + 16, 13, wB, 340, d.verify, d.verifyGlobal, `${Math.round(d.verify)} ms`);
        y += 42;
      });
      svg.setAttribute(
        "aria-label",
        "Time for one decode forward in milliseconds on the 48 GB build with 8-bit KV, by tokens already in the cache, split into global attention and everything else. " +
          GLIMMER_DEPTH.map(
            (d) => `${d.depth} tokens: a one-row step ${Math.round(d.step)} ms with ${Math.round(d.stepGlobal)} in global attention, a 9-row verify ${Math.round(d.verify)} ms with ${Math.round(d.verifyGlobal)} in global attention`
          ).join(". ") +
          "."
      );
    }

    svg.innerHTML = out;
    document.querySelectorAll("[data-gdepth-btn]").forEach((b) => {
      b.setAttribute("aria-pressed", b.getAttribute("data-gdepth-btn") === state.gdepth ? "true" : "false");
    });
    const cap = document.getElementById("glimmer-depth-caption");
    if (cap) {
      cap.textContent = isDecode
        ? "At 1M tokens a one-row step takes 96 ms, 37 of them global attention. A 9-row verify takes 319 ms, 239 of them oMLX's int8 attention on the 13 global layers: 18.3 ms per layer for 9 rows, where MLX's fused attention on BF16 takes 6.1 ms for 6 rows. This is the old kernel. The rows kernel brings a 9-row verify at this depth to 196 ms."
        : "At 1M tokens a 2,048-token chunk takes 25.8 s, 21.9 s of it global attention: the 13 global layers attend over everything read so far. The rest stays near 4 to 5 s at any depth. MLX's fused attention runs at 10.2 to 10.7e12 multiply-accumulates per second on this GPU, so a cold read at full context is close to what the GPU does with exact attention. Caches are fabricated at depth and land within 3.5% of the real run.";
    }
  }

  function renderGlimmerCacheSvg() {
    const svg = document.getElementById("glimmer-cache-svg");
    if (!svg) return;

    const xL = 206;
    const xR = 556;
    const lo = Math.log10(0.3);
    const hi = Math.log10(20000);
    const xOf = (s) => xL + ((Math.log10(s) - lo) / (hi - lo)) * (xR - xL);

    let out = `
      <text x="12" y="20" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600">TIME TO FIRST TOKEN (s, log scale)</text>
      <text x="12" y="35" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.6">988,214-token prompt, 8-bit KV, SSD cache on</text>
    `;
    [1, 10, 100, 1000].forEach((t) => {
      const px = xOf(t);
      out += `
        <line x1="${px.toFixed(1)}" y1="50" x2="${px.toFixed(1)}" y2="186" stroke="#24434c" stroke-width="1" shape-rendering="crispEdges"/>
        <text x="${px.toFixed(1)}" y="200" text-anchor="middle" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.8">${t} s</text>
      `;
    });
    let y = 64;
    GLIMMER_CACHE.forEach((r) => {
      const px = xOf(r.ttft);
      const color = r.cold ? "#ffba83" : "#7df1bf";
      out += `
        <text x="12" y="${y + 4}" fill="${r.cold ? "#ffffff" : "#e6f2f0"}" font-family="JetBrains Mono, monospace" font-size="10" font-weight="${r.cold ? "700" : "500"}">${esc(r.name)}</text>
        <line x1="${xL}" y1="${y}" x2="${xR}" y2="${y}" stroke="#1d3d47" stroke-width="1" shape-rendering="crispEdges"/>
        <circle cx="${px.toFixed(1)}" cy="${y}" r="${r.cold ? "6.5" : "5"}" fill="${color}" stroke="#0c232b" stroke-width="1.5"/>
        <text x="${(px + 11).toFixed(1)}" y="${y + 4}" fill="${color}" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="600">${r.text}</text>
      `;
      y += 27;
    });

    // Disk cost per token: the sliding layers' saved state against everything else.
    const disk = GLIMMER_CACHE_DISK;
    const wB = xR - xL;
    const wSliding = (disk.slidingKb / disk.perTokenKb) * wB;
    out += `
      <text x="12" y="232" fill="#9ce9cd" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="600">ON DISK PER TOKEN (KB)</text>
      <text x="12" y="257" fill="#e6f2f0" font-family="JetBrains Mono, monospace" font-size="10">${disk.perTokenKb} KB per token</text>
      <rect x="${xL}" y="245" width="${wSliding.toFixed(1)}" height="16" rx="2" fill="#ffba83"/>
      <rect x="${(xL + wSliding).toFixed(1)}" y="245" width="${(wB - wSliding).toFixed(1)}" height="16" rx="2" fill="#a2cfff"/>
      <text x="${xL}" y="277" fill="#ffba83" font-family="JetBrains Mono, monospace" font-size="9.8">Sliding layers, BF16 · ${disk.slidingKb} KB</text>
      <text x="${xR}" y="277" text-anchor="end" fill="#a2cfff" font-family="JetBrains Mono, monospace" font-size="9.8">The rest · ${disk.perTokenKb - disk.slidingKb} KB</text>
      <text x="12" y="300" fill="#9bb7bf" font-family="JetBrains Mono, monospace" font-size="9.6">Per-token split measured at 91K tokens. The stored 988K session takes 46 GB.</text>
    `;

    svg.setAttribute(
      "aria-label",
      "Time to the first token by the client's clock on a 988,214-token prompt with the prefix cache on, in seconds on a log axis. " +
        GLIMMER_CACHE.map((r) => `${r.name}: ${r.text}`).join(". ") +
        `. On disk the cache takes ${disk.perTokenKb} KB per token, ${disk.slidingKb} KB of it the BF16 state of the sliding layers.`
    );
    svg.innerHTML = out;
  }

  // ---------------------------------------------------------------------------
  // 5A. Clean-Sheet Repository File-Tree & Protocol Inspector
  // ---------------------------------------------------------------------------
  const REPO_MODULES = [
    {
      group: "Core Protocol & Contracts",
      path: "protocol.py",
      tag: "5-Hook Seam",
      summary: "Minimal typed protocol decoupling the outer distributed loop from CausalLM input assumptions.",
      code: `class TaskRecipe(Protocol[StateT, BatchT]):
    def build_state(self, cfg: RunConfig) -> StateT: ...
    def build_data(self, cfg: RunConfig) -> tuple[Iterable[BatchT], Mapping[str, Iterable[BatchT]]]: ...
    def parity_gate(self, state: StateT) -> ParityReport: ...
    def forward_and_loss(self, state: StateT, batch: BatchT) -> tuple[Any, Mapping[str, float]]: ...
    def evaluate_slice(self, state: StateT, slice_name: str, batches: Iterable[BatchT]) -> SliceMetric: ...`,
      invariants: "Zero AutoModelForCausalLM inheritance; identical lifecycle for tokens, cached hidden shards, or streaming audio.",
      provenance: "Distilled from mini-train/train/run.py + train_qwen4_tether_vllm.py.",
    },
    {
      group: "Core Protocol & Contracts",
      path: "contracts/leak_guard.py",
      tag: "Pre-Flight Audit",
      summary: "Checks turns, shared text and group identifiers. The Python guard also supports PCM hashes and license allowlists.",
      code: `@dataclass(frozen=True)
class AuditReceipt:
    passed: bool
    train_val_group_overlap: int      # Must equal 0
    shingle_hits: int                 # Rows with a matching shingle
    exact_text_hits: int              # Includes short questions
    pcm_md5_hits: int                 # 0 audio overlap against eval splits
    disallowed_licenses: dict[str, int]`,
      invariants: "Rejects empty input and checks for a NEVER-TRAIN marker above each training shard.",
      provenance: "The Layby audit found text matches in 13 of 78 serving sessions with no matching user, session or turn ID.",
    },
    {
      group: "Core Protocol & Contracts",
      path: "contracts/data_governance.py",
      tag: "Drive & Lineage",
      summary: "Thinking-format & EPHEMERAL-DISTILL marking, NEVER-TRAIN inheritance, explicit-file row guards, bidirectional rclone Drive sealing, sibling-staged restore, and disk-ceiling cleanup.",
      code: `# CLI: myron data inspect | mark | verify | seal --remote drive:ml-library --purge-local | restore | clean
assert_trainable_input(path)        # Scans explicit regular files (.jsonl/.rows/.json/.txt/no-ext) & ancestor markers
seal_asset(version_dir, remote_root="drive:ml-library", purge_local_payload=True)  # 1-way + 2-way check -> METADATA.tar.zst`,
      invariants: "84/84 export/rclone/collision checks + 12/12 + 63/63 filename-form checks; failed restore preserves intact stub.",
      provenance: "Hardened across Layby & speech dogfood audits on real training-library nested MANIFEST exports.",
    },
    {
      group: "Core Protocol & Contracts",
      path: "contracts/shard_format.py",
      tag: "Unified I/O",
      summary: "Safetensors shard contract for packed tokens, bit-packed Top-K teacher logprobs, and multi-layer/GDN states.",
      code: `# Offline Top-K Teacher Logit Shard (~0.50 KB/token vs 496.6 KB/token dense fp16):
#   tokens:           int32[T]
#   asst_mask:        uint8[T]         # 1 where the next token is supervised
#   topk_ids_u24:     uint8[T, K, 3]   # uint24 vocab index (supports V up to 16.7M)
#   topk_qdelta:      uint8[T, K]      # 0 to 255 is 0 to 18 nats below the top-1 logprob
#   anchor_and_tail:  float16[T, 2]    # (top1_logprob, residual_tail_prob)`,
      invariants: "Zero-copy mmap / OS page-cache readable in both PyTorch and MLX.",
      provenance: "Unifies mini-train safetensors capture + train_dual_state_cached_ddp.py + DistillKit bit-packing.",
    },
    {
      group: "Core Protocol & Contracts",
      path: "contracts/val_delta.py",
      tag: "Pareto Gate",
      summary: "Sample-size-aware multi-slice non-regression gate separating pareto best/ from unconstrained best_raw/.",
      code: `gate = ValDeltaGate(large_slice_tol=-0.012, small_slice_tol=-0.020, small_slice_cutoff=75)  # the defaults
gate.evaluate(step0)        # SliceScores of step 0, which every later score is compared with
decision = gate.evaluate(current)
decision.promote_best       # a primary score at least as good as that of best/, and no slice below its tolerance
decision.save_best_raw      # a primary score at least as good as any before, whatever the slices say
decision.breaches           # ((slice, delta, tolerance), ...)`,
      invariants: "Rank-0 decision broadcast via NCCL all_reduce so all ranks agree on early-stop / best state.",
      provenance: "Extracted directly from train_qwen4_tether_vllm.py [VAL-DELTA] gate.",
    },
    {
      group: "Core Protocol & Contracts",
      path: "contracts/parity.py",
      tag: "Serve Gate",
      summary: "Verifies training forward numerically matches the target serving engine (vLLM, SGLang, oMLX) before step 1.",
      code: `def verify_serving_parity(train_probe: ParityProbe, serve_probe: ParityProbe) -> ParityReport:
    # Checks hidden/recurrent GDN state L_inf <= 1e-3, top-5 logprob error <= 0.05 nats,
    # and greedy token agreement >= 98% (divergences permitted only on near-ties of <= 0.08 nats).`,
      invariants: "Catches chat-template drift, uint32 packed weight cast bugs, and RoPE/KV cache mismatches pre-training.",
      provenance: "Consolidates mini-train/eval/parity.py + test_mlx_tether_parity.py + parity_probe.py.",
    },
    {
      group: "Native Execution Backends",
      path: "backends/torch_cuda/runner.py",
      tag: "CUDA Loop",
      summary: "Time-boxed DDP outer loop with atomic fsync+replace checkpoints, resume_identity(), opt-in Fp32Master, strict optimizer/partial-base/mode/finite/per-rank-RNG/stream-exhaustion guards, and probe_backward.",
      code: `receipt = CudaEngineRunner(cfg).run(recipe)   # RunConfig, TaskRecipe -> StageReceipt
# 1. Atomic per-file fsync + os.replace checkpoints + optional recipe.resume_identity() cursor hash
# 2. Opt-in torch_strict_optimizer_resume, torch_strict_partial_resume, preserve_modes, finite & rank RNG
# 3. 1-indexed cosine + 0.356 ms device FP32 lerp_ EMA (ema_start_step) + 4-rank stream exhaustion guard`,
      invariants: "Preserves prior checkpoint bytes on ENOSPC/fault; rejects shuffled streams, rank drift & nonfinite norms before step.",
      provenance: "Combines train_qwen4_tether_vllm.py + GB10/Gloo multi-worker fault-injection dogfooding.",
    },
    {
      group: "Native Execution Backends",
      path: "backends/torch_cuda/dist.py",
      tag: "torchrun DDP",
      summary: "Zero-wrapper NCCL/Gloo data-parallel coordinator synchronizing trainable LoRA/DoRA/Sidecar gradients via one coalesced fp32 all_reduce.",
      code: `class DistContext:
    # Auto-detects torchrun (WORLD_SIZE, RANK, LOCAL_RANK), broadcasts Rank-0 weights at step 0,
    # coalesces trainable grads into 1 contiguous fp32 buffer for dist.all_reduce(SUM)/world_size,
    # and syncs Rank-0 ValDeltaGate promotions — avoiding DDP .module. drift & multi-forward crashes.`,
      invariants: "Measured 0.0 NCCL Rank-0 vs Rank-1 weight diff & 1.94× 2-GPU scaling (96.8% eff) on 2× A100-SXM4.",
      provenance: "Built in Slice 9 to support multi-GPU SFT, Top-K KD, SMPO/DPO, and GSPO without DDP wrapper lock-in.",
    },
    {
      group: "Native Execution Backends",
      path: "backends/torch_cuda/kernels/shortlist_kl.py",
      tag: "1-GEMM Vocab",
      summary: "Single-pass preallocated-tile 248K-vocab projection computing shortlist, D-PACE, selective per-token token_alpha_kl Soft-KL, payload token_weights, and analytical grad_h.",
      code: `class _FusedShortlistTopKKL(torch.autograd.Function):
    # Preallocates reusable [C, V] scratch tile -> 1 GEMM against frozen lm_head.weight
    # Supports per-token token_weights & selective token_alpha_kl (e.g. 0.45 replay, 0.04 <think>,
    # 0.22 post-</think> opcodes) + analytical in-place grad_logits -> 0 [N, V] autograd tape.`,
      invariants: "3.4e-10 gradient parity against dense autograd; dropped Qwen3-1.7B hybrid-KD truncation 100% -> 14.58% in 4.745 GiB.",
      provenance: "Lifted from tether-qwen4/src/qwen4_tether.py + Slice 8 hybrid frontier/proxy KD dogfooding.",
    },
    {
      group: "Native Execution Backends",
      path: "backends/torch_cuda/kernels/uld_loss.py",
      tag: "Hybrid ULD",
      summary: "Complement-mass-conserving cross-tokenizer Universal Logit Distillation with O(T_t + T_s) UTF-8 byte-span alignment.",
      code: `def hybrid_cross_tokenizer_uld_loss(student_hidden, student_lm_head, aligned_spans, ...):
    # 1. Exact vocabulary overlap KL + unmatched complement (1 - m_T) log((1 - m_T)/(1 - m_S))
    # 2. Optimal-Transport sorted-probability L1 Wasserstein loss over mismatched byte spans`,
      invariants: "Prevents subset mass collapse (m_S -> 1 > m_T); measured 3.47 GiB @ 35,858 tok/s (152K -> 128K vocab).",
      provenance: "Synthesizes ULD (Boizard et al.) + Multi-Level OT KD with myron tiled head kernels.",
    },
    {
      group: "Native Execution Backends",
      path: "backends/torch_cuda/kernels/rnnt_loss.py",
      tag: "INT32 RNN-T",
      summary: "INT32-safe CUDA torchaudio rnnt_loss + vectorized O(T+U) anti-diagonal DP + 58.6× faster closed-form silence blank loss.",
      code: `def int32_safe_rnnt_loss(logits: Tensor, targets: Tensor, logit_lengths: Tensor, target_lengths: Tensor):
    # Routes U == 0 clips to 3D closed_form_nonspeech_blank_loss (-sum_t log P(blank | t, u=0))
    # Splits U > 0 speech clips into < INT32_MAX/2 microbatches for CUDA rnnt_loss / anti-diag DP.`,
      invariants: "0.0 loss diff & 2.47e-6 grad err vs CUDA torchaudio; handles >2.21B-element joint tensors on 24 GB GPUs.",
      provenance: "Eliminates Warp-RNNT / cuDNN 32-bit index overflow & 4D silence lattice waste.",
    },
    {
      group: "Native Execution Backends",
      path: "backends/torch_cuda/rollout_sync.py",
      tag: "19.7 ms Sync",
      summary: "Versioned LoRA + DeltaSidecar delta extractor and hot-reload broadcaster for vLLM, SGLang, and colocated replicas.",
      code: `class AdapterDeltaSyncManager:
    # Extracts requires_grad adapter deltas (MiBs vs 60-240 GiB base weights) with SHA-256 digest,
    # stages atomic PEFT safetensors, and pushes via InProcess, vLLM load_inplace, or SGLang refit.`,
      invariants: "Measured 19.67 ms in-memory GPU sync / 38.40 ms PEFT disk stage+sync with 0.0 nat post-sync drift.",
      provenance: "Unifies vLLM runtime LoRA hot-reload + SGLang /update_weights_from_disk.",
    },
    {
      group: "Native Execution Backends",
      path: "backends/mlx_metal/runner.py",
      tag: "Apple Silicon",
      summary: "Native MLX trainer for the same recipes, with an optional GPU lock file and a checkpoint that is one atomic file.",
      code: `receipt = MlxEngineRunner(cfg, lock_path=lock_path).run(recipe)   # RunConfig, TaskRecipe -> StageReceipt
# lock_path is optional: an flock on that file keeps a second run off the GPU
# ckpt/latest/trainer_state.safetensors holds the trainable weights, optimizer, gate, data cursor and
# random generators, so a run resumes where it stopped, or refuses when the model or optimizer differs`,
      invariants: "Shares identical RunConfig, ParityReport, and ValDeltaGate semantics with CudaEngineRunner.",
      provenance: "Generalizes mini-train/train/run.py + custom Metal kernels from tether.py.",
    },
    {
      group: "Native Execution Backends",
      path: "backends/mlx_metal/omlx_bridge.py",
      tag: "oMLX Export",
      summary: "Quantized uint32 activation cast guard, shared unassisted block-acceptance evaluator, and zero-KV bundle exporter.",
      code: `def export_omlx_drafter_bundle(export_dir: Path, numpy_weights: Mapping[str, np.ndarray], arch_config):
    # Calls guard_float_activation_dtype() on every tensor to reject uint32/int8 packed casts,
    # then writes model.safetensors + config.json (draft_kv_cache_bytes: 0).`,
      invariants: "0.000000 discrepancy between CUDA PyTorch and oMLX NumPy expected_tokens_per_cycle (tau).",
      provenance: "Prevents MLX quantized weight dtype poisoning & unifies speculative serving metrics.",
    },
    {
      group: "Weight Ops & Recipes",
      path: "weight_ops/wise_ft.py",
      tag: "Soup + WiSE-FT",
      summary: "Builds uniform SWA soup across top checkpoints, then sweeps decoupled trunk Layer-Wise WiSE-FT and exact linear lora_wise_ft.",
      code: `def lora_wise_ft(lora_sd: Mapping[str, Tensor], group_alphas: Mapping[str, float], group_classifier):
    # Scales ONLY lora_b by alpha_g (keeping lora_a intact) so W_0 + s*(alpha_g*B)@A
    # equals exact linear (1 - alpha_g)*W_0 + alpha_g*W_ft (avoiding quadratic alpha^2 damping).`,
      invariants: "Recovered over-stepped RL in Slice 8 (dev MC 0.0% -> 12.50%, unlocking 8.33% raw-hex synthesis pass@1).",
      provenance: "Generalizes stt_pipeline/merge_wise_ft.py + Slice 8 LoRA linear interpolation fix.",
    },
    {
      group: "Weight Ops & Recipes",
      path: "recipes/distill_nudge.py",
      tag: "Mid-CoT KD",
      summary: "Closed-loop deterministic verifier + surgical mid-reasoning nudge injector over raw /v1/completions.",
      code: `harvester = SurgicalNudgeHarvester(engine, verifier_fn, nudger_fn, max_repairs=2)
summary = harvester.harvest(items)   # list[NudgePromptItem] -> NudgeHarvestSummary
# Pass on try 1 -> summary.first_pass_correct
# Fail on try 1 -> nudger_fn keeps the good part of the CoT and adds a 1-3 sentence nudge inside the open
#   <think> prefix via raw /v1/completions -> student finishes ON-POLICY
# Re-verify -> summary.repaired_traces -> encode_repaired_traces_to_batches: SFT + (repaired, failed) SMPO`,
      invariants: "Preserves exact reasoning/tool special tokens; zero off-policy teacher prose contamination.",
      provenance: "Generalizes halo-hq/self_distill/run_eval_and_distill.py.",
    },
    {
      group: "Weight Ops & Recipes",
      path: "recipes/rl_grpo.py",
      tag: "GRPO / GSPO",
      summary: "Unified Online RLVR TaskRecipe supporting GRPO, DAPO Clip-Higher, Dr.GRPO, and Qwen3 GSPO sequence ratios.",
      code: `def compute_rl_policy_loss(new_token_logprobs, old_token_logprobs, ref_token_logprobs, valid_mask, advantages, mode, ...):
    # Supports grpo, dapo (eps_low=0.20, eps_high=0.28 + active-token norm + zero-std filter),
    # dr_grpo (constant max-len norm), and gspo (length-normalized geometric sequence ratio).`,
      invariants: "0 GiB extra reference model VRAM via disable_adapters(); 2.37 GiB @ 40k tok/s on 248K vocab.",
      provenance: "Synthesizes DeepSeek GRPO, ByteDance DAPO, Oat-Zero Dr.GRPO, and Qwen3 GSPO.",
    },
    {
      group: "Weight Ops & Recipes",
      path: "recipes/drafter_tether.py",
      tag: "Zero-KV Spec",
      summary: "Trains Zero-KV Tether / DFlash2 block-parallel drafters with 1-GEMM shortlist KL, D-PACE survival, and Rank-128 selector.",
      code: `# Single forward_blocks([token[a], MASK x (B-1)]) -> 0.00 B external draft KV cache
# 1-GEMM 248,320-vocab shortlist + Soft-KL + D-PACE survival + TrilinearCandidateSelector
# Evaluates exact unassisted expected_tokens_per_cycle (inject_missing_gt_in_selector=False).`,
      invariants: "Measured 2.98 GiB @ 5,873 anchors/s (29,367 slot tok/s) on 24 GB RTX 4090 where EAGLE/MTP OOMs.",
      provenance: "Unifies tether-qwen4 + train_dual_state_cached_ddp.py + mini-train/train/dflash2.py.",
    },
    {
      group: "Weight Ops & Recipes",
      path: "recipes/audio_mm.py",
      tag: "RNNT + ASR RL",
      summary: "Pure-PyTorch multi-chunk streaming FastConformer-RNNT and dual-script verifiable ASR reward.",
      code: `# Multi-lookahead {0, 3, 6, 13} streaming mask + INT32-safe CUDA rnnt_loss
# Closed-form empty-target <blank> loss driving non-speech hallucination 100% -> 0.0%
# compute_verifiable_asr_reward: 1 - WER + Hebrish dual-script bonus - bleed/loop penalty.`,
      invariants: "648.8k mel frames/s in 0.68 GiB VRAM on RTX 4090; zero NeMo container dependency.",
      provenance: "Generalizes train_nemotron35_asr.py + train_qwen3_asr.py + train_qwen3_asr_rl.py.",
    },
    {
      group: "Weight Ops & Recipes",
      path: "recipes/asr_transducer.py",
      tag: "Bounded RNN-T",
      summary: "Intra-utterance bounded RNN-T projection with fp32 feature grad accumulation, Triton edge/FP64 wavefront kernels, pooled microbatch scales, and torch-free NumPy beam search.",
      code: `loss = asr_transducer_loss(joiner, enc, pred, targets, enc_lens, tgt_lens, vocab_size=V,
    accumulate_feature_grads_fp32=True, edge_backend="triton", alignment_backend="triton")
joint_cb = TransducerJoint(scalar_joint, batch_joint=batch_joint)
scorer = TransducerStateScorer(initial, step, joint_cb, batch_step=batch_step, fingerprint=fp)
cands = asr_transducer_beam_search(frames, scorer, blank_id=0, beam_size=4, max_symbols_per_frame=10, early_stop=True)`,
      invariants: "770 → 52 MB synthetic GB10 joint VRAM; 200→36 beam calls, 1,419→169 pred rows & byte-exact joint check.",
      provenance: "Verified on synthetic tensors across NVIDIA GB10 CUDA 13.0 and native CPU/MLX.",
    },
    {
      group: "Weight Ops & Recipes",
      path: "adapters/moe_qlora.py",
      tag: "3D-MoE QLoRA",
      summary: "Streaming meta-skeleton 4-bit NF4 double-quantization for 2D projections and 3D sparse-MoE expert banks, paired with checkpointed packed_varlen and OrthogonalSignatureHead.",
      code: `clf = load_hf_signature_classifier("allenai/OLMoE-1B-7B-0125", n_target_classes=18, load_in_4bit=True, lora_r=16)
# Stream-quantizes v4/v5 3D experts (gate_up_proj, down_proj) in <1 GiB host RAM; coalesced argsort/bincount routing
# Checkpointed zero-pad packed_varlen_states + 6-depth selective_trunk_states + PartialResume quant_state digest.`,
      invariants: "L4 22.04 GiB: Qwen3-Embedding-4B 2.80–3.05× faster (15.03→6.78 GiB); OLMoE-1B-7B 8.01 GiB (HF PEFT OOMs at load); A100 Qwen3-30B-A3B 26.10 GiB; 0.0 CUDA restart diff.",
      provenance: "Verified on physical NVIDIA L4 (22.04 GiB) and A100-SXM4-40GB (torch 2.15.0+cu132, transformers 5.27.1, peft 0.22.0, bnb 0.51.0).",
    },
    {
      group: "Weight Ops & Recipes",
      path: "recipes/orthogonal_signature.py",
      tag: "Sig ⊥ Prompt",
      summary: "Disentangled authorship & multi-voice attribution recipes: MultiDepthSpanReadout + OrthogonalSignatureHead, K-voice RoutedAuthorCausalLM, and FP32-master sequential t+1..t+4 RoutedMTPRecipe.",
      code: `# 1. OrthogonalSignatureClassifier: u_sig ⊥ u_prompt + Sub-Center ArcFace + SupCon + damped Sinkhorn
# 2. RoutedAuthorCausalLM & RoutedMTPRecipe: K virtual prefixes + FP32 routed-B bmm LoRA + t+1..t+4 MTP verifier`,
      invariants: "Initial cross-Gram penalty < 1e-6; MTP chunked_token_logprobs cuts 16K-tok 152K-vocab VRAM 11.10 → 1.68 GiB (0.0 dh err).",
      provenance: "Dogfooded across encoder and embedding backbones over 4-GPU torchrun DDP.",
    },
    {
      group: "Autonomous Fleet & Sealing",
      path: "harvester.py",
      tag: "4.41× Control",
      summary: "Verifier-gated async teacher harvester with Qwen Pro OAuth auto-refresh, unified thinking+answer token budgets, CoT compaction, and live control.json hot-mutation.",
      code: `class VerifiedDistillHarvester:
    # 1. Couples http_max_tokens = max_tokens + thinking_budget_tokens for api.qwen.ai
    # 2. 3-constraint Roofline ceiling estimator (stream_concurrency vs sliding RPM vs TPM)
    # 3. Polls control.json every 0.45s for live concurrency/budget/model changes. A stop takes about a second.`,
      invariants: "24/24 Turn-1 qwen4-max silicon passes in 38.36s (62.4% ceiling, 4.41x faster, 3.53x less token waste); 249/252 full pool.",
      provenance: "Built and dogfooded in Slice 8 over Qwen Pro subscription (qwen4-max + qwen3.8-flash).",
    },
    {
      group: "Autonomous Fleet & Sealing",
      path: "fleet/chainer.py",
      tag: "3-Stage Seal",
      summary: "Unattended multi-stage chainer executing LeakageGuard -> SFT -> Top-K KD -> GSPO RL -> SWA/WiSE-FT -> ParityGate -> MANIFEST.json.",
      code: `class AutonomousStageChainer:
    def execute(self, stages: Sequence[PipelineStageSpec], ...) -> ChainedPipelineReceipt:
        # 1. Pre-flight LeakageGuard (aborts in 0.069 ms on shingle/audio/group leak)
        # 2. Warm-starts each stage strictly from prior ValDeltaGate best/weights.pt
        # 3. Runs uniform_swa_soup + sweep_layerwise_wise_ft + ParityGate + SHA-256 MANIFEST.json.`,
      invariants: "Produces drive:ml-library/<kind>/<id>/v1/{README.md, MANIFEST.json, data/} verified via SHA-256.",
      provenance: "Automates multi-stage post-training handoffs & training-library sealing rules.",
    },
    {
      group: "Turnkey CLI, Data & HF Interop",
      path: "hf.py",
      tag: "0.0 PEFT Bridge",
      summary: "Auto-splits (trunk, lm_head) on any HF CausalLM with pre-step-1 parity check and exports/imports canonical PEFT & WiSE-FT bundles.",
      code: `wrapped = wrap_hf_causal_lm("Qwen/Qwen3-1.7B", lora_r=16, lora_targets="all-linear")
# Excludes MoE .gate routers; verifies F.linear(backbone_fn(ids), lm_head.weight) == model(ids).logits
wrapped.save_peft_pretrained("runs/peft_adapter")  # Loadable directly by peft.PeftModel / vLLM / SGLang`,
      invariants: "0.0 fp32 & 0.0 bf16 same-dtype logit error in vanilla peft.PeftModel (0 myron imports at serve time).",
      provenance: "Eliminates bespoke CausalLM head-splitting & serves trained LoRA/RsLoRA/DoRA everywhere.",
    },
    {
      group: "Turnkey CLI, Data & HF Interop",
      path: "data.py",
      tag: "Shards & Slices",
      summary: "Turnkey JSONL chat tokenization, exact token-budget </think> truncation, ValDelta slice grouping, and 1-call Top-K shard capture.",
      code: `# Normalizes OpenAI messages / prompt-response / instruction-output with multi-turn -100 masks
capture_topk_shards("Qwen/Qwen3-4B", tok, "train.jsonl", "shards/", top_k=128)
batches = load_offline_topk_batches("shards/", tokenizer=tok, payload_weight=4.5, target_think_alpha=0.05)`,
      invariants: "582.74× shard compression in 6.15 s; binary-searched token budget preserves </think> across all tokenizers.",
      provenance: "Replaces ~350 lines of per-campaign collation, replay, and Top-K shard capture boilerplate.",
    },
    {
      group: "Turnkey CLI, Data & HF Interop",
      path: "cli.py",
      tag: "CLI + 1-Call API",
      summary: "5-command CLI (audit-leak, capture-topk, train, wise-ft, harvest) + 8-line train_causal_lm Python entrypoint (1 GPU or torchrun).",
      code: `# CLI: myron audit-leak | myron capture-topk | torchrun --nproc_per_node=2 -m myron.cli train | myron wise-ft
receipt, peft_dir = train_causal_lm("Qwen/Qwen3-1.7B", out_dir="runs/kd", mode="topk_kd", shard_dir="shards/")`,
      invariants: "Pre-flight LeakageGuard blocks training automatically on eval overlap; lazy __getattr__ avoids runpy warnings.",
      provenance: "Turnkey external entrypoint dogfooded in clean-room /data/tmp/stranger_cleanroom on 2× A100.",
    },
    {
      group: "Turnkey CLI, Data & HF Interop",
      path: "onboard.py",
      tag: "Any-Model Gate",
      summary: "Header-only ModelTopology discovery, role-policy & EXL3 solver fit, O(1-layer) streaming teacher-vs-quant KL, empirical packed_varlen leak probe, sub-block MoE attention fusion, and model-agnostic Tether/DFlash2 tap planning.",
      code: `topo = inspect_model_topology("checkpoints/model_dir")
plan = plan_role_quantization(topo, policy="balanced-mxfp8", door="rtx5090-32g")
kl_rep = evaluate_streaming_kl("checkpoints/model_dir", [[1, 9, 24, 5]], policies=["lossless-bf16", "balanced-mxfp8"])
receipt = onboard_model("checkpoints/model_dir", policy="balanced-mxfp8", door="rtx5090-32g")`,
      invariants: "0 tensor bytes read during header inspection; 0.0 lossless streaming KL; planted cross-row conv leak (0.458) and scaled residual (0/3 fused) rejected.",
      provenance: "Verified across 6 architectures + 2 negative safety controls in benchmarks/receipts/general_model_onboarding.json.",
    },
  ];

  function renderRepoExplorer() {
    const treeEl = document.getElementById("repo-tree");
    if (!treeEl) return;

    const groups = [];
    REPO_MODULES.forEach((m) => {
      if (!groups.includes(m.group)) groups.push(m.group);
    });

    let html = "";
    groups.forEach((g) => {
      html += `<div class="tree-group-label">${esc(g)}</div>`;
      REPO_MODULES.filter((m) => m.group === g).forEach((m) => {
        const sel = m.path === state.module;
        html += `
          <button type="button" class="tree-item" role="tab" aria-selected="${sel ? "true" : "false"}" data-mod-path="${esc(m.path)}">
            <span>${esc(m.path)}</span>
            <small>${esc(m.tag)}</small>
          </button>
        `;
      });
    });
    treeEl.innerHTML = html;

    treeEl.querySelectorAll("[data-mod-path]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.module = btn.getAttribute("data-mod-path");
        syncUrl();
        renderRepoExplorer();
      });
    });

    const cur = REPO_MODULES.find((m) => m.path === state.module) || REPO_MODULES[0];
    document.getElementById("insp-path").textContent = cur.path;
    document.getElementById("insp-summary").textContent = cur.summary;
    document.getElementById("insp-code").textContent = cur.code;
    document.getElementById("insp-invariants").textContent = cur.invariants;
    document.getElementById("insp-provenance").textContent = cur.provenance;
  }

  // ---------------------------------------------------------------------------
  // 5B. Delivery and verification gates (#slices-svg)
  // ---------------------------------------------------------------------------
  const DELIVERY_SLICES = [
    {
      id: 1,
      status: "SHIPPED",
      label: ["Contracts &", "Dual Runners"],
      short: "1 · Contracts & Runners",
      title: "Slice 1 [MEASURED & SHIPPED] — Layer 0 Contracts + Dual Runners (CUDA & MLX)",
      ships: "LeakageGuard, ShardFormat (962.48× compression), ValDeltaGate, ParityGate, LengthMatchedGroupSampler, atomic slot resume.",
      gate: "Exact resume on RTX PRO 6000 Blackwell. Padding fell from 66.93% to 2.52%. The CPU follow-up passed all 26 input checks, including six damaged library exports.",
    },
    {
      id: 2,
      status: "SHIPPED",
      label: ["LoRA, Sidecar", "& WiSE-FT"],
      short: "2 · LoRA/Sidecar & WiSE-FT",
      title: "Slice 2 [MEASURED & SHIPPED] — 248K Fused Kernels, DoRA/DeltaSidecar, SMPO & WiSE-FT",
      ships: "chunked_head.py, shortlist_kl.py (1-GEMM), LoRA/RsLoRA/DoRA/QDoRA, moe_qlora.py (3D-MoE NF4 + checkpointed packed_varlen), zero-init DeltaSidecar, SMPO/DPO, CpuEmaTracker + SWA + WiSE-FT, train-style.",
      gate: "RTX PRO 6000: 16K KL in 6.70 GiB at 41.8k tok/s. L4 22.04 GiB & A100 40 GB: Qwen3-Embedding-4B 2.80–3.05× (L4) & 1.37–2.76× (A100) faster in 6.78 GiB; OLMoE-1B-7B 8.01 GiB on L4 (HF PEFT OOMs); A100 Qwen3-30B-A3B NF4 (26.10 GiB) plus drinkme W8 Qwen3.8-27B & Qwen4-35B-A3B up to 2,048 tokens; physical L4: Qwen3.8 W4 to 2,048 tokens in 20.75 GiB, Qwen4 W4 to 1,024.",
    },
    {
      id: 3,
      status: "SHIPPED",
      label: ["4-Regime", "Distillation"],
      short: "3 · 4-Regime Distillation",
      title: "Slice 3 [MEASURED & SHIPPED] — 4-Regime Distillation & 2.44 GiB Preallocated Tiles",
      ships: "uld_loss.py (complement-mass Hybrid ULD), distill_offline.py, distill_online.py (0-GiB OPD), distill_nudge.py + preallocated tiles.",
      gate: "PASSED on RTX PRO 6000: 16K-tok 248K-vocab ceiling dropped 6.70 -> 2.44 GiB (+12.3% faster, <24 GiB cap); 152K->128K ULD @ 35.9k tok/s.",
    },
    {
      id: 4,
      status: "SHIPPED",
      label: ["Online RL", "GRPO / GSPO"],
      short: "4 · Online RL (GRPO/GSPO)",
      title: "Slice 4 [MEASURED & SHIPPED] — Online GRPO / DAPO / Dr.GRPO / GSPO + Live Delta Sync",
      ships: "chunked_token_logprobs, rollout_sync.py (InProcess / vLLM load_inplace / SGLang), rl_grpo.py (4 RLVR modes + 0-GiB disable_adapters() Ref-KL).",
      gate: "PASSED on 2× A100-SXM4-40GB: 16K-tok 248K RL logprobs in 2.37 GiB @ 40.0k tok/s (TRL OOMs >39.5 GiB); 19.7 ms GPU delta sync (0.0 nat drift); 84.7× RLVR climb.",
    },
    {
      id: 5,
      status: "SHIPPED",
      label: ["Zero-KV", "Drafters"],
      short: "5 · Speculative Drafters",
      title: "Slice 5 [MEASURED & SHIPPED] — Zero-KV Tether / DFlash2 Drafters & oMLX Exporter",
      ships: "drafter_tether.py (0.00 B draft KV, 1-GEMM 248K shortlist+KL, D-PACE survival, Rank-128 TrilinearSelector), omlx_bridge.py (uint32 guard + safetensors bundle).",
      gate: "PASSED on 24 GB RTX 4090: 2,048 anchors (10,240 248K-vocab draft tokens) in 2.98 GiB @ 5,873 anc/s (EAGLE/MTP OOMs at 1,024 anc); 0.0 PyTorch-vs-oMLX tau diff.",
    },
    {
      id: 6,
      status: "SHIPPED",
      label: ["Audio RNNT", "& Multimodal"],
      short: "6 · Audio RNNT & VLM",
      title: "Slice 6 [MEASURED & SHIPPED] — Streaming Multi-Chunk RNNT & Verifiable Dual-Script ASR",
      ships: "rnnt_loss.py (>2^31 INT32-safe CUDA rnnt_loss + vectorized anti-diagonal DP + 3D u=0 silence blank loss), audio_mm.py ({0,3,6,13} streaming FastConformer-RNNT).",
      gate: "PASSED on 24 GB RTX 4090: 0.0 loss diff vs torchaudio CUDA rnnt_loss; 57.6× VRAM / 58.6× speed on silence; 2.21B-elem (>INT32_MAX) lattice; 648.8k mel frames/s; 100%->0.0% silence hallucination.",
    },
    {
      id: 7,
      status: "SHIPPED",
      label: ["Autonomous", "Fleet Sealer"],
      short: "7 · Autonomous Fleet",
      title: "Slice 7 [MEASURED & SHIPPED] — 3-Stage Autonomous Chainer, WiSE-FT & ml-library Sealer",
      ships: "fleet/chainer.py + verify_sha256_manifest (0.069 ms pre-flight LeakageGuard -> LoRA SFT -> Top-64 KD -> GSPO RL -> SWA + WiSE-FT -> ParityGate -> MANIFEST.json).",
      gate: "PASSED on 24 GB RTX 4090: unattended 3-stage CUDA chain + real-time ValDeltaGate general_guard hold + WiSE-FT recovery + verified SHA-256 MANIFEST.json + $0/hr auto-teardown.",
    },
    {
      id: 8,
      status: "SHIPPED",
      label: ["Qwen3-1.7B", "vs TRL 1.20"],
      short: "8 · Qwen3-1.7B vs TRL",
      title: "Slice 8 [MEASURED & SHIPPED] — Real Qwen3-1.7B x86-64 Machine-Code Campaign vs TRL 1.20 & Harvester Control Plane",
      ships: "harvester.py (4.41× pace, 62.4% ceiling, live control.json), LoRALinear 4.745 GiB fix, token_weights, selective token_alpha_kl, On-Policy Self-Replay, lora_wise_ft.",
      gate: "PASSED on RTX PRO 6000 Blackwell (8 matched arms, 17.43M LoRA params): 2.80× lower KD VRAM & 13.04× faster than TRL DistillationTrainer; 68.8% dev / 56.3% test retention vs TRL 31.3%/14.6%; 12.50% dev MC (8.33% raw-hex synthesis).",
    },
    {
      id: 9,
      status: "SHIPPED",
      label: ["Turnkey CLI,", "PEFT & 2×DDP"],
      short: "9 · CLI, PEFT & 2×DDP",
      title: "Slice 9 [MEASURED & SHIPPED] — Turnkey HF/PEFT Bridge, Data/Shard Builders, CLI & 2-GPU torchrun DDP",
      ships: "hf.py (auto trunk/head split + canonical PEFT & WiSE-FT I/O), data.py (chat tokenizer + Top-K shard builder), dist.py (coalesced fp32 all_reduce DDP), cli.py + README.md.",
      gate: "PASSED on 2× A100-SXM4-40GB (clean-room /tmp install): 0.0 fp32 & 0.0 bf16 vanilla peft.PeftModel logit error (0 myron imports; 3.8e-5 DoRA in 2.03 GiB); 0.0 NCCL Rank-0/1 weight diff; 1.68× iso-batch & 1.94× weak-scale 2-GPU KD throughput (96.8% eff).",
    },
    {
      id: 10,
      status: "SHIPPED",
      label: ["Gemma-3 12B", "262K VLM"],
      short: "10 · Gemma-3 12B/27B VLM",
      title: "Slice 10 [MEASURED & SHIPPED] — Cross-Family Google Gemma-3 12B/27B VLM (V = 262,208) vs TRL 1.20 over 2-GPU DDP",
      ships: "VLM .language_model scoping + exclude_modules, multi-token </think> matching, eval_cot_stub, template-safe run_leak_audit, post-EOS/DAPO RL, split-GPU vLLM rollout sync, SVG + 5-README suite.",
      gate: "PASSED on 2× A100-SXM4-40GB (65.5M matched LoRA params): 1,006.1× 27B Top-128 shards in 26.22 GiB/rank @ 1,563 tok/s where TRL DistillationTrainer OOMs at 74.79 GiB (step 0); 0.0 bf16 zero-myron PEFT err; 66.67% unseen test retention (+18.75 pp vs Base).",
    },
    {
      id: 11,
      status: "SHIPPED",
      label: ["Inkling-2 26B", "594B MoE + Gov"],
      short: "11 · Inkling-2 Looped MoE",
      title: "Slice 11 [MEASURED & SHIPPED] — Inkling-2-Mini (26.4B Looped MoE, 200K, softcap=30) + drinkme 594B Teacher, Governance & Speech Hardening",
      ships: "30.0-softcapped giant-vocab kernels, Thin-QR SVD anchored WiSE-FT, grouped_mm + Triton sconv, hybrid-cache RL rollouts, myron data seal/restore/clean, atomic runner guards & bounded RNN-T/beam primitives.",
      gate: "MEASURED on RTX PRO 6000 Blackwell (9.78M matched LoRA): 594B Top-128 KD in 61.36 GiB (+744 KiB teacher) vs TRL 87.24 GiB OOM; 88.33% SFT (1.18×) & 85.00% Chained (100% Hebrew, +20 pp vs TRL RL) retention; 0.0 bf16 PEFT err; 1,570+ tests (limit: 0% raw-hex syn across 200-step r=16 attn-only arms). Follow-up: opt-in signature terms trailed the default on 3 seeds (matched_dev 40.64% vs 42.64%) and stay off; healed 4-bit drafter matched BF16 (top-1 12.62% vs 12.52%) at 1,583 vs 2,976 MiB inference peak. Triton vocabulary head: 1.74–2.75× on A100, 1.17–2.11× on RTX 5090, log-prob err ≤ 1e-6.",
    },
    {
      id: 12,
      status: "SHIPPED",
      label: ["One Package:", "drinkme → quant"],
      short: "12 · One Package",
      title: "Slice 12 [MEASURED & SHIPPED] · One Package: drinkme's Quantization Moves into Myron",
      ships: "myron/quant/ (drinkme's package moved whole with its 88 commits, every module byte for byte), a drinkme import alias (drinkme.X is the same module object as myron.quant.X), the myron quant CLI subcommand, a [quant] extra with version ranges and a constraints file with the exact versions the receipts used, one reader for disk, 9p and tmpfs.",
      gate: "PASSED on one A100-SXM4-40GB: both public W8 packs load from the merged tree, and Qwen3.8 and Qwen4 match the earlier A100 receipts on frozen identity, host digest, peak memory and validation. The merged tree passes 1,903 tests (38 skipped). The dual reader loaded Qwen4 in 134.5 s with the n-gram table in tmpfs and no second copy.",
    },
    {
      id: 13,
      status: "SHIPPED",
      label: ["quant export:", "10 Engine Formats"],
      short: "13 · quant export",
      title: "Slice 13 [MEASURED & SHIPPED · FIRST CUT] · Universal myron quant: Any Hugging Face Model to the Formats Serving Engines Load",
      ships: "myron quant export MODEL --format F --out DIR for any Hugging Face causal LM: compressed-tensors for vLLM and SGLang through llm-compressor (w4a16-gptq, w4a16-awq, fp8, nvfp4, mxfp4, w8a8-int8), GGUF for llama.cpp and Ollama (q8_0, q6_k, q5_k_m, q4_k_m), calibration text checked by LeakageGuard, a quality gate against BF16 on every export, a receipt per export.",
      gate: "MEASURED on one RTX PRO 6000 Blackwell, plus an L4 for INT8: Qwen3-8B and Granite-3.3-8B-Instruct in all ten formats. Qwen3-8B in vLLM (BF16 perplexity 13.71): FP8 13.85 at 95.2% top-1 agreement, W4A16 GPTQ 14.27 at 89.2%. GGUF Q8_0 mean KL 0.0015, Q4_K_M 0.0288 at 93.3% top-1. Each export gets a noise floor, tail statistics, a PASS/WARN/FAIL verdict and a BF16 repair ladder for failing GGUFs. Open: INT8 W8A8 is not served by vLLM 0.35 on SM100/SM120; Granite Q8_0 keeps a flash-attention tail; head-to-head against AutoRound, GPTQModel and Unsloth GGUFs is next.",
    },
    {
      id: 14,
      status: "MEASURED",
      label: ["Co-serve: QLoRA", "on the Served Base"],
      short: "14 · Co-serve",
      title: "Slice 14 [MEASURED · FIRST CUT] · Co-serve: One GPU Serves a Quantized Model and Trains QLoRA on the Same Base",
      ships: "myron coserve: verify (a compressed-tensors W4A16/W8A16 checkpoint imported exactly into Myron's group-affine codes), train (QLoRA beside vllm serve with a greedy, polite or idle governor and gated hot swaps through load_lora_adapter), parity (per-token log-probs, trainer against server), bench (closed-loop load for each trainer mode).",
      gate: "MEASURED on one RTX 5090 (Qwen3-8B W4A16 GPTQ, vLLM 0.35): the import is bit-exact on all 252 matrices. Trainer and server differ by 0.024 mean |Δ log-prob|, against the adapter's own 0.45. Eight gated hot swaps under load were all accepted at about 30 ms each (held-out loss 1.536 to 1.304). Training alone runs at 2,957 tok/s. The idle governor keeps per-session decode unchanged at 4 sessions (165 tok/s) and at 8K prompts (120 tok/s) while training at 733 to 802 tok/s; at one session it costs 20% (176 to 140).",
    },
    {
      id: 15,
      status: "ACTIVE",
      label: ["myron tether", "Qwen4 Tether v4"],
      short: "15 · myron tether",
      title: "Slice 15 [IN PROGRESS] · myron tether: the Production Qwen4 Tether Trainer in Myron",
      ships: "myron/tether/model.py (Tether v1 to v4; v4: 393M dense trunk, rank-256 trilinear selector codebooks, zero draft KV), myron/tether/train.py (online trainer with an in-process vLLM FP8 teacher, DPACE survival-weighted top-16 shortlist loss, top-128 soft KL, DAgger on-policy rollouts, per-domain non-regression guard), myron/tether/vllm_patch.py, myron tether {train,patch-vllm}.",
      gate: "OPEN: a retrain from v4 on 2× A100 40 GB, over 184,927 conversations with 10,222 new multilingual and prose ones, was stopped on 19 December 2026. No checkpoint beat v4. About nine in ten of its validation rows had been training rows of v4, so the test has to be repeated. Rows are held out by conversation now, and a checkpoint records which ones it was trained on. A new drafter must beat the published v4 on the per-domain validation with no domain regressing, and raise tokens per round on the 24-prompt Qwen4 RTX 4090 benchmark (268.7 tok/s at 2.49 tokens per round).",
    },
    {
      id: 16,
      status: "ACTIVE",
      label: ["Glimmer 1.5", "on Apple Silicon"],
      short: "16 · Glimmer 1.5 on Mac",
      title: "Slice 16 [IN PROGRESS] · Muse Glimmer 1.5 30B on Apple Silicon: Meta's Trained INT4 Grid as MLX Affine Weights",
      ships: "myron quant import-glimmer (every code byte copied, each trained scale and bias repeated over groups of 64 or 128, a second pass refuses any changed code), myron quant graft-glimmer-vision (a build's language weights with another build's vision tower), glimmer_gate.py (the 59.6 GB BF16 reference scored one layer at a time), glimmer_panel.py (--exclude drops rows shared with calibration text), bench_chat.py, verify_route_profile.py, context_depth_profile.py, cache_probe.py, kv_quality.py, affine_attention_bench.py, conc_bench.py, conc_depth.py, depth_decode.py and glimmer_projections.py. The Mac recipe pins glimmer15-recipe-4 with native video, packed causal attention, shorter batched draft blocks and selective SSD reads. The 417 projections reached 278.51 GB/s for one row and 257.79 GB/s for six.",
      gate: "IN PROGRESS on Apple M5 Pro, 64 GB (oMLX 0.8.7, MLX 0.32.5): 718 modules, all codes identical; KL(trained‖import) 0.00043 at a noise floor of 0.00029. Clean panel against BF16: Meta INT4 KL 0.056 / 92.3% top-1 / perplexity 4.137; oQ5e 0.0082 / 97.0% / 4.015; the 48 GB build (oQ4e, 16.55 GiB) 0.0343 / 94.1% / 4.082. Three sessions with 8-bit KV, engine 3 versus implicit masks and shorter draft blocks, median tok/s each: 24.93 to 26.75 on short prompts, 15.59 to 16.76 at 64K and 5.12 to 6.45 at 988K. These are capped throughput runs. 8-bit KV against native: KL 0.00076, 99.1% same top token. A 9-row verify at 1M tokens: 349 to 196 ms. Prefix cache at 988K tokens: 2 h 04 min cold, 7.4 s for the next turn. Engine 3 passed the video order and replay test. Open: upstream review and measurement on a 48 GB Mac.",
    },
    {
      id: 17,
      status: "SHIPPED",
      label: ["Mistral 5 Flash", "Two DGX Sparks"],
      short: "17 · Mistral 5 Flash",
      title: "Slice 17 [MEASURED & SHIPPED] · Mistral 5 Flash v2 on two DGX Sparks",
      ships: "Myron v2 (myron.flash.mxfp4.2) trims zero columns before ReLU² energy budgeting, packs E8M0 scales without fallback, applies balanced per-module MXFP8 to GDP, shared experts and dense FFNs, and keeps Sparse MQA, MoE latent matrices, lm_head, embeddings and Pixtral Vision lossless (190.64 GiB TP2 with native 3-token MTP).",
      gate: "The GDP kernel matched single rows up to 20,000 tokens on RTX PRO 6000. The ledger matched 161.46 GiB of routed weights. On 364 low-effort call tokens at zero energy loss, balanced and full trunk MXFP8 measured 0.007479 and 0.020676 nats per token. The original JSON rows used plain text. All five Flash benchmark client findings are fixed (unique cold nonces and cache_salt, delivery_decode_tps burst timing, 999,981-token 1M needle sizing with incremental receipts, side-bound vision checks and optional flash-bench imports), and docs/quant/recipes/flash-v2-spark ships all three b12x patches plus two-rank DGX Spark and Lenovo PGX export/serve commands. 116-row held-out ablation (115,145 tokens, 9 domains) against the unquantized 422B teacher: KL 0.004003 nats, 97.69% top-1, 99.99% top-5, perplexity 3.6198 vs 3.6198 (+0.001%), bit-exact Vision (275/275 tensors). Live on 2x DGX Sparks (rebased Flare + Dual-NVFP4 decode + MXFP8 lm_head + MTP k=5 + screened exact-BF16 MTP draft head + ordered_up M=24,36,48): c=1 median 63.45 tok/s (60.27 median / 60.32 best agg), c=2 median 85.73 agg (up to 86.15), 10K adaptive median 53.07 (up to 57.03) and fixed median 53.82 (up to 53.93), short median 52.20 (up to 53.84), 1M needle PASS at 47.19 tok/s and 483.5 s TTFT on Core 2 (1,005,302 tok) and 455.02 s TTFT on Core 3 (1,008,061 tok), c=8 up to 171.18 agg tok/s (median 166.22 on Core 2, 200.51 GPU tok/s on Core 3), and warmed GPU steps down to 35.58 ms b1_w1 (92.1% read / 94.8% memcpy ceiling), 53.34 ms b1_w4 and 63.87 ms b1_w6 in roofline-gb10.json.",
    },
    {
      id: 18,
      status: "MEASURED",
      label: ["LoRA subspace", "guard"],
      short: "18 · LoRA guard",
      title: "Slice 18 [MEASURED · OFF BY DEFAULT] · LoRA Subspace Guard: Less Forgetting in SFT",
      ships: "myron train --subspace-text FILE. The base model reads 4,096 tokens of general text once. For each layer input, Myron keeps the directions that hold 90% of the energy and projects LoRA A off them at the start and after every optimizer step. DoRA, other trainable weights, and general text that is not plain UTF-8 or holds eval prompts are refused. A checkpoint resumes only under the same text and energy.",
      gate: "MEASURED on one DGX Spark (Qwen3-1.7B-Base, tulu-3, three seeds an arm): the WikiText loss rise fell from 0.0176 to 0.0013 and the C4 rise from 0.0094 to 0.0014. Held-out task loss rose by 0.003. Random directions of the same count gave no gain. A repeat on an L4 with calibration text from another WikiText split (two seeds) gave 0.0189 to 0.0006 and 0.0096 to 0.0013. Not tested on MoE or larger models. Receipt: benchmarks/receipts/lora_subspace_guard_gb10.json.",
    },
    {
      id: 19,
      status: "SHIPPED",
      label: ["Activation", "checkpointing"],
      short: "19 · Auto checkpointing",
      title: "Slice 19 [MEASURED & SHIPPED] · myron train Picks Activation Checkpointing by Itself",
      ships: "--grad-ckpt-fraction auto is the default. Before the first step Myron runs the widest micro-batch and checkpoints only the layers whose activations do not fit in free GPU memory. A tenth of the free memory stays unused. On a DGX Spark, where the CPU shares the memory, a fifth of all memory is left to the host. If a step still runs out of memory, every layer is checkpointed from then on and the step is repeated. The adapter EMA leaves the GPU in one queued copy: 1.3 ms per step instead of 13.",
      gate: "MEASURED with the default flags against fe53c33, r16 adapters, best of three runs, supervised tok/s. RTX PRO 6000: Qwen3-1.7B 15,089 to 22,068 (1.46x), Qwen3-8B 4,375 to 6,290 (1.44x). DGX Spark: Qwen3-1.7B 2,607 to 3,631 (1.39x). With 24 rows per micro-batch on the Spark, Myron checkpointed 6 of 28 layers, reached 3,280 instead of 2,607 and left 31.4 GiB to the host. Runs hold more GPU memory: 19.8 GiB instead of 6.0 for the 1.7B run. Receipts: benchmarks/receipts/auto_checkpointing_pro6000.json and auto_checkpointing_gb10.json.",
    },
    {
      id: 20,
      status: "SHIPPED",
      label: ["Glimmer Q24", "DFlash2 training"],
      short: "20 · Glimmer DFlash2",
      title: "Slice 20 · Train and measure the Glimmer Q24 assistant",
      ships: "myron dflash2 glimmer checks the archive and MLX capture, trains three variants against the frozen Q24 target and exports the assistant for oMLX. Replaying each training log against the archive recovered 867,029 prompt and 343,676 reply tokens per arm.",
      gate: "On the RTX PRO 6000, joint training lifted the accepted prefix from 3.6180 to 3.6233 at width 8 and tied stock at width 16. Two of 22 recomputed choices differed from MLX. On the 24 GiB M6 all 48 turn pairs matched. Joint won 6 of 12 fixed-session wall timings. I kept the stock assistant.",
    },
    {
      id: 21,
      status: "ACTIVE",
      label: ["Author writer", "Who wrote it?"],
      short: "21 · Author writer",
      title: "Slice 21 [IN PROGRESS] · myron author-writer: a Causal LM Names the Author",
      ships: "myron author-writer encode, train and read. Packed rows with exact isolation, any number of authors, an optional contrast between candidates, given pack plans, held-out scores on the way, exact resume and PEFT export. Decoder layers are fused for LoRA on frozen weights, and FP8 can carry the backward pass. myron pair-specialist trains small models on matched pairs of texts by two authors.",
      gate: "IN PROGRESS. Each speed change must stay within 0.015 nats mean and 0.03 max of fp32, with a gradient cosine of at least 0.99, a gradient error of at most 0.15 and no leaks. Qwen3-14B-Base on one RTX PRO 6000 Max-Q, best of three runs: 2,315 tok/s unfused, 3,956 fused, 4,813 with FP8 backward. All pass on public text without a contrast. On real rows FP8 failed on four rows from a fresh adapter at rank 16 (error 0.151). In 200 updates it learned like bf16, so the gate now takes the gradient of 32 rows (error 0.063) and decides at the start of each run. With a contrast, fused bf16 passes and FP8 backward fails. With six candidates, one shared prefix and fp32 sums train up to 2.48 rows/s, against 1.10 with copied prefixes. When the gate fails on all rows, it leaves out up to a quarter of them, whose gradient rounding alone turns, and checks their scores and their likelihood gradient instead. Four cards: up to 19,075 tok/s, or 10.87 rows/s with the contrast. On a GPU the final gate passes fresh adapters without a contrast and a trained one with it. Open: a contrast from a fresh adapter, which it refuses, loss curves with a contrast, and most small models with their new start on public text. Receipts: benchmarks/receipts/author_writer_pro6000.json, benchmarks/receipts/pair_specialist_pro6000.json.",
    },
    {
      id: 22,
      status: "SHIPPED",
      label: ["General models:", "myron onboard"],
      short: "22 · myron onboard",
      title: "Slice 22 [MEASURED & SHIPPED] · General Model Onboarding Across Quant, Training & Drafters",
      ships: "myron quant inspect, myron quant solve --ckpt, myron quant eval-kl, and myron onboard. Header-only ModelTopology across 16 tensor roles (dense, split/3D MoE, hybrid recurrent + attention, MLA, MTP, VLM), dense & MoE EXL3 rate search, O(1-layer) streaming teacher-vs-quant KL, empirical 3-row probe_packed_varlen leak gate, sub-block attention layer fusion with pre-commit forward/backward parity checks, and TargetTapAdapter + CompactDraftVocab for Tether and DFlash2.",
      gate: "PASSED on deterministic CPU synthetic fixtures across 6 architectures (Qwen3 GQA, Llama, Qwen3Moe, Mixtral, custom standalone CausalLM outside static allowlists, and hybrid VLM with linear-recurrent + MLA + 3D MoE + MTP) plus 2 negative safety controls: 0.0 lossless layer-streaming KL, 4/4 full dense fusion and 4/4 MoE attention sub-block fusion with exact FP32 master gradients, 0.0 packed cross-row/future leak, planted causal Conv1d cross-row leak rejected (0.458), and planted 0.5x residual scaling rejected (0/3 layers fused). Receipt: benchmarks/receipts/general_model_onboarding.json.",
    },
  ];
  state.slice = clampInt(state.slice, DELIVERY_SLICES[0].id, DELIVERY_SLICES.at(-1).id, DELIVERY_SLICES.at(-1).id);
  const compactSlices = window.matchMedia("(max-width: 760px)");
  compactSlices.addEventListener("change", renderSlicesSvg);

  function renderSlicesSvg() {
    const svg = document.getElementById("slices-svg");
    if (!svg) return;

    const perRow = compactSlices.matches ? 3 : Math.ceil(DELIVERY_SLICES.length / 2);
    const rows = Math.ceil(DELIVERY_SLICES.length / perRow);
    svg.setAttribute("viewBox", `0 0 ${perRow * 124 + 10} ${rows * 84 + 8}`);
    const restoreFocus = svg.contains(document.activeElement);
    const xOf = (idx) => 10 + (idx % perRow) * 124;
    const yOf = (idx) => 12 + Math.floor(idx / perRow) * 84;

    let out = "";
    DELIVERY_SLICES.forEach((s, idx) => {
      const x = xOf(idx);
      const y = yOf(idx);
      const active = s.id === state.slice;
      const lines = s.label;
      const shipped = s.status === "SHIPPED";
      const measured = s.status === "MEASURED";
      const done = shipped || measured;
      const isActive = s.status === "ACTIVE";
      const isNext = s.status === "NEXT" || isActive;
      const headLabel = shipped ? `S${s.id} · SHIPPED` : measured ? `S${s.id} · MEASURED` : isActive ? `S${s.id} · IN PROGRESS` : isNext ? `S${s.id} · NEXT UP` : `SLICE ${s.id}`;
      const strokeCol = active ? "#7df1bf" : done ? "#48a992" : isNext ? "#ffba83" : "#2f505a";
      out += `
        <g class="svg-interactive-node" data-slice-id="${s.id}" tabindex="0" role="button" aria-pressed="${active}" aria-label="Inspect ${esc(s.title)}">
          <rect x="${x}" y="${y}" width="114" height="68" rx="6" fill="${active ? "#194856" : done ? "#133741" : "#0e262f"}" stroke="${strokeCol}" stroke-width="${active ? "2" : "1.2"}" shape-rendering="crispEdges"/>
          <text x="${x + 10}" y="${y + 19}" fill="${done ? "#7df1bf" : isNext ? "#ffba83" : "#9bb7bf"}" font-family="JetBrains Mono, monospace" font-size="${isActive ? "9.2" : "9.8"}" font-weight="600">${esc(headLabel)}</text>
          <text x="${x + 10}" y="${y + 37}" fill="${active ? "#ffffff" : "#dce9ec"}" font-family="Public Sans, sans-serif" font-size="10.8" font-weight="600">${esc(lines[0])}</text>
          <text x="${x + 10}" y="${y + 53}" fill="${active ? "#bfe3dc" : "#9bb7bf"}" font-family="Public Sans, sans-serif" font-size="10.4">${esc(lines[1])}</text>
        </g>
      `;
      if (idx < DELIVERY_SLICES.length - 1) {
        // A dashed link marks slices that this strip does not show.
        const skips = DELIVERY_SLICES[idx + 1].id !== s.id + 1;
        const dash = skips ? ' stroke-dasharray="2 2"' : "";
        if ((idx + 1) % perRow === 0) {
          // The last box of a row links down and back to the first box of the next row.
          const xNext = xOf(idx + 1) + 57;
          out += `
            <path d="M ${x + 57} ${y + 68} V ${y + 76} H ${xNext} V ${y + 84}" fill="none" stroke="#53cbb8" stroke-width="1.6"${dash}/>
          `;
        } else {
          out += `
            <line x1="${x + 114}" y1="${y + 34}" x2="${x + 124}" y2="${y + 34}" stroke="#53cbb8" stroke-width="1.6"${dash}/>
          `;
        }
      }
    });

    svg.innerHTML = out;
    svg.querySelectorAll("[data-slice-id]").forEach((g) => {
      const pick = () => {
        state.slice = Number(g.getAttribute("data-slice-id"));
        syncUrl();
        renderSlicesSvg();
      };
      g.addEventListener("click", pick);
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          pick();
        }
      });
    });

    const cur = DELIVERY_SLICES.find((s) => s.id === state.slice) || DELIVERY_SLICES[0];
    if (restoreFocus) svg.querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
    document.getElementById("slice-ships-title").textContent = cur.title;
    document.getElementById("slice-ships-body").textContent = cur.ships;
    document.getElementById("slice-gate-body").textContent = cur.gate;
  }

  // ---------------------------------------------------------------------------
  // SVG Download & Share Link Utilities
  // ---------------------------------------------------------------------------
  function exportSvg(svgId, filename) {
    const el = document.getElementById(svgId);
    if (!el) return;
    const clone = el.cloneNode(true);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const vb = (el.getAttribute("viewBox") || "0 0 740 440").split(/\s+/).map(Number);
    const bg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    bg.setAttribute("x", String(vb[0] || 0));
    bg.setAttribute("y", String(vb[1] || 0));
    bg.setAttribute("width", String(vb[2] || 740));
    bg.setAttribute("height", String(vb[3] || 440));
    bg.setAttribute("fill", "#112f39");
    clone.insertBefore(bg, clone.firstChild);

    const blob = new Blob([clone.outerHTML], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // ---------------------------------------------------------------------------
  // Event Wiring & Initial Boot
  // ---------------------------------------------------------------------------
  function init() {
    document.querySelectorAll("[data-recipe-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.recipe = btn.getAttribute("data-recipe-btn");
        syncUrl();
        updateArchControls();
        renderArchSvg();
      });
    });

    document.querySelectorAll("[data-vmode-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.vmode = btn.getAttribute("data-vmode-btn");
        syncUrl();
        updateVocabControls();
        renderVocabChart();
      });
    });

    document.querySelectorAll("[data-tok-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tokens = Number(btn.getAttribute("data-tok-btn"));
        syncUrl();
        updateVocabControls();
        renderVocabChart();
      });
    });

    document.querySelectorAll("[data-ckpt-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.ckpt = btn.getAttribute("data-ckpt-btn");
        syncUrl();
        updateValDeltaControls();
        renderValDeltaChart();
      });
    });

    const slTower = document.getElementById("alpha-tower");
    const slLm = document.getElementById("alpha-lm");
    if (slTower && slLm) {
      slTower.value = String(state.alphaTower);
      slLm.value = String(state.alphaLm);
      slTower.addEventListener("input", () => {
        state.alphaTower = parseFloat(slTower.value);
        syncUrl();
        renderWiseFtChart();
      });
      slLm.addEventListener("input", () => {
        state.alphaLm = parseFloat(slLm.value);
        syncUrl();
        renderWiseFtChart();
      });
    }

    document.querySelectorAll("[data-distill-tab]").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.distill = tab.getAttribute("data-distill-tab");
        syncUrl();
        renderDistillSvg();
      });
    });

    document.querySelectorAll("[data-dfmodel-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.dfmodel = btn.getAttribute("data-dfmodel-btn");
        syncUrl();
        renderDogfoodSvg();
      });
    });

    document.querySelectorAll("[data-dfview-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.dfview = btn.getAttribute("data-dfview-btn");
        syncUrl();
        renderDogfoodSvg();
      });
    });

    document.querySelectorAll("[data-gview-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.gview = btn.getAttribute("data-gview-btn");
        syncUrl();
        renderGlimmerSpeedSvg();
      });
    });

    document.querySelectorAll("[data-gdepth-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.gdepth = btn.getAttribute("data-gdepth-btn");
        syncUrl();
        renderGlimmerDepthSvg();
      });
    });

    document.querySelectorAll("[data-export-svg]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-export-svg");
        exportSvg(target, target + ".svg");
      });
    });

    const copyBtn = document.getElementById("copy-link-btn");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        syncUrl();
        try {
          await navigator.clipboard.writeText(window.location.href);
          copyBtn.setAttribute("data-copied", "true");
          const label = copyBtn.querySelector("span");
          const prev = label.textContent;
          label.textContent = "Copied URL";
          setTimeout(() => {
            copyBtn.removeAttribute("data-copied");
            label.textContent = prev;
          }, 1600);
        } catch (_) {
          window.prompt("Copy shareable view URL:", window.location.href);
        }
      });
    }

    updateArchControls();
    renderArchSvg();
    updateVocabControls();
    renderVocabChart();
    updateValDeltaControls();
    renderValDeltaChart();
    renderWiseFtChart();
    renderDistillSvg();
    renderSaturationSvg();
    renderDogfoodSvg();
    renderHarvesterSvg();
    renderGlimmerThreeSvg();
    renderGlimmerMemorySvg();
    renderGlimmerKvSvg();
    renderGlimmerRowsSvg();
    renderGlimmerHeadSvg();
    renderGlimmerQualitySvg();
    renderGlimmerSpeedSvg();
    setupGlimmerServing();
    renderGlimmerDepthSvg();
    renderGlimmerCacheSvg();
    renderRepoExplorer();
    renderSlicesSvg();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
