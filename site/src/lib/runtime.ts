// Each recipe starts in the directory containing the selected download.
import { createHash } from "node:crypto";
import { downloadUrl } from "./catalog.ts";
import { href, seg } from "./config.ts";
import type { FileEntry, Version } from "./types.ts";
import { adapterBundle } from "./runtime-package.ts";

interface Download { href: string; name: string; sizeBytes: number; label: string; sha256: string }
export interface RuntimeRequirement {
  customRuntime: boolean;
  badge: string;
  summary: string;
  supported: string[];
  unsupported: string[];
}
export interface RuntimeTab { name: string; note: string; command: string; docs: string; setup?: string; setupLabel?: string; prepare?: string }
export interface RuntimeGuide { download: Download | null; tabs: RuntimeTab[]; requirement?: RuntimeRequirement }

const LLAMA_DOCS = "https://github.com/ggml-org/llama.cpp/blob/ece963f41b0b02d7a0d61436ae365762c073a4c8/tools/server/README.md";
const MAX_RANKS = [1, 8, 16, 32, 64, 128, 256, 320, 512];
const CLONE = "git clone --depth 1 --branch b10450 https://github.com/ggml-org/llama.cpp.git llama.cpp";
const DEPS = "python3 -m pip install ./llama.cpp/gguf-py torch transformers sentencepiece protobuf";
const quote = (s: string) => "'" + s.replaceAll("'", "'\\''") + "'";

function link(file: FileEntry, label: string): Download {
  return { href: downloadUrl(file), name: file.name, sizeBytes: file.size_bytes, label, sha256: file.sha256 };
}

function llamaTab(v: Version, prepare: string, adapter: string, packaged: boolean): RuntimeTab {
  const { repo_id, revision } = v.profile.source;
  const gguf = v.profile.files.find(f => f.path.toLowerCase().endsWith(".gguf"));
  const base = gguf ? `./base/${gguf.path}` : "./base.gguf";
  const download = `hf download ${repo_id} --revision ${revision} --local-dir ./base`;
  const setup = gguf ? download : [download, CLONE, DEPS,
    "python3 llama.cpp/convert_hf_to_gguf.py ./base --outtype bf16 --outfile ./base.gguf"].join("\n");
  return {
    name: "llama.cpp", docs: LLAMA_DOCS, setup,
    note: packaged
      ? "Use the included F32 GGUF adapter with a base GGUF from the pinned revision. The bundle includes the llama.cpp load-check details."
      : "Use a base GGUF from the pinned revision with the GGUF adapter.",
    prepare, command: `llama-server -m ${base} --lora ${adapter}`,
  };
}

function peftTabs(v: Version, prepare: string, dir: string, rank?: number): RuntimeTab[] {
  const { repo_id, revision } = v.profile.source;
  const moduleName = `${v.patch.slug}-${v.label}`;
  // An externally hosted config can declare a per-module rank pattern.
  const chooseRank = `import json; c=json.load(open("${dir}/adapter_config.json")); r=max([c["r"], *(c.get("rank_pattern") or {}).values()]); print(next(n for n in ${JSON.stringify(MAX_RANKS)} if n >= r))`;
  const cap = rank === undefined ? `"$(python3 -c '${chooseRank}')"` : MAX_RANKS.find(r => r >= rank);
  const tabs: RuntimeTab[] = [];
  if (cap) {
    tabs.push({
      name: "vLLM", docs: "https://docs.vllm.ai/en/stable/features/lora/",
      note: `Select ${moduleName} in the request’s model field. vLLM serving has not been tested for this adapter.`,
      prepare, command: [`vllm serve ${repo_id} --revision ${revision} \\`, `  --enable-lora --max-lora-rank ${cap} \\`, `  --lora-modules ${moduleName}=${dir}`].join("\n"),
    });
  }
  tabs.push({
    name: "Transformers", docs: "https://huggingface.co/docs/peft/quicktour",
    note: "Load the pinned checkpoint and attach the adapter with Transformers, PyTorch and PEFT installed.",
    prepare, command: ["python3 - <<'PY'", "import transformers", "from peft import PeftModel", "",
      `repo, rev = "${repo_id}", "${revision}"`,
      "config = transformers.AutoConfig.from_pretrained(repo, revision=rev)",
      "model_class = getattr(transformers, config.architectures[0])",
      "base = model_class.from_pretrained(repo, revision=rev, dtype=\"auto\")",
      `model = PeftModel.from_pretrained(base, "${dir}")`,
      "tok = transformers.AutoTokenizer.from_pretrained(repo, revision=rev)",
      "tokens = tok(\"What is 2 + 2?\", return_tensors=\"pt\")",
      "print(tok.decode(model.generate(**tokens, max_new_tokens=12)[0]))", "PY"].join("\n"),
  });
  return tabs;
}

function fetchAndVerify(f: FileEntry, dest = `./${f.name}`): string[] {
  return [
    `curl -fL ${quote(f.links[0].href)} -o ${quote(dest)}`,
    `printf '%s  %s\\n' ${quote(f.sha256)} ${quote(dest)} | shasum -a 256 -c -`,
  ];
}

function sidecarGuide(v: Version): RuntimeGuide {
  const byName = (name: string) => v.files.find(f => f.name === name);
  const memtQwen4 = v.files.find(f => f.name.startsWith("memt-qwen4-") && f.name.endsWith(".gguf"));
  const memtGguf = byName("memt.gguf");
  const entryWeights = byName("entry.safetensors");
  const loopJson = byName("loop.json");
  const coreWeights = byName("core_adapter.safetensors");
  const coreConfig = byName("core_adapter_config.json");
  const codaWeights = byName("coda_adapter.safetensors");
  const codaConfig = byName("coda_adapter_config.json");
  const sushiWeights = byName("loop_adapter_mlx.safetensors");
  const sushiConfig = byName("loop_adapter_mlx.json");
  const vllmQwen4Weights = byName("ckpt_best_alesha_v3.safetensors");
  const vllmQwen4Config = byName("ckpt_best_alesha_v3.json");
  const vllmFlashWeights = byName("ckpt_final.safetensors");
  const vllmFlashConfig = byName("ckpt_final.json");
  const vllmQwen38Weights = byName("ckpt_200.safetensors");
  const vllmQwen38Config = byName("ckpt_200.json");

  // 1. MemT Qwen4-35B-A3B (custom Linux x86_64 + NVIDIA CUDA llama.cpp build)
  if (memtQwen4) {
    const download = link(memtQwen4, "MemT GGUF sidecar");
    const requirement: RuntimeRequirement = {
      customRuntime: true,
      badge: "Requires llama.cpp-qwen4-memt (Linux CUDA)",
      summary: "Stock llama.cpp, Ollama, and LM Studio cannot load MemT memory blocks — they will reject --memt or run plain Qwen4 without memory. Requires the author's MemT-enabled build (Linux x86_64 + NVIDIA CUDA only; not macOS, Windows, or AMD).",
      supported: ["llama.cpp-qwen4-memt (Linux x86_64 + NVIDIA CUDA sm_70–sm_90)"],
      unsupported: ["Stock llama.cpp", "Ollama", "LM Studio", "macOS / Windows / AMD GPUs", "Plain PEFT"],
    };
    const tabs: RuntimeTab[] = [{
      name: "llama.cpp-memt (Linux CUDA)",
      docs: "https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b",
      note: "Linux x86_64 + NVIDIA GPU only. Download the MemT-enabled llama.cpp build and a Qwen4-35B-A3B GGUF quant (UD-IQ3_XXS / Q4_K_M / Q5_K_M), then open http://127.0.0.1:18085/memt.",
      setupLabel: "Download the MemT-enabled Linux CUDA build & base GGUF",
      setup: [
        "hf download kabe0515/memt-Qwen4-35b-a3b llama.cpp-qwen4-memt-linux-x64-cuda12.9.zip --local-dir .",
        "unzip -q llama.cpp-qwen4-memt-linux-x64-cuda12.9.zip",
        "# Download a Qwen4-35B-A3B GGUF quant (e.g. Q4_K_M or split UD-IQ3_XXS) from the same repo",
      ].join("\n"),
      command: [
        "./llama.cpp-qwen4-memt-linux-x64-cuda12.9/start-memt-server.sh \\",
        `  ./Qwen4-35B-A3B-Q4_K_M.gguf ./${memtQwen4.name}`,
      ].join("\n"),
    }];
    return { download, tabs, requirement };
  }

  // 2. MemT Qwen3.8-27B (kabedayo/llama.cpp-memt fork)
  if (memtGguf) {
    const download = link(memtGguf, "MemT GGUF sidecar");
    const requirement: RuntimeRequirement = {
      customRuntime: true,
      badge: "Requires llama.cpp-memt fork",
      summary: "Stock llama.cpp loads Qwen3.8-27B as a plain model without activating MemT memory. Install the isolated fork (`wsp runtime install llama-cpp-memt` or `brew install relux-works/tap/llama-cpp-memt`) as `llama-server-memt` — stock `llama-server` is never overwritten.",
      supported: ["llama-server-memt via relux-works/tap/llama-cpp-memt or kabedayo/llama.cpp-memt (--memt)"],
      unsupported: ["Stock llama.cpp", "Ollama", "LM Studio", "Plain PEFT / Transformers"],
    };
    const tabs: RuntimeTab[] = [{
      name: "llama.cpp-memt (fork)",
      docs: "https://github.com/kabedayo/llama.cpp-memt",
      note: "Runs as isolated `llama-server-memt` (coexists safely alongside stock `llama-server`), then open http://127.0.0.1:8080/memt. Memory persists in state.gguf across restarts.",
      setupLabel: "Install isolated llama-server-memt (explicit consent via wsp, Homebrew, or source)",
      setup: [
        "# Recommended (isolated, never overwrites stock llama-server):",
        "wsp runtime install llama-cpp-memt",
        "# Or via Homebrew (audited fork relux-works/llama.cpp-memt @ 60a5fc4429):",
        "brew install relux-works/tap/llama-cpp-memt",
        "# Or build upstream CUDA from source:",
        "git clone --depth 1 https://github.com/kabedayo/llama.cpp-memt.git",
        "cmake -B llama.cpp-memt/build -S llama.cpp-memt -DGGML_CUDA=ON -DLLAMA_USE_PREBUILT_UI=OFF",
        "cmake --build llama.cpp-memt/build --target llama-server -j",
      ].join("\n"),
      command: [
        "llama-server-memt -m ./Qwen3.8-27B-Q4_K_M.gguf \\",
        `  --memt ./${memtGguf.name} \\`,
        "  --memt-state-file ./state.gguf -ngl 99 -c 4096 --port 8080",
      ].join("\n"),
    }];
    return { download, tabs, requirement };
  }

  // 3. Looped DeepSeek-V4.1-Flash (sushi + vLLM dsv41_loop)
  if (entryWeights && loopJson && coreWeights && coreConfig && codaWeights && codaConfig) {
    const download = link(entryWeights, "Sidecar entry weights");
    const dir = `./${v.patch.slug}-${v.label}-sidecar`;
    const prepare = [
      `mkdir -p ${dir}/core ${dir}/coda`,
      `cp ./${entryWeights.name} ${dir}/entry.safetensors`,
      ...fetchAndVerify(loopJson, `${dir}/loop.json`),
      ...fetchAndVerify(coreWeights, `${dir}/core/adapter.safetensors`),
      ...fetchAndVerify(coreConfig, `${dir}/core/adapter_config.json`),
      ...fetchAndVerify(codaWeights, `${dir}/coda/adapter.safetensors`),
      ...fetchAndVerify(codaConfig, `${dir}/coda/adapter_config.json`),
    ].join("\n");
    const { repo_id, revision } = v.profile.source;
    const requirement: RuntimeRequirement = {
      customRuntime: true,
      badge: "Requires sushi or vLLM (dsv41_loop)",
      summary: "Loops middle layers L24–35 with cross-pass mHC state carry over frozen DeepSeek-V4.1-Flash-1017. Stock llama.cpp, Ollama, and plain vLLM --enable-lora cannot run recurrent looping; use beamivalice/sushi (--loop) on Mac or vLLM >= 0.34.1rc1 + the zero-fork dsv41_loop plugin on CUDA.",
      supported: ["beamivalice/sushi (--loop, Apple Silicon)", "vLLM >= 0.34.1rc1 + dsv41_loop zero-fork plugin (4× 96GB+ CUDA)"],
      unsupported: ["Stock llama.cpp", "Ollama", "LM Studio", "Plain vLLM --enable-lora / PEFT"],
    };
    const tabs: RuntimeTab[] = [
      {
        name: "sushi",
        docs: "https://github.com/jasontitus/dsv41-loop-eval",
        note: "Apple Silicon runner (beamivalice/sushi with STQ-1.75bpw or STQ-2.7bpw packs, macOS 26.2+). Base weights remain frozen.",
        setupLabel: "Install sushi via wsp or Homebrew (Apple Silicon)",
        setup: "wsp runtime install sushi\n# Or directly via Homebrew:\nbrew install beamivalice/tap/sushi",
        prepare,
        command: [
          "sushi --serve \\",
          "  --model ~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw \\",
          `  --port 11434 --ctx-size 36864 --loop ${dir} \\`,
          "  --loop-depth 3 --loopcd-omega 0.3 --loopcd-ref prev",
        ].join("\n"),
      },
      {
        name: "vLLM (dsv41_loop)",
        docs: "https://github.com/jasontitus/dsv41-loop-eval",
        note: "Requires vLLM >= 0.34.1rc1 and the zero-fork dsv41_loop plugin (4× 94GB+ GPUs or 8× H100). Does not use --enable-lora.",
        setupLabel: "Install isolated dsv41_loop vLLM plugin (never mutates system vLLM)",
        setup: "wsp runtime install dsv41-loop\n# Or manual clone: git clone --depth 1 https://github.com/jasontitus/dsv41-loop-eval.git",
        prepare,
        command: [
          `DSV41_LOOP_DIR=${dir} \\`,
          "DSV41_LOOP_DEPTH=3 DSV41_LOOP_CD_OMEGA=0.3 DSV41_LOOP_CD_REF=prev \\",
          `vllm serve ${repo_id} --revision ${revision} \\`,
          "  --tensor-parallel-size 4 --language-model-only \\",
          "  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \\",
          `  --kv-cache-dtype fp8_ds_mla --engram-config '{"cpu_offload":true}' \\`,
          `  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \\`,
          "  --no-swa-bounded-replay --trust-remote-code",
        ].join("\n"),
      },
    ];
    return { download, tabs, requirement };
  }

  // 4. Looped Qwen4-35B-A3B / Looped Qwen3.8-Flash-Next / Looped Qwen3.8-27B
  const vllmWeights = vllmQwen4Weights ?? vllmFlashWeights ?? vllmQwen38Weights;
  const vllmConfig = vllmQwen4Config ?? vllmFlashConfig ?? vllmQwen38Config;
  const primary = sushiWeights
    ?? vllmWeights
    ?? v.files.find(f => f.role === "source" && (f.name.endsWith(".safetensors") || f.name.endsWith(".gguf")));
  const download = primary ? link(primary, "Sidecar weights") : null;
  const tabs: RuntimeTab[] = [];
  const isQwen4 = v.patch.base.model.toLowerCase().includes("qwen4");
  const isFlashNext = v.patch.base.model.toLowerCase().includes("flash-next");
  const isQwen38Dense = !isQwen4 && !isFlashNext && Boolean(vllmQwen38Weights);

  if (sushiWeights && sushiConfig) {
    const dir = `./${v.patch.slug}-${v.label}-sidecar`;
    const prepareLines = [
      `mkdir -p ${dir}`,
      download?.name === sushiWeights.name
        ? `cp ./${sushiWeights.name} ${dir}/`
        : `curl -fL ${quote(sushiWeights.links[0].href)} -o ${dir}/${sushiWeights.name}`,
      ...fetchAndVerify(sushiConfig, `${dir}/${sushiConfig.name}`),
    ];
    if (isFlashNext) {
      tabs.push({
        name: "MLX (loopedqwen-next)",
        docs: "https://github.com/jasontitus/loopedqwen-next",
        note: "Apple Silicon (64 GB+ unified memory) pre-folded BF16 MLX sidecar (T=2 default). Base weights stay 100% frozen; requires jasontitus/loopedqwen-next runtime.",
        setupLabel: "Install jasontitus/loopedqwen-next MLX runtime",
        setup: "git clone --depth 1 https://github.com/jasontitus/loopedqwen-next.git",
        prepare: prepareLines.join("\n"),
        command: `# Launch with jasontitus/loopedqwen-next pointing at verified sidecar ${dir}\n# Or see 1-command Mac installer in https://github.com/jasontitus/loopedqwen-next`,
      });
    } else {
      tabs.push({
        name: "sushi",
        docs: "https://github.com/jasontitus/loopedqwen-next/blob/main/docs/SUSHI_QWEN4_35B.md",
        note: "Apple Silicon runner (sushi v1.9.1+) for Cooler packs (STQ or BF16). Base weights stay 100% frozen; attaches the sidecar at T=3 depth (or pass --loop-depth 2).",
        setupLabel: "Install sushi via wsp or Homebrew (Apple Silicon)",
        setup: "wsp runtime install sushi\n# Or directly via Homebrew:\nbrew install beamivalice/tap/sushi",
        prepare: prepareLines.join("\n"),
        command: `sushi serve --model <path-to-${v.patch.base.model}-cooler-pack> \\\n  --loop ${dir} --loop-depth 3`,
      });
    }
  }

  if (vllmWeights && vllmConfig) {
    const { repo_id, revision } = v.profile.source;
    const arch = isQwen4
      ? "LoopedQwen4MoeForCausalLM"
      : isFlashNext
        ? "LoopedQwen4ExpForCausalLM"
        : "LoopedQwen3_5ForCausalLM";
    const prepareLines: string[] = [];
    if (download?.name !== vllmWeights.name) {
      prepareLines.push(...fetchAndVerify(vllmWeights, `./${vllmWeights.name}`));
    }
    prepareLines.push(...fetchAndVerify(vllmConfig, `./${vllmConfig.name}`));
    const vllmCmd = isQwen4
      ? [
          `VLLM_LOOPED_CKPT="./${vllmWeights.name}" \\`,
          "VLLM_LOOPED_NUM_PASSES=3 \\",
          "VLLM_LOOPED_CD_OMEGA=0.0 \\",
          "VLLM_LOOPED_CD_REF=first \\",
          `vllm serve ${repo_id} --revision ${revision} \\`,
          "  --trust-remote-code \\",
          "  --dtype bfloat16 \\",
          "  --kv-cache-dtype fp8 \\",
          "  --indexer-kv-dtype fp8 \\",
          `  --engram-config '{"cpu_offload": true}' \\`,
          `  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \\`,
          `  --hf-overrides '{"architectures":["${arch}"]}'`,
        ].join("\n")
      : isFlashNext
        ? [
            `VLLM_LOOPED_CKPT="./${vllmWeights.name}" \\`,
            "VLLM_LOOPED_NUM_PASSES=2 \\",
            `vllm serve ${repo_id} --revision ${revision} \\`,
            "  --dtype bfloat16 \\",
            `  --engram-config '{"cpu_offload": true}' \\`,
            `  --hf-overrides '{"architectures":["${arch}"]}'`,
          ].join("\n")
        : [
            `VLLM_LOOPED_CKPT="./${vllmWeights.name}" \\`,
            `vllm serve ${repo_id} --revision ${revision} \\`,
            "  --dtype bfloat16 \\",
            "  --max-model-len 81920 \\",
            `  --hf-overrides '{"architectures":["${arch}"]}'`,
          ].join("\n");
    tabs.push({
      name: "vLLM (looped)",
      docs: isFlashNext ? "https://github.com/jasontitus/loopedqwen-next" : "https://github.com/jasontitus/loopedqwen",
      note: isFlashNext
        ? "Requires vLLM 0.34+ with jasontitus/loopedqwen-next plugin (or alesha-pro/Strata). Does not use --enable-lora."
        : "Requires official vLLM with the zero-fork vllm_looped_qwen38 plugin. Does not use --enable-lora.",
      setupLabel: "Install isolated zero-fork looped-transformer vLLM plugin",
      setup: isFlashNext
        ? 'wsp runtime install loopedqwen-next\n# Or manual pip: pip install "git+https://github.com/jasontitus/loopedqwen-next.git"'
        : 'wsp runtime install vllm-looped-qwen38\n# Or manual pip: pip install "git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38"',
      prepare: prepareLines.join("\n"),
      command: vllmCmd,
    });
  }

  if (isQwen38Dense && vllmQwen38Weights && vllmQwen38Config) {
    tabs.push({
      name: "mlx-serve (Mac)",
      docs: "https://github.com/jasontitus/loopedqwen",
      note: "Apple Silicon zero-fork plugin for mlx-serve v26.11.4+ (supports 8-bit, 4-bit, and 1.76-bit Bonsai). Weightspace Index does not host native .dylib plugins — install the plugin from jasontitus/loopedqwen.",
      setupLabel: "Install mlx-serve and the loopedqwen plugin",
      setup: "brew install ddalcu/mlx-serve/mlx-serve\n# Plugin & setup docs: https://github.com/jasontitus/loopedqwen",
      prepare: fetchAndVerify(vllmQwen38Config, `./${vllmQwen38Config.name}`).join("\n"),
      command: "# Follow https://github.com/jasontitus/loopedqwen to attach ./ckpt_200.safetensors in mlx-serve",
    });
  }

  const requirement: RuntimeRequirement = isQwen4 && sushiWeights
    ? {
        customRuntime: true,
        badge: "Requires sushi or vLLM plugin",
        summary: "0-LoRA pure recurrence looping layers L12–27 (T=3) over frozen Qwen4-35B-A3B. Stock llama.cpp, Ollama, and plain vLLM --enable-lora cannot execute recurrent looping; use beamivalice/sushi (v1.9.1+) on Mac or vLLM + the zero-fork vllm_looped_qwen38 plugin on CUDA.",
        supported: ["beamivalice/sushi v1.9.1+ (--loop, Apple Silicon)", "vLLM 0.19.1rc1+ + vllm_looped_qwen38 zero-fork plugin (CUDA)"],
        unsupported: ["Stock llama.cpp", "Ollama", "LM Studio", "Plain vLLM --enable-lora / PEFT"],
      }
    : isFlashNext && vllmFlashWeights
      ? {
          customRuntime: true,
          badge: "Requires MLX looped / vLLM plugin",
          summary: "Loops middle layers L16–31 (T=2 default) over frozen Qwen3.8-Flash-Next. Stock llama.cpp, Ollama, and plain --enable-lora cannot execute recurrent looping; requires jasontitus/loopedqwen-next (Apple Silicon MLX or vLLM 0.34+ plugin / Strata).",
          supported: ["jasontitus/loopedqwen-next (Apple Silicon MLX)", "vLLM 0.34+ + loopedqwen-next plugin / Strata (CUDA)"],
          unsupported: ["Stock llama.cpp", "Ollama", "LM Studio", "Plain vLLM --enable-lora / PEFT"],
        }
      : isQwen38Dense
        ? {
            customRuntime: true,
            badge: "Requires vLLM or mlx-serve plugin",
            summary: "Loops layers 24–39 with a gated workspace over frozen Qwen3.8-27B. Stock llama.cpp, Ollama, and plain --enable-lora cannot run recurrent looping; use official vLLM + vllm_looped_qwen38 plugin (CUDA) or mlx-serve + loopedqwen plugin (Apple Silicon).",
            supported: ["vLLM 0.34+ + vllm_looped_qwen38 zero-fork plugin (CUDA)", "mlx-serve v26.11.4+ + loopedqwen plugin (Apple Silicon)"],
            unsupported: ["Stock llama.cpp", "Ollama", "LM Studio", "Plain vLLM --enable-lora / PEFT"],
          }
        : {
            customRuntime: true,
            badge: "Requires specialized sidecar runtime",
            summary: "Architectural sidecar modifying forward-graph execution over frozen base weights. Cannot be loaded with stock llama.cpp --lora, Ollama, or plain PEFT.",
            supported: ["Runtime implementing this sidecar's declared format (see Release details)"],
            unsupported: ["Stock llama.cpp --lora", "Ollama", "LM Studio", "Plain PEFT"],
          };

  return { download, tabs, requirement };
}

export function runtimeGuide(v: Version): RuntimeGuide {
  if (v.patch.kind === "sidecar") return sidecarGuide(v);
  const bundle = adapterBundle(v);
  const peft = v.files.find(f => f.name === "adapter_model.safetensors");
  const config = v.files.find(f => f.name === "adapter_config.json");
  const gguf = v.files.find(f => f.name.toLowerCase().endsWith(".gguf"));
  const dir = `./${v.patch.slug}-${v.label}-lora`;
  let download: Download | null = null;
  let prepare = "";
  if (bundle) {
    download = {
      name: bundle.filename, sizeBytes: bundle.bytes.length, label: bundle.gguf ? "PEFT + GGUF" : "PEFT bundle",
      href: href(`adapters/${seg(v.patch.base.address)}/${seg(bundle.filename)}`),
      sha256: createHash("sha256").update(bundle.bytes).digest("hex"),
    };
    prepare = `mkdir -p ${dir}\ntar -xzf ${bundle.filename} -C ${dir}`;
  } else if (peft && config) {
    download = link(peft, "PEFT weights");
    prepare = [`mkdir -p ${dir}`, `cp ./adapter_model.safetensors ${dir}/`,
      `curl -fL ${quote(config.links[0].href)} -o ${dir}/adapter_config.json`].join("\n");
  }
  const hfWeights = v.profile.files.some(f => f.path.endsWith(".safetensors") || f.path.endsWith(".bin"));
  const tabs = prepare && hfWeights ? peftTabs(v, prepare, dir, bundle?.rank) : [];
  if (gguf) {
    download ??= link(gguf, "GGUF adapter");
    const fetch = download.name === gguf.name ? "" : `curl -fL ${quote(gguf.links[0].href)} -o ${gguf.name}`;
    tabs.splice(1, 0, llamaTab(v, fetch, "./" + gguf.name, false));
  } else if (bundle?.gguf) {
    tabs.splice(1, 0, llamaTab(v, prepare, dir + "/adapter.gguf", true));
  } else if (prepare && hfWeights) {
    // A PEFT-only release needs a model-aware conversion before llama.cpp.
    const convert = `python3 llama.cpp/convert_lora_to_gguf.py --base ./base --outtype f32 --outfile ./adapter.gguf ${dir}`;
    const tab = llamaTab(v, prepare + "\n" + convert, "./adapter.gguf", false);
    tab.note = "Prepare the base GGUF and llama.cpp converter below. Then convert the PEFT adapter and start the server.";
    tabs.splice(1, 0, tab);
  }
  const raw = peft ?? v.files.find(f => f.name === "adapter.safetensors" && f.role === "derived");
  if (!download && raw) download = link(raw, "LoRA weights");
  return { download, tabs };
}
