// Each recipe starts in the directory containing the selected download.
import { createHash } from "node:crypto";
import { downloadUrl } from "./catalog.ts";
import { href, seg } from "./config.ts";
import type { FileEntry, Version } from "./types.ts";
import { adapterBundle } from "./runtime-package.ts";

interface Download { href: string; name: string; sizeBytes: number; label: string; sha256: string }
export interface RuntimeTab { name: string; note: string; command: string; docs: string; setup?: string; setupLabel?: string; prepare?: string }
export interface RuntimeGuide { download: Download | null; tabs: RuntimeTab[] }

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

function sidecarGuide(v: Version): RuntimeGuide {
  const sushiWeights = v.files.find(f => f.name === "loop_adapter_mlx.safetensors");
  const sushiConfig = v.files.find(f => f.name === "loop_adapter_mlx.json");
  const vllmWeights = v.files.find(f => f.name === "ckpt_best_alesha_v3.safetensors");
  const vllmConfig = v.files.find(f => f.name === "ckpt_best_alesha_v3.json");
  const primary = sushiWeights
    ?? vllmWeights
    ?? v.files.find(f => f.role === "source" && f.name.endsWith(".safetensors"));
  const download = primary ? link(primary, "Sidecar weights") : null;
  const tabs: RuntimeTab[] = [];

  if (sushiWeights && sushiConfig) {
    const dir = `./${v.patch.slug}-${v.label}-sidecar`;
    const prepareLines = [
      `mkdir -p ${dir}`,
      download?.name === sushiWeights.name
        ? `cp ./${sushiWeights.name} ${dir}/`
        : `curl -fL ${quote(sushiWeights.links[0].href)} -o ${dir}/${sushiWeights.name}`,
      `curl -fL ${quote(sushiConfig.links[0].href)} -o ${dir}/${sushiConfig.name}`,
      `printf '%s  %s\\n' ${quote(sushiConfig.sha256)} ${quote(`${dir}/${sushiConfig.name}`)} | shasum -a 256 -c -`,
    ];
    tabs.push({
      name: "sushi",
      docs: "https://github.com/jasontitus/loopedqwen-next/blob/main/docs/SUSHI_QWEN4_35B.md",
      note: "Apple Silicon runner (sushi v1.9.1+) for Cooler packs (STQ or BF16). Base weights stay 100% frozen; attaches the sidecar at T=3 depth (or pass --loop-depth 2).",
      prepare: prepareLines.join("\n"),
      command: `sushi serve --model <path-to-${v.patch.base.model}-cooler-pack> \\\n  --loop ${dir} --loop-depth 3`,
    });
  }

  if (vllmWeights && vllmConfig) {
    const { repo_id, revision } = v.profile.source;
    const isQwen4 = v.patch.base.model.toLowerCase().includes("qwen4");
    const arch = isQwen4 ? "LoopedQwen4MoeForCausalLM" : "LoopedQwen3_5ForCausalLM";
    const prepareLines: string[] = [];
    if (download?.name !== vllmWeights.name) {
      prepareLines.push(
        `curl -fL ${quote(vllmWeights.links[0].href)} -o ./${vllmWeights.name}`,
        `printf '%s  %s\\n' ${quote(vllmWeights.sha256)} ${quote(`./${vllmWeights.name}`)} | shasum -a 256 -c -`,
      );
    }
    prepareLines.push(
      `curl -fL ${quote(vllmConfig.links[0].href)} -o ./${vllmConfig.name}`,
      `printf '%s  %s\\n' ${quote(vllmConfig.sha256)} ${quote(`./${vllmConfig.name}`)} | shasum -a 256 -c -`,
    );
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
      : [
          `VLLM_LOOPED_CKPT="./${vllmWeights.name}" \\`,
          `vllm serve ${repo_id} --revision ${revision} \\`,
          "  --dtype bfloat16 \\",
          `  --hf-overrides '{"architectures":["${arch}"]}'`,
        ].join("\n");
    tabs.push({
      name: "vLLM (looped)",
      docs: "https://github.com/jasontitus/loopedqwen",
      note: "Requires a vLLM build supporting the base architecture (vllm 0.19.1rc1+ for qwen4_moe) and the zero-fork vllm_looped_qwen38 plugin. Does not use --enable-lora.",
      setupLabel: "Install the zero-fork looped-transformer vLLM plugin",
      setup: 'pip install "git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38"',
      prepare: prepareLines.join("\n"),
      command: vllmCmd,
    });
  }

  return { download, tabs };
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
