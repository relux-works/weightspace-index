//! Local inference engine detection, model-directory discovery (Hugging Face,
//! llama.cpp, Ollama, LM Studio, Strata, DwarfStar/ds4, Weightspace managed),
//! and launch command planning.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::error::ToolError;
use crate::registry::{AppPaths, CatalogPatch, home_dir};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EngineKind {
    LlamaCpp,
    Vllm,
    Transformers,
    Ollama,
    LmStudio,
    MlxLm,
    Strata,
    DwarfStar,
}

impl EngineKind {
    pub const ALL: [Self; 8] = [
        Self::LlamaCpp,
        Self::Vllm,
        Self::Transformers,
        Self::Ollama,
        Self::LmStudio,
        Self::MlxLm,
        Self::Strata,
        Self::DwarfStar,
    ];

    pub fn parse(s: &str) -> Result<Self, ToolError> {
        match s.to_ascii_lowercase().as_str() {
            "llama.cpp" | "llamacpp" | "llama" | "llama-cpp" | "llama-server" => Ok(Self::LlamaCpp),
            "vllm" => Ok(Self::Vllm),
            "transformers" | "peft" | "hf" | "huggingface" => Ok(Self::Transformers),
            "ollama" => Ok(Self::Ollama),
            "lm-studio" | "lmstudio" | "lms" => Ok(Self::LmStudio),
            "mlx" | "mlx-lm" | "mlx_lm" => Ok(Self::MlxLm),
            "strata" | "strata-server" | "strata-engine" => Ok(Self::Strata),
            "ds4" | "dwarfstar" | "dwarf-star" => Ok(Self::DwarfStar),
            _ => Err(ToolError::InvalidArgument {
                detail: format!(
                    "unknown engine {s:?}; expected llama.cpp, vllm, transformers, ollama, lm-studio, mlx-lm, strata, or ds4"
                ),
            }),
        }
    }

    pub fn id(&self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Vllm => "vllm",
            Self::Transformers => "transformers",
            Self::Ollama => "ollama",
            Self::LmStudio => "lm-studio",
            Self::MlxLm => "mlx-lm",
            Self::Strata => "strata",
            Self::DwarfStar => "ds4",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Vllm => "vLLM",
            Self::Transformers => "Transformers / PEFT",
            Self::Ollama => "Ollama",
            Self::LmStudio => "LM Studio",
            Self::MlxLm => "MLX-LM",
            Self::Strata => "Strata",
            Self::DwarfStar => "DwarfStar (ds4)",
        }
    }

    pub fn prefers_gguf(&self) -> bool {
        matches!(
            self,
            Self::LlamaCpp | Self::Ollama | Self::LmStudio | Self::Strata | Self::DwarfStar
        )
    }

    pub fn candidate_binaries(&self) -> &'static [&'static str] {
        match self {
            Self::LlamaCpp => &["llama-server", "llama-cli"],
            Self::Vllm => &["vllm"],
            Self::Transformers => &["python3", "python"],
            Self::Ollama => &["ollama"],
            Self::LmStudio => &["lms"],
            Self::MlxLm => &["mlx_lm.server", "mlx_lm.generate"],
            Self::Strata => &["strata-server", "strata-engine", "strata"],
            Self::DwarfStar => &["ds4-server", "ds4", "ds4-agent"],
        }
    }

    pub fn install_hint(&self) -> &'static str {
        match self {
            Self::LlamaCpp => {
                "macOS/Linux: brew install llama.cpp  (or build from https://github.com/ggml-org/llama.cpp)"
            }
            Self::Vllm => "pip install vllm  (CUDA/ROCm/Metal build: https://docs.vllm.ai/)",
            Self::Transformers => "pip install transformers peft safetensors torch",
            Self::Ollama => "https://ollama.com/download  (macOS: brew install ollama)",
            Self::LmStudio => "https://lmstudio.ai/  (then run `lms bootstrap` for CLI)",
            Self::MlxLm => "Apple Silicon: pip install mlx-lm",
            Self::Strata => "Build from source: https://github.com/Niko1221/Strata",
            Self::DwarfStar => "Build from source: https://github.com/antirez/ds4",
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            Self::LlamaCpp => "GGUF inference + native `--lora <file.gguf>` runtime stacking",
            Self::Vllm => "Production server for safetensors bases + `--enable-lora` PEFT adapters",
            Self::Transformers => {
                "Python `AutoModelForCausalLM` + `PeftModel` or baked replacements"
            }
            Self::Ollama => "Local GGUF runner using `Modelfile` (`FROM` + `ADAPTER`)",
            Self::LmStudio => "Desktop & CLI (`lms`) runner for local GGUF and MLX weights",
            Self::MlxLm => "Apple Silicon native MLX runner with `--adapter-path`",
            Self::Strata => "C++ local inference server for GGUF & Strata SQ quantized packs",
            Self::DwarfStar => "Minimal C Metal/CUDA/ROCm runner (`ds4-server -m <model.gguf>`)",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct EngineStatus {
    pub kind: EngineKind,
    pub id: &'static str,
    pub label: &'static str,
    pub installed: bool,
    pub binary_path: Option<PathBuf>,
    pub install_hint: &'static str,
    pub description: &'static str,
}

pub fn detect_engines() -> Vec<EngineStatus> {
    EngineKind::ALL
        .iter()
        .map(|&kind| {
            let found = kind
                .candidate_binaries()
                .iter()
                .find_map(|bin| find_in_path(bin));
            EngineStatus {
                kind,
                id: kind.id(),
                label: kind.label(),
                installed: found.is_some(),
                binary_path: found,
                install_hint: kind.install_hint(),
                description: kind.description(),
            }
        })
        .collect()
}

pub fn detect_engine(kind: EngineKind) -> EngineStatus {
    let found = kind
        .candidate_binaries()
        .iter()
        .find_map(|bin| find_in_path(bin));
    EngineStatus {
        kind,
        id: kind.id(),
        label: kind.label(),
        installed: found.is_some(),
        binary_path: found,
        install_hint: kind.install_hint(),
        description: kind.description(),
    }
}

pub fn find_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if is_executable(&candidate) {
            return Some(candidate);
        }
        #[cfg(windows)]
        {
            for ext in [".exe", ".cmd", ".bat"] {
                let c = dir.join(format!("{binary}{ext}"));
                if c.is_file() {
                    return Some(c);
                }
            }
        }
    }
    None
}

fn is_executable(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && (meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

/// Source directory kind for a discovered local base model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelSourceKind {
    HuggingFace,
    LlamaCpp,
    Ollama,
    LmStudio,
    Strata,
    DwarfStar,
    Weightspace,
}

impl ModelSourceKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::HuggingFace => "hf-cache",
            Self::LlamaCpp => "llama.cpp",
            Self::Ollama => "ollama",
            Self::LmStudio => "lm-studio",
            Self::Strata => "strata",
            Self::DwarfStar => "ds4",
            Self::Weightspace => "weightspace",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelWeightFormat {
    Safetensors,
    Gguf,
    OllamaManifest,
    Unknown,
}

#[derive(Clone, Debug, Serialize)]
pub struct LocalModel {
    /// Best-effort canonical repo ID (e.g. `Qwen/Qwen3.8-27B`) or filename stem.
    pub model_id: String,
    pub source: ModelSourceKind,
    pub format: ModelWeightFormat,
    /// Path to model directory (HF/safetensors) or concrete `.gguf` file.
    pub path: PathBuf,
    pub revision: Option<String>,
    pub has_single_safetensors: bool,
}

/// Search roots for local model discovery (injectable in tests).
#[derive(Clone, Debug, Default)]
pub struct DiscoveryRoots {
    pub hf_hub_dirs: Vec<PathBuf>,
    pub llama_cpp_dirs: Vec<PathBuf>,
    pub ollama_dirs: Vec<PathBuf>,
    pub lm_studio_dirs: Vec<PathBuf>,
    pub strata_dirs: Vec<PathBuf>,
    pub ds4_dirs: Vec<PathBuf>,
    pub weightspace_bases_dir: Option<PathBuf>,
}

impl DiscoveryRoots {
    pub fn from_env(paths: &AppPaths) -> Self {
        let home = home_dir();

        let mut hf_hub_dirs = Vec::new();
        if let Some(p) = env::var_os("HUGGINGFACE_HUB_CACHE") {
            hf_hub_dirs.push(PathBuf::from(p));
        }
        if let Some(p) = env::var_os("HF_HOME") {
            hf_hub_dirs.push(PathBuf::from(p).join("hub"));
        }
        hf_hub_dirs.push(home.join(".cache").join("huggingface").join("hub"));

        let mut llama_cpp_dirs = Vec::new();
        if let Some(p) = env::var_os("LLAMA_CACHE") {
            llama_cpp_dirs.push(PathBuf::from(p));
        }
        llama_cpp_dirs.push(home.join("Library").join("Caches").join("llama.cpp"));
        llama_cpp_dirs.push(home.join(".cache").join("llama.cpp"));

        let mut ollama_dirs = Vec::new();
        if let Some(p) = env::var_os("OLLAMA_MODELS") {
            ollama_dirs.push(PathBuf::from(p));
        }
        ollama_dirs.push(home.join(".ollama").join("models"));

        let lm_studio_dirs = vec![
            home.join(".cache").join("lm-studio").join("models"),
            home.join(".lmstudio").join("models"),
        ];

        let strata_dirs = vec![
            home.join("Strata").join("models"),
            home.join("Strata"),
            home.join(".local").join("share").join("strata"),
            home.join("Library")
                .join("Application Support")
                .join("Strata"),
        ];

        let mut ds4_dirs = vec![home.join("ds4"), home.join("Developer").join("ds4")];
        if let Ok(cwd) = env::current_dir() {
            ds4_dirs.push(cwd);
        }

        Self {
            hf_hub_dirs: dedup_paths(hf_hub_dirs),
            llama_cpp_dirs: dedup_paths(llama_cpp_dirs),
            ollama_dirs: dedup_paths(ollama_dirs),
            lm_studio_dirs: dedup_paths(lm_studio_dirs),
            strata_dirs: dedup_paths(strata_dirs),
            ds4_dirs: dedup_paths(ds4_dirs),
            weightspace_bases_dir: Some(paths.bases_dir()),
        }
    }
}

fn dedup_paths(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for p in paths {
        if seen.insert(p.clone()) {
            out.push(p);
        }
    }
    out
}

pub fn discover_local_models(roots: &DiscoveryRoots) -> Vec<LocalModel> {
    let mut found = Vec::new();
    let mut seen_paths = BTreeSet::new();

    for dir in &roots.hf_hub_dirs {
        scan_hf_hub(dir, &mut found, &mut seen_paths);
    }
    if let Some(ws_dir) = &roots.weightspace_bases_dir {
        scan_weightspace_bases(ws_dir, &mut found, &mut seen_paths);
    }
    for dir in &roots.lm_studio_dirs {
        scan_lm_studio(dir, &mut found, &mut seen_paths);
    }
    for dir in &roots.llama_cpp_dirs {
        scan_gguf_dir(
            dir,
            ModelSourceKind::LlamaCpp,
            2,
            &mut found,
            &mut seen_paths,
        );
    }
    for dir in &roots.strata_dirs {
        scan_gguf_dir(dir, ModelSourceKind::Strata, 2, &mut found, &mut seen_paths);
    }
    for dir in &roots.ds4_dirs {
        scan_gguf_dir(
            dir,
            ModelSourceKind::DwarfStar,
            1,
            &mut found,
            &mut seen_paths,
        );
    }
    for dir in &roots.ollama_dirs {
        scan_ollama(dir, &mut found, &mut seen_paths);
    }

    found.sort_by(|a, b| {
        a.model_id
            .cmp(&b.model_id)
            .then_with(|| a.path.cmp(&b.path))
    });
    found
}

fn scan_hf_hub(hub_dir: &Path, out: &mut Vec<LocalModel>, seen: &mut BTreeSet<PathBuf>) {
    let Ok(entries) = fs::read_dir(hub_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix("models--") else {
            continue;
        };
        let parts: Vec<&str> = rest.split("--").collect();
        if parts.len() < 2 {
            continue;
        }
        let repo_id = format!("{}/{}", parts[0], parts[1..].join("--"));
        let snapshots_dir = entry.path().join("snapshots");
        let Ok(snaps) = fs::read_dir(&snapshots_dir) else {
            continue;
        };
        let mut snap_entries: Vec<PathBuf> = snaps
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        snap_entries.sort();
        for snap in snap_entries {
            if !seen.insert(snap.clone()) {
                continue;
            }
            let (format, single_st) = inspect_model_dir(&snap);
            if format == ModelWeightFormat::Unknown {
                continue;
            }
            let revision = snap.file_name().map(|n| n.to_string_lossy().into_owned());
            out.push(LocalModel {
                model_id: repo_id.clone(),
                source: ModelSourceKind::HuggingFace,
                format,
                path: snap,
                revision,
                has_single_safetensors: single_st,
            });
        }
    }
}

fn scan_weightspace_bases(
    bases_dir: &Path,
    out: &mut Vec<LocalModel>,
    seen: &mut BTreeSet<PathBuf>,
) {
    let Ok(orgs) = fs::read_dir(bases_dir) else {
        return;
    };
    for org in orgs.flatten() {
        if !org.path().is_dir() {
            continue;
        }
        let org_name = org.file_name().to_string_lossy().into_owned();
        let Ok(models) = fs::read_dir(org.path()) else {
            continue;
        };
        for model in models.flatten() {
            if !model.path().is_dir() {
                continue;
            }
            let model_name = model.file_name().to_string_lossy().into_owned();
            let repo_id = format!("{org_name}/{model_name}");
            let Ok(profiles) = fs::read_dir(model.path()) else {
                continue;
            };
            for prof in profiles.flatten() {
                let p = prof.path();
                if !p.is_dir() || !seen.insert(p.clone()) {
                    continue;
                }
                let (format, single_st) = inspect_model_dir(&p);
                if format == ModelWeightFormat::Unknown {
                    continue;
                }
                out.push(LocalModel {
                    model_id: repo_id.clone(),
                    source: ModelSourceKind::Weightspace,
                    format,
                    path: p,
                    revision: prof.file_name().to_str().map(str::to_owned),
                    has_single_safetensors: single_st,
                });
            }
        }
    }
}

fn scan_lm_studio(root: &Path, out: &mut Vec<LocalModel>, seen: &mut BTreeSet<PathBuf>) {
    let Ok(orgs) = fs::read_dir(root) else {
        return;
    };
    for org in orgs.flatten() {
        if !org.path().is_dir() {
            continue;
        }
        let org_name = org.file_name().to_string_lossy().into_owned();
        let Ok(repos) = fs::read_dir(org.path()) else {
            continue;
        };
        for repo in repos.flatten() {
            let repo_path = repo.path();
            if !repo_path.is_dir() {
                continue;
            }
            let repo_name = repo.file_name().to_string_lossy().into_owned();
            let repo_id = format!("{org_name}/{repo_name}");
            let Ok(files) = fs::read_dir(&repo_path) else {
                continue;
            };
            let mut found_gguf = false;
            for f in files.flatten() {
                let fp = f.path();
                if fp.is_file()
                    && fp
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                    && seen.insert(fp.clone())
                {
                    found_gguf = true;
                    out.push(LocalModel {
                        model_id: repo_id.clone(),
                        source: ModelSourceKind::LmStudio,
                        format: ModelWeightFormat::Gguf,
                        path: fp,
                        revision: None,
                        has_single_safetensors: false,
                    });
                }
            }
            if !found_gguf && seen.insert(repo_path.clone()) {
                let (format, single_st) = inspect_model_dir(&repo_path);
                if format != ModelWeightFormat::Unknown {
                    out.push(LocalModel {
                        model_id: repo_id,
                        source: ModelSourceKind::LmStudio,
                        format,
                        path: repo_path,
                        revision: None,
                        has_single_safetensors: single_st,
                    });
                }
            }
        }
    }
}

fn scan_gguf_dir(
    root: &Path,
    source: ModelSourceKind,
    max_depth: usize,
    out: &mut Vec<LocalModel>,
    seen: &mut BTreeSet<PathBuf>,
) {
    if !root.is_dir() {
        return;
    }
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if depth < max_depth {
                    stack.push((p, depth + 1));
                }
            } else if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && seen.insert(p.clone())
            {
                let stem = p
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "model".to_owned());
                out.push(LocalModel {
                    model_id: stem,
                    source,
                    format: ModelWeightFormat::Gguf,
                    path: p,
                    revision: None,
                    has_single_safetensors: false,
                });
            }
        }
    }
}

fn scan_ollama(models_dir: &Path, out: &mut Vec<LocalModel>, seen: &mut BTreeSet<PathBuf>) {
    let manifests = models_dir.join("manifests").join("registry.ollama.ai");
    if !manifests.is_dir() {
        return;
    }
    let Ok(namespaces) = fs::read_dir(&manifests) else {
        return;
    };
    for ns in namespaces.flatten() {
        if !ns.path().is_dir() {
            continue;
        }
        let ns_name = ns.file_name().to_string_lossy().into_owned();
        let Ok(models) = fs::read_dir(ns.path()) else {
            continue;
        };
        for model in models.flatten() {
            if !model.path().is_dir() {
                continue;
            }
            let model_name = model.file_name().to_string_lossy().into_owned();
            let Ok(tags) = fs::read_dir(model.path()) else {
                continue;
            };
            for tag in tags.flatten() {
                let tp = tag.path();
                if tp.is_file() && seen.insert(tp.clone()) {
                    let tag_name = tag.file_name().to_string_lossy().into_owned();
                    let id = if ns_name == "library" {
                        format!("{model_name}:{tag_name}")
                    } else {
                        format!("{ns_name}/{model_name}:{tag_name}")
                    };
                    out.push(LocalModel {
                        model_id: id,
                        source: ModelSourceKind::Ollama,
                        format: ModelWeightFormat::OllamaManifest,
                        path: tp,
                        revision: Some(tag_name),
                        has_single_safetensors: false,
                    });
                }
            }
        }
    }
}

fn inspect_model_dir(dir: &Path) -> (ModelWeightFormat, bool) {
    let Ok(entries) = fs::read_dir(dir) else {
        return (ModelWeightFormat::Unknown, false);
    };
    let mut st_count = 0usize;
    let mut has_gguf = false;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".safetensors") {
            st_count += 1;
        } else if name.ends_with(".gguf") {
            has_gguf = true;
        }
    }
    if st_count > 0 {
        (ModelWeightFormat::Safetensors, st_count == 1)
    } else if has_gguf {
        (ModelWeightFormat::Gguf, false)
    } else {
        (ModelWeightFormat::Unknown, false)
    }
}

/// Checks whether a discovered local model corresponds to a catalog base ID
/// (e.g., `Qwen/Qwen3.8-27B` matches HF snapshot `Qwen/Qwen3.8-27B`, LM Studio
/// `Qwen/Qwen3.8-27B-GGUF`, or GGUF filename `Qwen3.8-27B-Q4_K_M.gguf`).
pub fn matches_base(local: &LocalModel, base_id: &str) -> bool {
    let local_norm = normalize_name(&local.model_id);
    let base_norm = normalize_name(base_id);
    if local_norm == base_norm {
        return true;
    }
    let short_base = base_id
        .split_once('/')
        .map(|(_, m)| normalize_name(m))
        .unwrap_or(base_norm);
    // Avoid trivial false positives on very short strings.
    short_base.len() >= 5 && local_norm.contains(&short_base)
}

fn normalize_name(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Finds the best local base model for a catalog base ID, preferring the
/// format native to `engine`.
pub fn best_local_base<'a>(
    locals: &'a [LocalModel],
    base_id: &str,
    engine: EngineKind,
) -> Option<&'a LocalModel> {
    let mut candidates: Vec<&LocalModel> =
        locals.iter().filter(|m| matches_base(m, base_id)).collect();
    if candidates.is_empty() {
        return None;
    }
    candidates.sort_by_key(|m| {
        let format_score = match (engine.prefers_gguf(), m.format) {
            (true, ModelWeightFormat::Gguf) => 0,
            (true, ModelWeightFormat::OllamaManifest) if engine == EngineKind::Ollama => 0,
            (false, ModelWeightFormat::Safetensors) => 0,
            _ => 1,
        };
        let exact_score = if m.model_id.eq_ignore_ascii_case(base_id) {
            0
        } else {
            1
        };
        (format_score, exact_score)
    });
    Some(candidates[0])
}

/// Planned launch command and absolute artifact paths after preparing a patch.
#[derive(Clone, Debug, Serialize)]
pub struct LaunchPlan {
    pub engine: EngineKind,
    pub engine_installed: bool,
    pub install_hint: String,
    pub executable: Option<PathBuf>,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub display_command: String,
    pub base_path: Option<PathBuf>,
    pub patched_model_path: Option<PathBuf>,
    pub adapter_path: Option<PathBuf>,
    pub requires_custom_runtime: bool,
    pub managed_runtime_id: Option<String>,
    pub runtime_warning: Option<String>,
    pub notes: Vec<String>,
}

pub fn plan_launch(
    engine: EngineKind,
    patch: &CatalogPatch,
    base_path: Option<&Path>,
    patched_model_path: Option<&Path>,
    adapter_path: Option<&Path>,
) -> LaunchPlan {
    let paths = AppPaths::resolve();
    plan_launch_with_paths(
        engine,
        patch,
        base_path,
        patched_model_path,
        adapter_path,
        &paths,
    )
}

pub fn plan_launch_with_paths(
    engine: EngineKind,
    patch: &CatalogPatch,
    base_path: Option<&Path>,
    patched_model_path: Option<&Path>,
    adapter_path: Option<&Path>,
    paths: &AppPaths,
) -> LaunchPlan {
    let status = detect_engine(engine);
    let mut notes = Vec::new();
    let base_str = base_path
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| format!("<path-to-{}>", patch.base));
    let patched_str = patched_model_path.map(|p| p.display().to_string());
    let adapter_str = adapter_path.map(|p| p.display().to_string());

    if patch.kind == "sidecar" {
        let sidecar_dir = adapter_path
            .and_then(|p| if p.is_file() { p.parent() } else { Some(p) })
            .map(|p| p.display().to_string())
            .or_else(|| adapter_str.clone())
            .unwrap_or_else(|| "<sidecar-dir>".to_owned());
        let warning = patch
            .runtime_requirement()
            .unwrap_or("Requires a specialized sidecar runtime — NOT stock llama.cpp / Ollama / plain PEFT")
            .to_owned();

        let memt_gguf = patch
            .files
            .iter()
            .find(|f| f.name == "memt.gguf" || f.name.starts_with("memt-qwen4-"));
        let has_dsv41_loop = patch.files.iter().any(|f| f.name == "entry.safetensors")
            && patch.files.iter().any(|f| f.name == "loop.json");
        let has_sushi_mlx = patch
            .files
            .iter()
            .any(|f| f.name == "loop_adapter_mlx.safetensors");
        let vllm_ckpt = patch.files.iter().find(|f| {
            matches!(
                f.name.as_str(),
                "ckpt_best_alesha_v3.safetensors"
                    | "ckpt_200.safetensors"
                    | "ckpt_final.safetensors"
            )
        });

        let managed_spec = crate::runtimes::runtime_for_patch(patch, engine == EngineKind::Vllm);
        let managed_status =
            managed_spec.map(|s| crate::runtimes::detect_managed_runtime(s, paths));
        let managed_runtime_id = managed_spec.map(|s| s.id.to_owned());

        notes.push(format!("WARNING: {warning}"));
        notes.push(format!(
            "Base weights stay 100% frozen. Verified sidecar files are at: {sidecar_dir}"
        ));

        let (executable, args, env, display_command, install_hint) = if let Some(mg) = memt_gguf {
            let is_qwen4 = mg.name.starts_with("memt-qwen4-");
            let gguf_path = format!("{sidecar_dir}/{}", mg.name);
            let a = vec![
                "-m".into(),
                base_str.clone(),
                "--memt".into(),
                gguf_path,
                "--memt-state-file".into(),
                "state.gguf".into(),
                "-ngl".into(),
                "99".into(),
                "-c".into(),
                "4096".into(),
                "--port".into(),
                "8080".into(),
            ];
            let exe = managed_status.as_ref().and_then(|s| s.binary_path.clone());
            let bin_label = if is_qwen4 {
                "llama-server-qwen4-memt"
            } else {
                "llama-server-memt"
            };
            let hint = if is_qwen4 {
                notes.push(
                    "Linux x86_64 + NVIDIA GPU only (not macOS/Windows/AMD). Download llama.cpp-qwen4-memt-linux-x64-cuda12.9.zip from https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b."
                        .into(),
                );
                "https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b (llama.cpp-qwen4-memt Linux CUDA build)".to_owned()
            } else if let Some(ref p) = exe {
                notes.push(format!(
                    "Using isolated llama-server-memt ({}) — stock llama-server is untouched. Open http://127.0.0.1:8080/memt after launch.",
                    p.display()
                ));
                managed_status
                    .as_ref()
                    .map(|s| s.recommended_command.clone())
                    .unwrap_or_else(|| "wsp runtime install llama-cpp-memt".to_owned())
            } else {
                notes.push(
                    "Install isolated fork (never overwrites stock llama-server): `wsp runtime install llama-cpp-memt` or `brew install relux-works/tap/llama-cpp-memt`, then open http://127.0.0.1:8080/memt."
                        .into(),
                );
                managed_status
                    .as_ref()
                    .map(|s| s.recommended_command.clone())
                    .unwrap_or_else(|| {
                        "wsp runtime install llama-cpp-memt  (or: brew install relux-works/tap/llama-cpp-memt)"
                            .to_owned()
                    })
            };
            // Never auto-exec stock llama-server: only run the dedicated isolated MemT binary.
            (exe, a.clone(), Vec::new(), format_cmd(bin_label, &a), hint)
        } else if has_dsv41_loop {
            if engine == EngineKind::Vllm {
                let a = vec![
                    "serve".into(),
                    base_str.clone(),
                    "--tensor-parallel-size".into(),
                    "4".into(),
                    "--language-model-only".into(),
                    "--trust-remote-code".into(),
                ];
                let env_vars = vec![
                    ("DSV41_LOOP_DIR".into(), sidecar_dir.clone()),
                    ("DSV41_LOOP_DEPTH".into(), "3".into()),
                    ("DSV41_LOOP_CD_OMEGA".into(), "0.3".into()),
                    ("DSV41_LOOP_CD_REF".into(), "prev".into()),
                ];
                let exe = managed_status.as_ref().and_then(|s| s.binary_path.clone());
                let bin_label = if exe.is_some() {
                    "vllm-dsv41-loop"
                } else {
                    "vllm"
                };
                if let Some(ref p) = exe {
                    notes.push(format!(
                        "Using isolated vLLM plugin wrapper ({}) — stock system vLLM is untouched.",
                        p.display()
                    ));
                } else {
                    notes.push(
                        "Requires vLLM >= 0.34.1rc1 + isolated dsv41_loop plugin (`wsp runtime install dsv41-loop`); place core/ and coda/ subdirs under DSV41_LOOP_DIR."
                            .into(),
                    );
                }
                let cmd = format!(
                    "DSV41_LOOP_DIR={sidecar_dir:?} DSV41_LOOP_DEPTH=3 DSV41_LOOP_CD_OMEGA=0.3 DSV41_LOOP_CD_REF=prev {}",
                    format_cmd(bin_label, &a)
                );
                let hint = managed_status
                    .as_ref()
                    .map(|s| s.recommended_command.clone())
                    .unwrap_or_else(|| "wsp runtime install dsv41-loop".to_owned());
                (exe, a, env_vars, cmd, hint)
            } else {
                let a = vec![
                    "--serve".into(),
                    "--model".into(),
                    base_str.clone(),
                    "--loop".into(),
                    sidecar_dir.clone(),
                    "--loop-depth".into(),
                    "3".into(),
                    "--loopcd-omega".into(),
                    "0.3".into(),
                    "--loopcd-ref".into(),
                    "prev".into(),
                ];
                let exe = managed_status.as_ref().and_then(|s| s.binary_path.clone());
                notes.push(
                    "Apple Silicon: beamivalice/sushi (with core/ and coda/ subdirs under --loop dir). Install with `wsp runtime install sushi` or `brew install beamivalice/tap/sushi`."
                        .into(),
                );
                let cmd = format_cmd("sushi", &a);
                let hint = managed_status
                    .as_ref()
                    .map(|s| s.recommended_command.clone())
                    .unwrap_or_else(|| {
                        "wsp runtime install sushi  (or: brew install beamivalice/tap/sushi)"
                            .to_owned()
                    });
                (exe, a, Vec::new(), cmd, hint)
            }
        } else if engine == EngineKind::Vllm
            && let Some(ckpt) = vllm_ckpt
        {
            let ckpt_ref = format!("{sidecar_dir}/{}", ckpt.name);
            let is_qwen4 = patch.base.to_ascii_lowercase().contains("qwen4");
            let is_flash_next = patch.base.to_ascii_lowercase().contains("flash-next");
            let arch = if is_qwen4 {
                "LoopedQwen4MoeForCausalLM"
            } else if is_flash_next {
                "LoopedQwen4ExpForCausalLM"
            } else {
                "LoopedQwen3_5ForCausalLM"
            };
            let a = vec![
                "serve".into(),
                base_str.clone(),
                "--dtype".into(),
                "bfloat16".into(),
                "--hf-overrides".into(),
                format!("{{\"architectures\":[\"{arch}\"]}}"),
            ];
            let passes = if is_flash_next { "2" } else { "3" };
            let env_vars = vec![
                ("VLLM_LOOPED_CKPT".into(), ckpt_ref.clone()),
                ("VLLM_LOOPED_NUM_PASSES".into(), passes.into()),
            ];
            let exe = managed_status.as_ref().and_then(|s| s.binary_path.clone());
            let rt_id = managed_spec.map(|s| s.id).unwrap_or(if is_flash_next {
                "loopedqwen-next"
            } else {
                "vllm-looped-qwen38"
            });
            let bin_label = if exe.is_some() {
                managed_spec.map(|s| s.binary_name).unwrap_or("vllm")
            } else {
                "vllm"
            };
            if let Some(ref p) = exe {
                notes.push(format!(
                    "Using isolated vLLM plugin wrapper ({}) — stock system vLLM is untouched. Does NOT use --enable-lora.",
                    p.display()
                ));
            } else {
                notes.push(format!(
                    "Install isolated zero-fork vLLM plugin: `wsp runtime install {rt_id}` (never touches system Python/vLLM). Does NOT use --enable-lora."
                ));
            }
            let cmd = format!(
                "VLLM_LOOPED_CKPT={ckpt_ref:?} VLLM_LOOPED_NUM_PASSES={passes} {}",
                format_cmd(bin_label, &a)
            );
            let hint = managed_status
                .as_ref()
                .map(|s| s.recommended_command.clone())
                .unwrap_or_else(|| format!("wsp runtime install {rt_id}"));
            (exe, a, env_vars, cmd, hint)
        } else if has_sushi_mlx {
            let is_flash_next = patch.base.to_ascii_lowercase().contains("flash-next");
            if is_flash_next {
                let ckpt_ref = format!("{sidecar_dir}/ckpt_final.safetensors");
                let a = vec![
                    "serve".into(),
                    base_str.clone(),
                    "--dtype".into(),
                    "bfloat16".into(),
                    "--hf-overrides".into(),
                    "{\"architectures\":[\"LoopedQwen4ExpForCausalLM\"]}".into(),
                ];
                let env_vars = vec![
                    ("VLLM_LOOPED_CKPT".into(), ckpt_ref.clone()),
                    ("VLLM_LOOPED_NUM_PASSES".into(), "2".into()),
                ];
                let exe = managed_status.as_ref().and_then(|s| s.binary_path.clone());
                notes.push(
                    "Apple Silicon / CUDA: install isolated runtime with `wsp runtime install loopedqwen-next` (or Strata) for Looped-Qwen3.8-Flash-Next."
                        .into(),
                );
                let cmd = format!(
                    "VLLM_LOOPED_CKPT={ckpt_ref:?} VLLM_LOOPED_NUM_PASSES=2 {}",
                    format_cmd(
                        if exe.is_some() {
                            "vllm-looped-next"
                        } else {
                            "vllm"
                        },
                        &a
                    )
                );
                let hint = managed_status
                    .as_ref()
                    .map(|s| s.recommended_command.clone())
                    .unwrap_or_else(|| "wsp runtime install loopedqwen-next".to_owned());
                (exe, a, env_vars, cmd, hint)
            } else {
                let a = vec![
                    "serve".into(),
                    "--model".into(),
                    base_str.clone(),
                    "--loop".into(),
                    sidecar_dir.clone(),
                    "--loop-depth".into(),
                    "3".into(),
                ];
                let exe = managed_status.as_ref().and_then(|s| s.binary_path.clone());
                notes.push(format!(
                    "Apple Silicon (sushi v1.9.1+): `wsp runtime install sushi` (or `brew install beamivalice/tap/sushi`), then run with --loop {sidecar_dir} --loop-depth 3"
                ));
                let cmd = format_cmd("sushi", &a);
                let hint = managed_status
                    .as_ref()
                    .map(|s| s.recommended_command.clone())
                    .unwrap_or_else(|| {
                        "wsp runtime install sushi  (or: brew install beamivalice/tap/sushi)"
                            .to_owned()
                    });
                (exe, a, Vec::new(), cmd, hint)
            }
        } else if let Some(ckpt) = vllm_ckpt {
            let ckpt_ref = format!("{sidecar_dir}/{}", ckpt.name);
            let a = vec![
                "serve".into(),
                base_str.clone(),
                "--dtype".into(),
                "bfloat16".into(),
                "--hf-overrides".into(),
                "{\"architectures\":[\"LoopedQwen3_5ForCausalLM\"]}".into(),
            ];
            let env_vars = vec![
                ("VLLM_LOOPED_CKPT".into(), ckpt_ref.clone()),
                ("VLLM_LOOPED_NUM_PASSES".into(), "3".into()),
            ];
            let exe = managed_status.as_ref().and_then(|s| s.binary_path.clone());
            notes.push(
                "Runs on CUDA via isolated zero-fork vLLM plugin (`wsp runtime install vllm-looped-qwen38`) or on Apple Silicon via `mlx-serve` plugin: https://github.com/jasontitus/loopedqwen"
                    .into(),
            );
            let cmd = format!(
                "VLLM_LOOPED_CKPT={ckpt_ref:?} VLLM_LOOPED_NUM_PASSES=3 {}",
                format_cmd(
                    if exe.is_some() {
                        "vllm-looped-qwen38"
                    } else {
                        "vllm"
                    },
                    &a
                )
            );
            let hint = managed_status
                .as_ref()
                .map(|s| s.recommended_command.clone())
                .unwrap_or_else(|| "wsp runtime install vllm-looped-qwen38".to_owned());
            (exe, a, env_vars, cmd, hint)
        } else {
            let cmd = format!("# Load sidecar files from {sidecar_dir} with a compatible runtime");
            (
                None,
                Vec::new(),
                Vec::new(),
                cmd,
                engine.install_hint().to_owned(),
            )
        };

        return LaunchPlan {
            engine,
            engine_installed: executable.is_some(),
            install_hint,
            executable,
            args,
            env,
            display_command,
            base_path: base_path.map(Path::to_path_buf),
            patched_model_path: patched_model_path.map(Path::to_path_buf),
            adapter_path: adapter_path.map(Path::to_path_buf),
            requires_custom_runtime: true,
            managed_runtime_id,
            runtime_warning: Some(warning),
            notes,
        };
    }

    if !status.installed {
        notes.push(format!(
            "{} was not found in PATH. Install it via: {}",
            engine.label(),
            engine.install_hint()
        ));
    }

    let (executable, args, display_command) = match engine {
        EngineKind::LlamaCpp => {
            let exe = status
                .binary_path
                .clone()
                .or_else(|| Some(PathBuf::from("llama-server")));
            let mut a = vec!["-m".into()];
            if let Some(ref pm) = patched_str {
                a.push(pm.clone());
                notes.push("Using baked replacement model.".into());
            } else {
                a.push(base_str.clone());
            }
            if let Some(ref ad) = adapter_str {
                if ad.to_ascii_lowercase().ends_with(".gguf") {
                    a.push("--lora".into());
                    a.push(ad.clone());
                } else {
                    notes.push(format!(
                        "Downloaded adapter ({ad}) is safetensors/PEFT; llama.cpp requires a GGUF LoRA (`convert_lora_to_gguf.py`)."
                    ));
                }
            }
            a.extend(["--port".into(), "8080".into(), "-ngl".into(), "99".into()]);
            let cmd = format_cmd("llama-server", &a);
            (exe, a, cmd)
        }
        EngineKind::Vllm => {
            let exe = status
                .binary_path
                .clone()
                .or_else(|| Some(PathBuf::from("vllm")));
            let mut a = vec!["serve".into()];
            if let Some(ref pm) = patched_str {
                a.push(pm.clone());
            } else {
                a.push(base_str.clone());
                if let Some(ref ad) = adapter_str {
                    let ad_dir = adapter_path
                        .and_then(|p| if p.is_file() { p.parent() } else { Some(p) })
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| ad.clone());
                    a.push("--enable-lora".into());
                    a.push("--lora-modules".into());
                    a.push(format!("{}={ad_dir}", patch.slug));
                }
            }
            let cmd = format_cmd("vllm", &a);
            (exe, a, cmd)
        }
        EngineKind::Transformers => {
            let target = patched_str.as_deref().unwrap_or(&base_str);
            let snippet = if let Some(ref ad) = adapter_str
                && patched_str.is_none()
            {
                let ad_dir = adapter_path
                    .and_then(|p| if p.is_file() { p.parent() } else { Some(p) })
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| ad.clone());
                format!(
                    "python3 -c \"from transformers import AutoModelForCausalLM; from peft import PeftModel; m = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained({target:?}), {ad_dir:?}); print(m)\""
                )
            } else {
                format!(
                    "python3 -c \"from transformers import AutoModelForCausalLM; m = AutoModelForCausalLM.from_pretrained({target:?}); print(m)\""
                )
            };
            (None, Vec::new(), snippet)
        }
        EngineKind::Ollama => {
            let model_name = format!("wsp-{}", patch.slug);
            let cmd = if let Some(ref ad) = adapter_str {
                format!(
                    "printf 'FROM {base_str}\\nADAPTER {ad}\\n' > Modelfile && ollama create {model_name} -f Modelfile && ollama run {model_name}"
                )
            } else {
                format!(
                    "printf 'FROM {}\\n' > Modelfile && ollama create {model_name} -f Modelfile && ollama run {model_name}",
                    patched_str.as_deref().unwrap_or(&base_str)
                )
            };
            notes.push("Ollama loads GGUF LoRA adapters via `ADAPTER` inside a Modelfile.".into());
            (None, Vec::new(), cmd)
        }
        EngineKind::LmStudio => {
            let exe = status
                .binary_path
                .clone()
                .or_else(|| Some(PathBuf::from("lms")));
            let target = patched_str.as_deref().unwrap_or(&base_str).to_owned();
            let a = vec!["load".into(), target];
            if let Some(ref ad) = adapter_str {
                notes.push(format!(
                    "Attach adapter path inside LM Studio runtime settings: {ad}"
                ));
            }
            let cmd = format_cmd("lms", &a);
            (exe, a, cmd)
        }
        EngineKind::MlxLm => {
            let exe = status
                .binary_path
                .clone()
                .or_else(|| Some(PathBuf::from("mlx_lm.server")));
            let mut a = vec![
                "--model".into(),
                patched_str.as_deref().unwrap_or(&base_str).to_owned(),
            ];
            if let Some(ref ad) = adapter_str
                && patched_str.is_none()
            {
                let ad_dir = adapter_path
                    .and_then(|p| if p.is_file() { p.parent() } else { Some(p) })
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| ad.clone());
                a.push("--adapter-path".into());
                a.push(ad_dir);
            }
            let cmd = format_cmd("mlx_lm.server", &a);
            (exe, a, cmd)
        }
        EngineKind::Strata => {
            let exe = status
                .binary_path
                .clone()
                .or_else(|| Some(PathBuf::from("strata-server")));
            let target = patched_str.as_deref().unwrap_or(&base_str).to_owned();
            let a = vec!["--model".into(), target];
            if let Some(ref ad) = adapter_str {
                notes.push(format!("Downloaded adapter ready at: {ad}"));
            }
            notes.push("Strata repo: https://github.com/Niko1221/Strata".into());
            let cmd = format_cmd("strata-server", &a);
            (exe, a, cmd)
        }
        EngineKind::DwarfStar => {
            let exe = status
                .binary_path
                .clone()
                .or_else(|| Some(PathBuf::from("ds4-server")));
            let target = patched_str.as_deref().unwrap_or(&base_str).to_owned();
            let a = vec!["-m".into(), target];
            if let Some(ref ad) = adapter_str {
                notes.push(format!(
                    "ds4 takes a single GGUF via `-m`; adapter downloaded at: {ad}"
                ));
            }
            notes.push("DwarfStar (ds4) repo: https://github.com/antirez/ds4".into());
            let cmd = format_cmd("ds4-server", &a);
            (exe, a, cmd)
        }
    };

    LaunchPlan {
        engine,
        engine_installed: status.installed,
        install_hint: engine.install_hint().to_owned(),
        executable,
        args,
        env: Vec::new(),
        display_command,
        base_path: base_path.map(Path::to_path_buf),
        patched_model_path: patched_model_path.map(Path::to_path_buf),
        adapter_path: adapter_path.map(Path::to_path_buf),
        requires_custom_runtime: false,
        managed_runtime_id: None,
        runtime_warning: None,
        notes,
    }
}

fn format_cmd(bin: &str, args: &[String]) -> String {
    let mut parts = vec![bin.to_owned()];
    for arg in args {
        if arg.contains(' ') || arg.contains('"') || arg.contains('\'') {
            parts.push(format!("{arg:?}"));
        } else {
            parts.push(arg.clone());
        }
    }
    parts.join(" ")
}
