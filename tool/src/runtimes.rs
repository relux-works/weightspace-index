//! Isolated runtime & fork manager for specialized `sidecar` patches.
//!
//! Specialized runtimes (such as `llama.cpp-memt`, `sushi`, or zero-fork `vLLM`
//! plugins) coexist alongside stock engines (`llama.cpp`, `vLLM`, `Ollama`)
//! without ever overwriting stock binaries or system Python environments:
//! - Homebrew formulas install under unique non-clobbering binary names
//!   (`llama-server-memt`, `sushi`).
//! - Source builds and Python plugins install inside isolated subdirectories
//!   under `~/.local/share/weightspace/runtimes/<id>/`.
//! - Every installation requires explicit user consent displaying the original
//!   author, upstream repository, verified Relux Works fork + pinned commit,
//!   license, and non-overwrite guarantee.

use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

use crate::engines::find_in_path;
use crate::error::ToolError;
use crate::registry::{AppPaths, CatalogPatch};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RuntimeInstallMethod {
    HomebrewOrSource,
    HomebrewOnly,
    PythonVenv,
    ManualDownload,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlatformSupport {
    Any,
    MacosArm64,
    LinuxX86_64Cuda,
    LinuxCuda,
}

impl PlatformSupport {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Any => "macOS / Linux / Windows",
            Self::MacosArm64 => "macOS Apple Silicon (arm64)",
            Self::LinuxX86_64Cuda => "Linux x86_64 + NVIDIA CUDA",
            Self::LinuxCuda => "Linux + NVIDIA CUDA",
        }
    }

    pub fn is_supported_on_current_host(&self) -> bool {
        match self {
            Self::Any => true,
            Self::MacosArm64 => cfg!(all(target_os = "macos", target_arch = "aarch64")),
            Self::LinuxX86_64Cuda => cfg!(all(target_os = "linux", target_arch = "x86_64")),
            Self::LinuxCuda => cfg!(target_os = "linux"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstallStrategy {
    Auto,
    Brew,
    Source,
}

impl InstallStrategy {
    pub fn parse(s: &str) -> Result<Self, ToolError> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "brew" | "homebrew" => Ok(Self::Brew),
            "source" | "isolated" | "venv" => Ok(Self::Source),
            _ => Err(ToolError::InvalidArgument {
                detail: format!("unknown --method {s:?}; expected auto, brew, or source"),
            }),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ManagedRuntimeSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub author: &'static str,
    pub license: &'static str,
    pub upstream_repo: &'static str,
    pub verified_repo: Option<&'static str>,
    pub pinned_commit: Option<&'static str>,
    pub homebrew_formula: Option<&'static str>,
    pub binary_name: &'static str,
    pub does_not_overwrite: &'static str,
    pub platform: PlatformSupport,
    pub method: RuntimeInstallMethod,
    pub pip_subdir: Option<&'static str>,
    pub notes: &'static str,
}

pub const MANAGED_RUNTIMES: &[ManagedRuntimeSpec] = &[
    ManagedRuntimeSpec {
        id: "llama-cpp-memt",
        label: "llama.cpp-memt (MemT persistent memory fork)",
        author: "kabedayo / kabe0515",
        license: "MIT",
        upstream_repo: "https://github.com/kabedayo/llama.cpp-memt",
        verified_repo: Some("https://github.com/relux-works/llama.cpp-memt"),
        pinned_commit: Some("60a5fc4429b6b61f9dc1ad9186e2232f8d21ce0c"),
        homebrew_formula: Some("relux-works/tap/llama-cpp-memt"),
        binary_name: "llama-server-memt",
        does_not_overwrite: "Installs strictly as `llama-server-memt` in an isolated prefix — NEVER overwrites stock `llama-server` or `llama.cpp`.",
        platform: PlatformSupport::Any,
        method: RuntimeInstallMethod::HomebrewOrSource,
        pip_subdir: None,
        notes: "Supports --memt <memt.gguf> and --memt-state-file <state.gguf> with /memt persistent chat UI.",
    },
    ManagedRuntimeSpec {
        id: "llama-cpp-qwen4-memt",
        label: "llama.cpp-qwen4-memt (Qwen4 MemT + Layer-3 ledger build)",
        author: "kabe0515",
        license: "Apache-2.0",
        upstream_repo: "https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b",
        verified_repo: None,
        pinned_commit: None,
        homebrew_formula: None,
        binary_name: "llama-server-qwen4-memt",
        does_not_overwrite: "Extract into an isolated folder (~/.local/share/weightspace/runtimes/llama-cpp-qwen4-memt/) — NEVER overwrites stock `llama-server`.",
        platform: PlatformSupport::LinuxX86_64Cuda,
        method: RuntimeInstallMethod::ManualDownload,
        pip_subdir: None,
        notes: "Author-published prebuilt Linux x86_64 + NVIDIA CUDA (sm_70-sm_90) archive only; not supported on macOS, Windows, or AMD GPUs.",
    },
    ManagedRuntimeSpec {
        id: "sushi",
        label: "sushi (Apple Silicon STQ / Looped-Transformer runner)",
        author: "beamivalice (Theinruj Toranavikrai)",
        license: "MIT / Apache-2.0 / BSD-3-Clause",
        upstream_repo: "https://github.com/beamivalice/sushi",
        verified_repo: None,
        pinned_commit: Some("v1.9.1"),
        homebrew_formula: Some("beamivalice/tap/sushi"),
        binary_name: "sushi",
        does_not_overwrite: "Installs as `sushi` (and `sushibar`) — completely separate from stock `llama.cpp`, Ollama, and `mlx-lm`.",
        platform: PlatformSupport::MacosArm64,
        method: RuntimeInstallMethod::HomebrewOnly,
        pip_subdir: None,
        notes: "Native Apple Silicon runner (macOS 26.2+) supporting --loop <sidecar-dir> --loop-depth 2|3 on Qwen4-35B-A3B and DeepSeek-V4.1-Flash packs.",
    },
    ManagedRuntimeSpec {
        id: "vllm-looped-qwen38",
        label: "vLLM + vllm_looped_qwen38 (zero-fork looped plugin)",
        author: "Jason Titus (jasontitus)",
        license: "MIT",
        upstream_repo: "https://github.com/jasontitus/loopedqwen",
        verified_repo: Some("https://github.com/relux-works/loopedqwen"),
        pinned_commit: Some("33bc0dacf2509f761767db10661c7701b78a5907"),
        homebrew_formula: None,
        binary_name: "vllm-looped-qwen38",
        does_not_overwrite: "Installs into an isolated Python venv (~/.local/share/weightspace/runtimes/vllm-looped-qwen38/venv) — NEVER modifies system Python or stock `vllm`.",
        platform: PlatformSupport::LinuxCuda,
        method: RuntimeInstallMethod::PythonVenv,
        pip_subdir: Some("vllm_looped_qwen38"),
        notes: "Zero-fork vLLM plugin for Looped-Qwen3.8-27B and Looped-Qwen4-35B-A3B.",
    },
    ManagedRuntimeSpec {
        id: "loopedqwen-next",
        label: "loopedqwen-next (vLLM / MLX looped Qwen3.8-Flash-Next plugin)",
        author: "Jason Titus (jasontitus)",
        license: "MIT",
        upstream_repo: "https://github.com/jasontitus/loopedqwen-next",
        verified_repo: Some("https://github.com/relux-works/loopedqwen-next"),
        pinned_commit: Some("8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe"),
        homebrew_formula: None,
        binary_name: "vllm-looped-next",
        does_not_overwrite: "Installs into an isolated Python venv (~/.local/share/weightspace/runtimes/loopedqwen-next/venv) — NEVER modifies system Python or stock `vllm`.",
        platform: PlatformSupport::Any,
        method: RuntimeInstallMethod::PythonVenv,
        pip_subdir: None,
        notes: "Supports Looped-Qwen3.8-Flash-Next on CUDA vLLM 0.34+ and Apple Silicon MLX.",
    },
    ManagedRuntimeSpec {
        id: "dsv41-loop",
        label: "dsv41_loop (zero-fork vLLM plugin for Looped DeepSeek-V4.1-Flash)",
        author: "Jason Titus (jasontitus)",
        license: "MIT",
        upstream_repo: "https://github.com/jasontitus/dsv41-loop-eval",
        verified_repo: Some("https://github.com/relux-works/dsv41-loop-eval"),
        pinned_commit: Some("aba7551f88ac3d694c00257eea0210bdf3255ab4"),
        homebrew_formula: None,
        binary_name: "vllm-dsv41-loop",
        does_not_overwrite: "Installs into an isolated Python venv (~/.local/share/weightspace/runtimes/dsv41-loop/venv) — NEVER modifies system Python or stock `vllm`.",
        platform: PlatformSupport::LinuxCuda,
        method: RuntimeInstallMethod::PythonVenv,
        pip_subdir: None,
        notes: "Zero-fork CUDA-Graph vLLM plugin for Looped-DeepSeek-V4.1-Flash (4x 94GB+ GPUs or 8x H100).",
    },
];

#[derive(Clone, Debug, Serialize)]
pub struct ManagedRuntimeStatus {
    pub spec: ManagedRuntimeSpec,
    pub installed: bool,
    pub binary_path: Option<PathBuf>,
    pub install_origin: Option<String>,
    pub supported_on_host: bool,
    pub recommended_command: String,
}

pub fn find_spec(id: &str) -> Option<&'static ManagedRuntimeSpec> {
    let needle = id.trim().to_ascii_lowercase();
    MANAGED_RUNTIMES
        .iter()
        .find(|s| s.id.eq_ignore_ascii_case(&needle) || s.binary_name.eq_ignore_ascii_case(&needle))
}

/// Maps a sidecar patch + preferred engine to the exact isolated runtime spec it requires.
pub fn runtime_for_patch(
    patch: &CatalogPatch,
    prefer_vllm: bool,
) -> Option<&'static ManagedRuntimeSpec> {
    if patch.kind != "sidecar" {
        return None;
    }
    let has = |name: &str| patch.files.iter().any(|f| f.name == name);
    let has_prefix = |pfx: &str| patch.files.iter().any(|f| f.name.starts_with(pfx));
    if has_prefix("memt-qwen4-") {
        return find_spec("llama-cpp-qwen4-memt");
    }
    if has("memt.gguf") || has("memtv2.safetensors") {
        return find_spec("llama-cpp-memt");
    }
    if has("entry.safetensors") && has("loop.json") {
        return if prefer_vllm {
            find_spec("dsv41-loop")
        } else {
            find_spec("sushi")
        };
    }
    if has("loop_adapter_mlx.safetensors") && has("ckpt_best_alesha_v3.safetensors") {
        return if prefer_vllm {
            find_spec("vllm-looped-qwen38")
        } else {
            find_spec("sushi")
        };
    }
    if has("loop_adapter_mlx.safetensors") && has("ckpt_final.safetensors") {
        return find_spec("loopedqwen-next");
    }
    if has("ckpt_final.safetensors") {
        return find_spec("loopedqwen-next");
    }
    if has("ckpt_200.safetensors") || has("ckpt_best_alesha_v3.safetensors") {
        return find_spec("vllm-looped-qwen38");
    }
    None
}

pub fn isolated_binary_path(spec: &ManagedRuntimeSpec, paths: &AppPaths) -> PathBuf {
    let bin = if cfg!(windows) {
        format!("{}.exe", spec.binary_name)
    } else {
        spec.binary_name.to_owned()
    };
    paths.runtimes_dir().join(spec.id).join("bin").join(bin)
}

pub fn detect_managed_runtime(spec: &ManagedRuntimeSpec, paths: &AppPaths) -> ManagedRuntimeStatus {
    let isolated = isolated_binary_path(spec, paths);
    let (binary_path, install_origin) = if is_runnable_file(&isolated) {
        (Some(isolated), Some("weightspace-isolated".to_owned()))
    } else if let Some(in_path) = find_in_path(spec.binary_name) {
        let origin = if in_path.to_string_lossy().contains("homebrew")
            || in_path.to_string_lossy().contains("Cellar")
        {
            "homebrew"
        } else {
            "path"
        };
        (Some(in_path), Some(origin.to_owned()))
    } else if let Some(hb) = find_homebrew_opt_binary(spec) {
        (Some(hb), Some("homebrew-opt".to_owned()))
    } else {
        (None, None)
    };

    let recommended_command = if let Some(formula) = spec.homebrew_formula {
        format!(
            "wsp runtime install {}  (or: brew install {formula})",
            spec.id
        )
    } else if spec.method == RuntimeInstallMethod::ManualDownload {
        format!("See {} ({})", spec.upstream_repo, spec.platform.label())
    } else {
        format!("wsp runtime install {}", spec.id)
    };

    ManagedRuntimeStatus {
        spec: *spec,
        installed: binary_path.is_some(),
        binary_path,
        install_origin,
        supported_on_host: spec.platform.is_supported_on_current_host(),
        recommended_command,
    }
}

pub fn detect_all_managed_runtimes(paths: &AppPaths) -> Vec<ManagedRuntimeStatus> {
    MANAGED_RUNTIMES
        .iter()
        .map(|s| detect_managed_runtime(s, paths))
        .collect()
}

fn find_homebrew_opt_binary(spec: &ManagedRuntimeSpec) -> Option<PathBuf> {
    let formula = spec.homebrew_formula?;
    let short = formula.rsplit('/').next().unwrap_or(formula);
    for prefix in ["/opt/homebrew/opt", "/usr/local/opt"] {
        let p = Path::new(prefix)
            .join(short)
            .join("bin")
            .join(spec.binary_name);
        if is_runnable_file(&p) {
            return Some(p);
        }
    }
    None
}

fn is_runnable_file(path: &Path) -> bool {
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

/// Resolves the concrete method that will be used for `strategy` on this machine.
pub fn resolve_install_method(
    spec: &ManagedRuntimeSpec,
    strategy: InstallStrategy,
    has_brew: bool,
) -> Result<&'static str, ToolError> {
    match spec.method {
        RuntimeInstallMethod::ManualDownload => Err(ToolError::InvalidArgument {
            detail: format!(
                "{} is distributed as an author-prebuilt archive only ({}). Download from: {}",
                spec.id,
                spec.platform.label(),
                spec.upstream_repo
            ),
        }),
        RuntimeInstallMethod::HomebrewOnly => {
            if strategy == InstallStrategy::Source {
                return Err(ToolError::InvalidArgument {
                    detail: format!(
                        "{} is installed via Homebrew ({}); source build is not wired into wsp.",
                        spec.id,
                        spec.homebrew_formula.unwrap_or("relux-works/tap")
                    ),
                });
            }
            if !has_brew {
                return Err(ToolError::NotFound {
                    detail: format!(
                        "Homebrew (`brew`) was not found in PATH. Install Homebrew (https://brew.sh) or download {} directly from {}",
                        spec.id, spec.upstream_repo
                    ),
                });
            }
            Ok("homebrew")
        }
        RuntimeInstallMethod::HomebrewOrSource => match strategy {
            InstallStrategy::Brew => {
                if !has_brew {
                    return Err(ToolError::NotFound {
                        detail: "Homebrew (`brew`) was not found in PATH. Re-run with `--method source` to build into an isolated Weightspace directory.".into(),
                    });
                }
                Ok("homebrew")
            }
            InstallStrategy::Source => Ok("isolated-source-cmake"),
            InstallStrategy::Auto => {
                if has_brew && spec.homebrew_formula.is_some() {
                    Ok("homebrew")
                } else {
                    Ok("isolated-source-cmake")
                }
            }
        },
        RuntimeInstallMethod::PythonVenv => {
            if strategy == InstallStrategy::Brew {
                return Err(ToolError::InvalidArgument {
                    detail: format!(
                        "{} is a Python vLLM plugin installed into an isolated venv (not a Homebrew formula). Use `--method auto` or `--method source`.",
                        spec.id
                    ),
                });
            }
            Ok("isolated-python-venv")
        }
    }
}

/// Renders the explicit consent summary shown BEFORE downloading or installing any runtime.
pub fn format_consent_card(
    spec: &ManagedRuntimeSpec,
    resolved_method: &str,
    paths: &AppPaths,
) -> String {
    let mut lines = vec![
        format!("=== Install Specialized Runtime: {} ===", spec.id),
        format!("  Name:            {}", spec.label),
        format!(
            "  Original author: {} (License: {})",
            spec.author, spec.license
        ),
        format!("  Upstream repo:   {}", spec.upstream_repo),
    ];
    if let Some(verified) = spec.verified_repo {
        lines.push(format!("  Verified fork:   {verified}"));
    }
    if let Some(pin) = spec.pinned_commit {
        lines.push(format!("  Pinned revision: {pin}"));
    }
    match resolved_method {
        "homebrew" => {
            let f = spec.homebrew_formula.unwrap_or(spec.id);
            lines.push(format!("  Install method:  Homebrew (`brew install {f}`)"));
        }
        "isolated-source-cmake" => {
            lines.push(format!(
                "  Install method:  Isolated CMake source build -> {}",
                isolated_binary_path(spec, paths).display()
            ));
        }
        "isolated-python-venv" => {
            lines.push(format!(
                "  Install method:  Isolated Python venv -> {}",
                paths.runtimes_dir().join(spec.id).display()
            ));
        }
        other => lines.push(format!("  Install method:  {other}")),
    }
    lines.push(format!("  Isolation:       {}", spec.does_not_overwrite));
    lines.push(format!("  Platforms:       {}", spec.platform.label()));
    lines.push(format!("  Notes:           {}", spec.notes));
    lines.join("\n")
}

/// Installs a managed runtime after showing full provenance and requiring explicit consent.
pub fn install_managed_runtime(
    spec: &ManagedRuntimeSpec,
    strategy: InstallStrategy,
    paths: &AppPaths,
    assume_yes: bool,
) -> Result<PathBuf, ToolError> {
    if !spec.platform.is_supported_on_current_host() {
        return Err(ToolError::InvalidArgument {
            detail: format!(
                "runtime {} requires {} and cannot be installed on this OS/architecture",
                spec.id,
                spec.platform.label()
            ),
        });
    }

    let has_brew = find_in_path("brew").is_some();
    let resolved_method = resolve_install_method(spec, strategy, has_brew)?;
    let card = format_consent_card(spec, resolved_method, paths);
    eprintln!("\n{card}\n");

    if !assume_yes {
        if !io::stdin().is_terminal() {
            return Err(ToolError::InvalidArgument {
                detail: format!(
                    "explicit consent required to install third-party runtime `{}`; run interactively or pass `--yes` after reviewing the repository and author above",
                    spec.id
                ),
            });
        }
        eprint!("Proceed with isolated installation? [y/N]: ");
        let _ = io::stderr().flush();
        let mut answer = String::new();
        io::stdin()
            .read_line(&mut answer)
            .map_err(|e| ToolError::internal(format!("read confirmation: {e}")))?;
        let trimmed = answer.trim().to_ascii_lowercase();
        if trimmed != "y" && trimmed != "yes" {
            return Err(ToolError::Cancelled);
        }
    }

    match resolved_method {
        "homebrew" => {
            let formula = spec
                .homebrew_formula
                .ok_or_else(|| ToolError::InvalidArgument {
                    detail: format!("no Homebrew formula defined for {}", spec.id),
                })?;
            run_checked(spec.id, "brew", &["install", formula], None)?;
            let status = detect_managed_runtime(spec, paths);
            status.binary_path.ok_or_else(|| ToolError::Engine {
                engine: spec.id.to_owned(),
                detail: format!(
                    "`brew install {formula}` finished, but `{}` was not found in PATH or Homebrew opt",
                    spec.binary_name
                ),
            })
        }
        "isolated-source-cmake" => install_isolated_cmake(spec, paths),
        "isolated-python-venv" => install_isolated_python_venv(spec, paths),
        other => Err(ToolError::InvalidArgument {
            detail: format!("unsupported install method {other}"),
        }),
    }
}

fn install_isolated_cmake(
    spec: &ManagedRuntimeSpec,
    paths: &AppPaths,
) -> Result<PathBuf, ToolError> {
    let repo_url = spec.verified_repo.unwrap_or(spec.upstream_repo);
    let runtime_root = paths.runtimes_dir().join(spec.id);
    let src_dir = runtime_root.join("src");
    let build_dir = runtime_root.join("build");
    let bin_dir = runtime_root.join("bin");
    fs::create_dir_all(&bin_dir).map_err(|e| ToolError::io(&bin_dir, e))?;

    let src_str = src_dir.to_string_lossy().into_owned();
    if src_dir.join(".git").exists() {
        run_checked(spec.id, "git", &["fetch", "origin"], Some(&src_dir))?;
    } else {
        if src_dir.exists() {
            fs::remove_dir_all(&src_dir).map_err(|e| ToolError::io(&src_dir, e))?;
        }
        run_checked(spec.id, "git", &["clone", repo_url, &src_str], None)?;
    }
    if let Some(pin) = spec.pinned_commit {
        run_checked(
            spec.id,
            "git",
            &["checkout", "--detach", pin],
            Some(&src_dir),
        )?;
    }

    let build_str = build_dir.to_string_lossy().into_owned();
    let mut cmake_args = vec![
        "-S",
        &src_str,
        "-B",
        &build_str,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DGGML_NATIVE=OFF",
        "-DLLAMA_ALL_WARNINGS=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_BUILD_APP=OFF",
        "-DLLAMA_BUILD_UI=OFF",
        "-DLLAMA_USE_PREBUILT_UI=OFF",
        "-DLLAMA_OPENSSL=OFF",
    ];
    if cfg!(target_os = "macos") {
        cmake_args.push("-DGGML_METAL=ON");
        cmake_args.push("-DGGML_METAL_EMBED_LIBRARY=ON");
    }
    run_checked(spec.id, "cmake", &cmake_args, None)?;
    run_checked(
        spec.id,
        "cmake",
        &[
            "--build",
            &build_str,
            "--target",
            "llama-server",
            "--parallel",
        ],
        None,
    )?;

    let built_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let built_candidates = [
        build_dir.join("bin").join(built_name),
        build_dir.join("bin").join("Release").join(built_name),
        build_dir.join(built_name),
    ];
    let built = built_candidates
        .iter()
        .find(|p| p.is_file())
        .ok_or_else(|| ToolError::Engine {
            engine: spec.id.to_owned(),
            detail: format!(
                "cmake build succeeded but {built_name} was not found under {}",
                build_dir.display()
            ),
        })?;
    let dest = isolated_binary_path(spec, paths);
    fs::copy(built, &dest).map_err(|e| ToolError::io(&dest, e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&dest)
            .map_err(|e| ToolError::io(&dest, e))?
            .permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&dest, perms).map_err(|e| ToolError::io(&dest, e))?;
    }
    Ok(dest)
}

fn install_isolated_python_venv(
    spec: &ManagedRuntimeSpec,
    paths: &AppPaths,
) -> Result<PathBuf, ToolError> {
    let python = find_in_path("python3")
        .or_else(|| find_in_path("python"))
        .ok_or_else(|| ToolError::NotFound {
            detail: "python3 was not found in PATH; install Python 3.10+ to create an isolated plugin venv".into(),
        })?;
    let repo_url = spec.verified_repo.unwrap_or(spec.upstream_repo);
    let runtime_root = paths.runtimes_dir().join(spec.id);
    let src_dir = runtime_root.join("src");
    let venv_dir = runtime_root.join("venv");
    let bin_dir = runtime_root.join("bin");
    fs::create_dir_all(&bin_dir).map_err(|e| ToolError::io(&bin_dir, e))?;

    let src_str = src_dir.to_string_lossy().into_owned();
    if src_dir.join(".git").exists() {
        run_checked(spec.id, "git", &["fetch", "origin"], Some(&src_dir))?;
    } else {
        if src_dir.exists() {
            fs::remove_dir_all(&src_dir).map_err(|e| ToolError::io(&src_dir, e))?;
        }
        run_checked(spec.id, "git", &["clone", repo_url, &src_str], None)?;
    }
    if let Some(pin) = spec.pinned_commit {
        run_checked(
            spec.id,
            "git",
            &["checkout", "--detach", pin],
            Some(&src_dir),
        )?;
    }

    let venv_str = venv_dir.to_string_lossy().into_owned();
    if !venv_dir.exists() {
        run_checked(
            spec.id,
            &python.to_string_lossy(),
            &["-m", "venv", "--system-site-packages", &venv_str],
            None,
        )?;
    }
    let pip = if cfg!(windows) {
        venv_dir.join("Scripts").join("pip.exe")
    } else {
        venv_dir.join("bin").join("pip")
    };
    let pkg_dir = match spec.pip_subdir {
        Some(sub) => src_dir.join(sub),
        None => src_dir.clone(),
    };
    let pkg_str = pkg_dir.to_string_lossy().into_owned();
    run_checked(
        spec.id,
        &pip.to_string_lossy(),
        &["install", "--no-deps", &pkg_str],
        None,
    )?;

    let wrapper = isolated_binary_path(spec, paths);
    let venv_vllm = if cfg!(windows) {
        venv_dir.join("Scripts").join("vllm.exe")
    } else {
        venv_dir.join("bin").join("vllm")
    };
    let venv_py = if cfg!(windows) {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    };
    let script = format!(
        "#!/usr/bin/env sh\nif [ -x \"{}\" ]; then\n  exec \"{}\" \"$@\"\nfi\nexec \"{}\" -m vllm.entrypoints.cli.main \"$@\"\n",
        venv_vllm.display(),
        venv_vllm.display(),
        venv_py.display()
    );
    fs::write(&wrapper, script).map_err(|e| ToolError::io(&wrapper, e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&wrapper)
            .map_err(|e| ToolError::io(&wrapper, e))?
            .permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&wrapper, perms).map_err(|e| ToolError::io(&wrapper, e))?;
    }
    Ok(wrapper)
}

pub fn remove_managed_runtime(
    spec: &ManagedRuntimeSpec,
    paths: &AppPaths,
) -> Result<String, ToolError> {
    let runtime_root = paths.runtimes_dir().join(spec.id);
    if runtime_root.exists() {
        fs::remove_dir_all(&runtime_root).map_err(|e| ToolError::io(&runtime_root, e))?;
        return Ok(format!(
            "Removed isolated runtime directory: {}",
            runtime_root.display()
        ));
    }
    let status = detect_managed_runtime(spec, paths);
    if matches!(
        status.install_origin.as_deref(),
        Some("homebrew" | "homebrew-opt")
    ) && let Some(formula) = spec.homebrew_formula
    {
        return Ok(format!(
            "Runtime `{}` was installed via Homebrew. Uninstall with: brew uninstall {formula}",
            spec.id
        ));
    }
    Err(ToolError::NotFound {
        detail: format!("isolated runtime `{}` is not installed", spec.id),
    })
}

fn run_checked(
    runtime_id: &str,
    program: &str,
    args: &[&str],
    cwd: Option<&Path>,
) -> Result<(), ToolError> {
    let mut cmd = Command::new(program);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    cmd.args(args);
    let status = cmd.status().map_err(|e| ToolError::Engine {
        engine: runtime_id.to_owned(),
        detail: format!("failed to run `{program} {}`: {e}", args.join(" ")),
    })?;
    if !status.success() {
        return Err(ToolError::Engine {
            engine: runtime_id.to_owned(),
            detail: format!("`{program} {}` exited with status {status}", args.join(" ")),
        });
    }
    Ok(())
}
