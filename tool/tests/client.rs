//! Integration tests for multi-registry management, local engine & model cache
//! discovery, zero-auth `wsp` CLI commands, and the headless TUI state machine.

mod common;

use std::fs;
use std::path::Path;
use std::process::Command;

use weightspace_tools::download::{PullFormat, pull_patch};
use weightspace_tools::engines::{
    DiscoveryRoots, EngineKind, ModelSourceKind, ModelWeightFormat, best_local_base,
    detect_engines, discover_local_models, matches_base, plan_launch,
};
use weightspace_tools::registry::{
    AppPaths, RegistryConfig, RegistryKind, load_merged_catalog, sync_registry,
};
use weightspace_tools::tui::{Screen, TuiApp};

fn test_paths(root: &Path) -> AppPaths {
    AppPaths {
        config_file: root.join("config/registries.toml"),
        cache_dir: root.join("cache"),
        data_dir: root.join("data"),
    }
}

#[test]
fn registry_config_crud_priority_and_kind_inference() {
    assert_eq!(
        RegistryKind::infer("git@gitlab.internal.corp:ml/weightspace-index.git"),
        RegistryKind::Git
    );
    assert_eq!(
        RegistryKind::infer("ssh://git@gitea.example.org/team/patches.git"),
        RegistryKind::Git
    );
    assert_eq!(
        RegistryKind::infer("https://github.com/org/custom-index"),
        RegistryKind::Git
    );
    assert_eq!(
        RegistryKind::infer("https://patches.example.org/static-index"),
        RegistryKind::Http
    );

    let tmp = tempfile::tempdir().unwrap();
    let paths = test_paths(tmp.path());

    let mut cfg = RegistryConfig::load(&paths).unwrap();
    assert_eq!(cfg.default, "official");
    assert_eq!(cfg.registries.len(), 1);

    cfg.add(
        "corp".into(),
        "git@gitlab.corp.example:ai/index.git".into(),
        None,
        Some("v1.2.0".into()),
        Some(200),
        true,
    )
    .unwrap();
    cfg.add(
        "community".into(),
        "https://community.example/index".into(),
        Some(RegistryKind::Http),
        None,
        Some(150),
        false,
    )
    .unwrap();
    cfg.save(&paths).unwrap();

    let reloaded = RegistryConfig::load(&paths).unwrap();
    assert_eq!(reloaded.default, "corp");
    let ordered: Vec<&str> = reloaded
        .ordered_enabled()
        .iter()
        .map(|r| r.name.as_str())
        .collect();
    assert_eq!(ordered, vec!["corp", "community", "official"]);

    let mut mutated = reloaded;
    mutated
        .pin("community", Some("release-2026".into()))
        .unwrap();
    assert_eq!(
        mutated
            .registries
            .iter()
            .find(|r| r.name == "community")
            .unwrap()
            .pin
            .as_deref(),
        Some("release-2026")
    );
    mutated.pin("community", None).unwrap();
    mutated.set_default("official").unwrap();
    mutated.remove("corp").unwrap();
    assert_eq!(mutated.registries.len(), 2);
}

#[test]
fn multi_registry_merge_and_git_pin_sync() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = test_paths(tmp.path());

    // Build a tiny local Git registry with two tagged commits to verify pinning.
    let git_repo = tmp.path().join("custom-git-reg");
    fs::create_dir_all(git_repo.join("models/TestOrg/Tiny-1B")).unwrap();
    fs::write(
        git_repo.join("models/index.json"),
        r#"{"contract_version":1,"bases":["TestOrg/Tiny-1B"]}"#,
    )
    .unwrap();
    fs::write(
        git_repo.join("models/TestOrg/Tiny-1B/index.json"),
        r#"{
          "contract_version": 1,
          "base": "TestOrg/Tiny-1B",
          "profiles": [],
          "patches": [
            {
              "slug": "pinned-lora",
              "title": "Pinned v1 LoRA",
              "summary": "From v1 tag",
              "kind": "lora",
              "license": "MIT",
              "tags": ["coding"],
              "latest": 1,
              "versions": [{"version": 1, "status": "active", "files": []}]
            }
          ]
        }"#,
    )
    .unwrap();

    let run_git = |args: &[&str]| {
        let out = Command::new("git")
            .current_dir(&git_repo)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run_git(&["init", "-b", "main"]);
    run_git(&["add", "."]);
    run_git(&["-c", "commit.gpgsign=false", "commit", "-m", "v1"]);
    run_git(&["-c", "tag.gpgsign=false", "tag", "v1.0"]);

    // Commit a v2 update on main so pinning to v1.0 proves pin enforcement.
    fs::write(
        git_repo.join("models/TestOrg/Tiny-1B/index.json"),
        r#"{
          "contract_version": 1,
          "base": "TestOrg/Tiny-1B",
          "profiles": [],
          "patches": [
            {
              "slug": "pinned-lora",
              "title": "Unpinned v2 LoRA",
              "summary": "From main HEAD",
              "kind": "lora",
              "license": "MIT",
              "tags": ["coding"],
              "latest": 1,
              "versions": [{"version": 1, "status": "active", "files": []}]
            }
          ]
        }"#,
    )
    .unwrap();
    run_git(&["add", "."]);
    run_git(&["-c", "commit.gpgsign=false", "commit", "-m", "v2"]);

    // Configure both the live repo (as local registry) and the pinned git registry.
    let mut cfg = RegistryConfig {
        default: "custom-git".into(),
        registries: Vec::new(),
    };
    cfg.add(
        "local-official".into(),
        common::repo().to_string_lossy().into_owned(),
        Some(RegistryKind::Local),
        None,
        Some(100),
        false,
    )
    .unwrap();
    cfg.add(
        "custom-git".into(),
        git_repo.to_string_lossy().into_owned(),
        Some(RegistryKind::Git),
        Some("v1.0".into()),
        Some(200),
        true,
    )
    .unwrap();

    let git_entry = cfg
        .registries
        .iter()
        .find(|r| r.name == "custom-git")
        .unwrap();
    sync_registry(git_entry, &paths).unwrap();

    let merged = load_merged_catalog(&cfg, &paths, None, false).unwrap();
    assert_eq!(
        merged.loaded_registries,
        vec!["custom-git", "local-official"]
    );

    // Verify pinned v1.0 tag was checked out rather than HEAD v2.
    let custom = merged.resolve_patch("TestOrg/Tiny-1B/pinned-lora").unwrap();
    assert_eq!(custom.title, "Pinned v1 LoRA");
    assert_eq!(custom.registry, "custom-git");

    // Verify official index patches are merged alongside custom registry.
    let official_patch = merged
        .resolve_patch("Qwen/Qwen3.8-27B/harness-hub-pi")
        .unwrap();
    assert_eq!(official_patch.registry, "local-official");
    assert!(official_patch.has_peft());
    assert!(official_patch.has_gguf());
}

#[test]
fn discovers_local_models_across_all_supported_engine_caches() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();

    // 1. Hugging Face cache
    let hf_snap = root.join("hf/models--Qwen--Qwen3.8-27B/snapshots/abcdef1234");
    fs::create_dir_all(&hf_snap).unwrap();
    fs::write(hf_snap.join("model.safetensors"), b"stub").unwrap();

    // 2. llama.cpp GGUF cache
    let llama_dir = root.join("llama");
    fs::create_dir_all(&llama_dir).unwrap();
    fs::write(llama_dir.join("Qwen3.8-27B-Q4_K_M.gguf"), b"gguf").unwrap();

    // 3. Ollama manifest
    let ollama_manifest = root.join("ollama/manifests/registry.ollama.ai/library/qwen3.8/27b");
    fs::create_dir_all(ollama_manifest.parent().unwrap()).unwrap();
    fs::write(&ollama_manifest, b"{}").unwrap();

    // 4. LM Studio GGUF cache
    let lms_dir = root.join("lms/LiquidAI/LFM2.5-24B-A2B-GGUF");
    fs::create_dir_all(&lms_dir).unwrap();
    fs::write(lms_dir.join("LFM2.5-24B-A2B-Q8_0.gguf"), b"gguf").unwrap();

    // 5. Strata cache
    let strata_dir = root.join("strata");
    fs::create_dir_all(&strata_dir).unwrap();
    fs::write(strata_dir.join("TwIL-8B-Q4.gguf"), b"gguf").unwrap();

    // 6. DwarfStar (ds4) dir
    let ds4_dir = root.join("ds4");
    fs::create_dir_all(&ds4_dir).unwrap();
    fs::write(ds4_dir.join("ds4flash.gguf"), b"gguf").unwrap();

    // 7. Weightspace managed base
    let ws_base = root.join("ws-bases/Qwen/Qwen3.5-0.8B/bf16");
    fs::create_dir_all(&ws_base).unwrap();
    fs::write(ws_base.join("model.safetensors"), b"stub").unwrap();

    let roots = DiscoveryRoots {
        hf_hub_dirs: vec![root.join("hf")],
        llama_cpp_dirs: vec![llama_dir],
        ollama_dirs: vec![root.join("ollama")],
        lm_studio_dirs: vec![root.join("lms")],
        strata_dirs: vec![strata_dir],
        ds4_dirs: vec![ds4_dir],
        weightspace_bases_dir: Some(root.join("ws-bases")),
    };

    let found = discover_local_models(&roots);
    assert_eq!(found.len(), 7, "discovered: {found:?}");

    assert!(found.iter().any(|m| {
        m.source == ModelSourceKind::HuggingFace
            && m.model_id == "Qwen/Qwen3.8-27B"
            && m.has_single_safetensors
    }));
    assert!(
        found
            .iter()
            .any(|m| m.source == ModelSourceKind::LlamaCpp && m.format == ModelWeightFormat::Gguf)
    );
    assert!(
        found.iter().any(|m| m.source == ModelSourceKind::Ollama
            && m.format == ModelWeightFormat::OllamaManifest)
    );
    assert!(found.iter().any(|m| m.source == ModelSourceKind::LmStudio));
    assert!(found.iter().any(|m| m.source == ModelSourceKind::Strata));
    assert!(found.iter().any(|m| m.source == ModelSourceKind::DwarfStar));
    assert!(
        found
            .iter()
            .any(|m| m.source == ModelSourceKind::Weightspace
                && matches_base(m, "Qwen/Qwen3.5-0.8B"))
    );

    // For llama.cpp, GGUF base wins over HF safetensors for Qwen/Qwen3.8-27B.
    let best_llama = best_local_base(&found, "Qwen/Qwen3.8-27B", EngineKind::LlamaCpp).unwrap();
    assert_eq!(best_llama.format, ModelWeightFormat::Gguf);

    // For vLLM, safetensors HF base wins over GGUF for Qwen/Qwen3.8-27B.
    let best_vllm = best_local_base(&found, "Qwen/Qwen3.8-27B", EngineKind::Vllm).unwrap();
    assert_eq!(best_vllm.format, ModelWeightFormat::Safetensors);
}

#[test]
fn tui_state_machine_orders_local_bases_first_and_plans_launch() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = test_paths(tmp.path());

    let mut cfg = RegistryConfig {
        default: "local".into(),
        registries: Vec::new(),
    };
    cfg.add(
        "local".into(),
        common::repo().to_string_lossy().into_owned(),
        Some(RegistryKind::Local),
        None,
        Some(100),
        true,
    )
    .unwrap();
    let catalog = load_merged_catalog(&cfg, &paths, None, false).unwrap();

    // Only Qwen/Qwen3.5-0.8B is downloaded locally.
    let local_base = tmp
        .path()
        .join("hf/models--Qwen--Qwen3.5-0.8B/snapshots/abc");
    fs::create_dir_all(&local_base).unwrap();
    fs::write(local_base.join("model.safetensors"), b"stub").unwrap();
    let roots = DiscoveryRoots {
        hf_hub_dirs: vec![tmp.path().join("hf")],
        ..Default::default()
    };
    let locals = discover_local_models(&roots);

    let mut app = TuiApp::new(detect_engines(), catalog, locals);
    assert_eq!(app.screen, Screen::SelectEngine);

    // Step 1 -> Step 2 (choose llama.cpp)
    app.confirm_engine();
    assert_eq!(app.screen, Screen::SelectPatch);
    assert!(!app.rows.is_empty());

    // First row MUST be the locally installed Qwen/Qwen3.5-0.8B patch.
    let first_patch = &app.catalog.patches[app.rows[0].patch_index];
    assert_eq!(first_patch.base, "Qwen/Qwen3.5-0.8B");
    assert!(app.rows[0].local_base.is_some());

    // Remaining rows without local base are marked None (`[not downloaded]`).
    assert!(app.rows.iter().skip(1).any(|r| r.local_base.is_none()));

    // Filter narrows list cleanly.
    app.filter = "superqwen".into();
    app.rebuild_rows();
    assert_eq!(app.rows.len(), 2);

    // Step 2 -> Step 3 -> Step 4
    app.confirm_patch();
    assert_eq!(app.screen, Screen::Prepare);
    app.build_ready_plan();
    assert_eq!(app.screen, Screen::Ready);
    let plan = app.launch_plan.as_ref().unwrap();
    assert!(plan.display_command.contains("llama-server"));

    // Verify launch planning across additional engines (vLLM, Strata, ds4).
    let pi_patch = app
        .catalog
        .resolve_patch("Qwen/Qwen3.8-27B/harness-hub-pi")
        .unwrap();
    let vllm_plan = plan_launch(
        EngineKind::Vllm,
        pi_patch,
        Some(Path::new("/models/qwen")),
        None,
        Some(Path::new("/adapters/pi/adapter_model.safetensors")),
    );
    assert!(vllm_plan.display_command.contains("--enable-lora"));
    assert!(
        vllm_plan
            .display_command
            .contains("harness-hub-pi=/adapters/pi")
    );

    let ds4_plan = plan_launch(
        EngineKind::DwarfStar,
        pi_patch,
        Some(Path::new("/models/qwen.gguf")),
        None,
        None,
    );
    assert!(
        ds4_plan
            .display_command
            .contains("ds4-server -m /models/qwen.gguf")
    );
}

#[test]
fn pull_index_hosted_replacement_verifies_sha256_and_wsp_cli_works() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = test_paths(tmp.path());

    // Test library pull_patch against local repo's index-path hosted replacement.
    let mut cfg = RegistryConfig {
        default: "local".into(),
        registries: Vec::new(),
    };
    cfg.add(
        "local".into(),
        common::repo().to_string_lossy().into_owned(),
        Some(RegistryKind::Local),
        None,
        Some(100),
        true,
    )
    .unwrap();
    let catalog = load_merged_catalog(&cfg, &paths, None, false).unwrap();
    let patch = catalog
        .resolve_patch("Qwen/Qwen3.5-0.8B/rikiyat-thinking-loops")
        .unwrap();
    let pulled = pull_patch(
        patch,
        &paths,
        None,
        PullFormat::Replacement,
        false,
        &mut |_, _, _| {},
    )
    .unwrap();
    let rep = pulled.replacement_file.expect("replacement pulled");
    assert!(rep.is_file());

    // Test the `wsp` binary end-to-end with isolated config/cache/data env vars.
    let wsp = env!("CARGO_BIN_EXE_wsp");
    let run_wsp = |args: &[&str]| {
        Command::new(wsp)
            .env("WEIGHTSPACE_CONFIG", &paths.config_file)
            .env("WEIGHTSPACE_CACHE", &paths.cache_dir)
            .env("WEIGHTSPACE_DATA", &paths.data_dir)
            .args(args)
            .output()
            .unwrap()
    };

    let add = run_wsp(&[
        "registry",
        "add",
        "local",
        common::repo().to_str().unwrap(),
        "--kind",
        "local",
        "--default",
    ]);
    assert!(
        add.status.success(),
        "{}",
        String::from_utf8_lossy(&add.stderr)
    );

    let search = run_wsp(&["search", "harness-hub-pi", "--registry", "local"]);
    assert!(
        search.status.success(),
        "{}",
        String::from_utf8_lossy(&search.stderr)
    );
    let search_out = String::from_utf8_lossy(&search.stdout);
    assert!(
        search_out.contains("Qwen/Qwen3.8-27B/harness-hub-pi"),
        "{search_out}"
    );

    let info = run_wsp(&[
        "info",
        "Qwen/Qwen3.8-27B/harness-hub-pi",
        "--registry",
        "local",
        "--json",
    ]);
    assert!(
        info.status.success(),
        "{}",
        String::from_utf8_lossy(&info.stderr)
    );
    let info_json: serde_json::Value = serde_json::from_slice(&info.stdout).unwrap();
    assert_eq!(info_json["slug"], "harness-hub-pi");

    let engines = run_wsp(&["engines", "--json"]);
    assert!(engines.status.success());
    let eng_json: serde_json::Value = serde_json::from_slice(&engines.stdout).unwrap();
    assert_eq!(eng_json.as_array().unwrap().len(), 8);
}

#[test]
fn sidecar_patch_selection_badges_and_launch_plan() {
    use std::path::PathBuf;
    use weightspace_tools::download::select_artifacts;
    use weightspace_tools::registry::{CatalogPatch, PatchArtifact};

    let sidecar = CatalogPatch {
        registry: "local".into(),
        registry_root: PathBuf::from("/tmp/reg"),
        registry_kind: RegistryKind::Local,
        registry_url: "/tmp/reg".into(),
        registry_pin: None,
        base: "Qwen/Qwen4-35B-A3B".into(),
        slug: "sliderforthewin-looped-qwen4-35b-a3b".into(),
        title: "Looped-Qwen4-35B-A3B".into(),
        summary: "Pure-recurrence sidecar.".into(),
        kind: "sidecar".into(),
        license: "MIT".into(),
        tags: vec!["looped-transformer".into()],
        version: 1,
        target_profile: "fp8".into(),
        changelog: "Initial import.".into(),
        files: vec![
            PatchArtifact {
                name: "loop_adapter_mlx.safetensors".into(),
                role: "source".into(),
                sha256: "a".repeat(64),
                size_bytes: 100,
                locators: vec![],
            },
            PatchArtifact {
                name: "loop_adapter_mlx.json".into(),
                role: "source".into(),
                sha256: "b".repeat(64),
                size_bytes: 50,
                locators: vec![],
            },
            PatchArtifact {
                name: "ckpt_best_alesha_v3.safetensors".into(),
                role: "source".into(),
                sha256: "c".repeat(64),
                size_bytes: 200,
                locators: vec![],
            },
            PatchArtifact {
                name: "ckpt_best_alesha_v3.json".into(),
                role: "source".into(),
                sha256: "d".repeat(64),
                size_bytes: 60,
                locators: vec![],
            },
        ],
        added_unix: 0,
        highlight: None,
    };

    assert!(sidecar.has_sidecar());
    assert!(!sidecar.has_peft());
    assert!(!sidecar.has_gguf());
    assert!(!sidecar.has_replacement());
    assert_eq!(sidecar.format_badges(), vec!["sidecar"]);
    assert_eq!(PullFormat::parse("sidecar").unwrap(), PullFormat::Sidecar);

    let selected = select_artifacts(&sidecar, PullFormat::Auto, true);
    assert_eq!(selected.len(), 4);

    let llama_plan = plan_launch(
        EngineKind::LlamaCpp,
        &sidecar,
        Some(Path::new("/models/qwen4-cooler")),
        None,
        Some(Path::new("/patches/looped")),
    );
    assert!(!llama_plan.display_command.contains("--lora"));
    assert!(llama_plan.display_command.contains("sushi serve"));
    assert!(
        llama_plan
            .display_command
            .contains("--loop /patches/looped")
    );

    let vllm_plan = plan_launch(
        EngineKind::Vllm,
        &sidecar,
        Some(Path::new("/models/qwen4-fp8")),
        None,
        Some(Path::new("/patches/looped")),
    );
    assert!(!vllm_plan.display_command.contains("--enable-lora"));
    assert!(vllm_plan.display_command.contains("VLLM_LOOPED_CKPT="));
    assert!(
        vllm_plan
            .display_command
            .contains("ckpt_best_alesha_v3.safetensors")
    );
    assert!(vllm_plan.requires_custom_runtime);
    assert!(vllm_plan.executable.is_none());

    // MemT sidecar must NEVER auto-exec stock llama-server and must emit --memt + warning.
    let memt = CatalogPatch {
        base: "Qwen/Qwen3.8-27B".into(),
        slug: "kabe0515-memt-qwen3-8-27b".into(),
        title: "MemT v2".into(),
        files: vec![
            PatchArtifact {
                name: "memtv2.safetensors".into(),
                role: "source".into(),
                sha256: "a".repeat(64),
                size_bytes: 100,
                locators: vec![],
            },
            PatchArtifact {
                name: "memtv2_ckpt.json".into(),
                role: "source".into(),
                sha256: "b".repeat(64),
                size_bytes: 50,
                locators: vec![],
            },
            PatchArtifact {
                name: "memt.gguf".into(),
                role: "derived".into(),
                sha256: "c".repeat(64),
                size_bytes: 100,
                locators: vec![],
            },
        ],
        ..sidecar
    };
    assert!(memt.has_sidecar());
    assert_eq!(memt.format_badges(), vec!["sidecar"]);
    assert!(
        memt.runtime_requirement()
            .unwrap()
            .contains("llama.cpp-memt")
    );
    let memt_gguf_selected = select_artifacts(&memt, PullFormat::Auto, true);
    assert_eq!(memt_gguf_selected.len(), 1);
    assert_eq!(memt_gguf_selected[0].name, "memt.gguf");
    let memt_plan = plan_launch(
        EngineKind::LlamaCpp,
        &memt,
        Some(Path::new("/models/qwen38-q4.gguf")),
        None,
        Some(Path::new("/patches/memt")),
    );
    assert!(memt_plan.requires_custom_runtime);
    assert_eq!(
        memt_plan.managed_runtime_id.as_deref(),
        Some("llama-cpp-memt")
    );
    assert!(
        memt_plan
            .display_command
            .contains("--memt /patches/memt/memt.gguf")
    );
    assert!(!memt_plan.display_command.contains("--lora"));
}

#[test]
fn isolated_managed_runtimes_coexist_with_stock_engines_and_require_explicit_consent() {
    use weightspace_tools::engines::plan_launch_with_paths;
    use weightspace_tools::registry::{CatalogPatch, PatchArtifact};
    use weightspace_tools::runtimes::{
        InstallStrategy, detect_managed_runtime, find_spec, format_consent_card,
        isolated_binary_path, resolve_install_method,
    };

    let tmp = tempfile::tempdir().unwrap();
    let paths = AppPaths {
        config_file: tmp.path().join("registries.toml"),
        cache_dir: tmp.path().join("cache"),
        data_dir: tmp.path().join("data"),
    };

    // 1. Provenance & explicit consent card must display author, upstream repo, verified fork, pin, and non-overwrite guarantee.
    let memt_spec = find_spec("llama-cpp-memt").unwrap();
    let method = resolve_install_method(memt_spec, InstallStrategy::Auto, true).unwrap();
    assert_eq!(method, "homebrew");
    let card = format_consent_card(memt_spec, method, &paths);
    assert!(card.contains("kabedayo / kabe0515"), "{card}");
    assert!(
        card.contains("https://github.com/kabedayo/llama.cpp-memt"),
        "{card}"
    );
    assert!(
        card.contains("https://github.com/relux-works/llama.cpp-memt"),
        "{card}"
    );
    assert!(
        card.contains("60a5fc4429b6b61f9dc1ad9186e2232f8d21ce0c"),
        "{card}"
    );
    assert!(card.contains("relux-works/tap/llama-cpp-memt"), "{card}");
    assert!(
        card.contains("NEVER overwrites stock `llama-server`"),
        "{card}"
    );

    // 2. Side-by-side coexistence: installing isolated `llama-server-memt` in WEIGHTSPACE_DATA/runtimes/
    //    activates `executable: Some(isolated_bin)` for MemT sidecars without touching stock `llama-server`.
    let memt_patch = CatalogPatch {
        registry: "local".into(),
        registry_root: tmp.path().to_path_buf(),
        registry_kind: RegistryKind::Local,
        registry_url: tmp.path().display().to_string(),
        registry_pin: None,
        base: "Qwen/Qwen3.8-27B".into(),
        slug: "kabe0515-memt-qwen3-8-27b".into(),
        title: "MemT v2".into(),
        summary: "MemT persistent memory sidecar.".into(),
        kind: "sidecar".into(),
        license: "Apache-2.0".into(),
        tags: vec!["memt".into()],
        version: 1,
        target_profile: "bf16".into(),
        changelog: "Initial.".into(),
        files: vec![PatchArtifact {
            name: "memt.gguf".into(),
            role: "derived".into(),
            sha256: "c".repeat(64),
            size_bytes: 100,
            locators: vec![],
        }],
        added_unix: 0,
        highlight: None,
    };

    let isolated_bin = isolated_binary_path(memt_spec, &paths);
    fs::create_dir_all(isolated_bin.parent().unwrap()).unwrap();
    fs::write(&isolated_bin, "#!/bin/sh\necho fake-memt\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&isolated_bin).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&isolated_bin, perms).unwrap();
    }

    let status = detect_managed_runtime(memt_spec, &paths);
    assert!(status.installed);
    assert_eq!(status.binary_path.as_deref(), Some(isolated_bin.as_path()));
    assert_eq!(
        status.install_origin.as_deref(),
        Some("weightspace-isolated")
    );

    let plan_after = plan_launch_with_paths(
        EngineKind::LlamaCpp,
        &memt_patch,
        Some(Path::new("/models/qwen38-q4.gguf")),
        None,
        Some(Path::new("/patches/memt")),
        &paths,
    );
    assert_eq!(
        plan_after.executable.as_deref(),
        Some(isolated_bin.as_path())
    );
    assert!(plan_after.display_command.starts_with("llama-server-memt "));

    // 3. Isolated vLLM plugin wrapper gets `executable: Some(wrapper)` AND required env vars.
    let vllm_spec = find_spec("vllm-looped-qwen38").unwrap();
    let vllm_wrapper = isolated_binary_path(vllm_spec, &paths);
    fs::create_dir_all(vllm_wrapper.parent().unwrap()).unwrap();
    fs::write(&vllm_wrapper, "#!/bin/sh\necho fake-vllm-looped\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&vllm_wrapper).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&vllm_wrapper, perms).unwrap();
    }

    let looped_patch = CatalogPatch {
        base: "Qwen/Qwen4-35B-A3B".into(),
        slug: "sliderforthewin-looped-qwen4-35b-a3b".into(),
        files: vec![PatchArtifact {
            name: "ckpt_best_alesha_v3.safetensors".into(),
            role: "source".into(),
            sha256: "a".repeat(64),
            size_bytes: 100,
            locators: vec![],
        }],
        ..memt_patch
    };
    let vllm_plan = plan_launch_with_paths(
        EngineKind::Vllm,
        &looped_patch,
        Some(Path::new("/models/qwen4-fp8")),
        None,
        Some(Path::new("/patches/looped")),
        &paths,
    );
    assert_eq!(
        vllm_plan.executable.as_deref(),
        Some(vllm_wrapper.as_path())
    );
    assert!(
        vllm_plan
            .env
            .iter()
            .any(|(k, v)| k == "VLLM_LOOPED_CKPT" && v.contains("ckpt_best_alesha_v3.safetensors"))
    );
    assert!(
        vllm_plan
            .env
            .iter()
            .any(|(k, v)| k == "VLLM_LOOPED_NUM_PASSES" && v == "3")
    );

    // 4. CLI `wsp runtime list --json`, `wsp runtime info llama-cpp-memt`, and explicit consent refusal in non-TTY.
    let bin = env!("CARGO_BIN_EXE_wsp");
    let run_wsp = |args: &[&str]| {
        Command::new(bin)
            .args(args)
            .env("WEIGHTSPACE_CONFIG", &paths.config_file)
            .env("WEIGHTSPACE_CACHE", &paths.cache_dir)
            .env("WEIGHTSPACE_DATA", &paths.data_dir)
            .output()
            .unwrap()
    };

    let list = run_wsp(&["runtime", "list", "--json"]);
    assert!(
        list.status.success(),
        "{}",
        String::from_utf8_lossy(&list.stderr)
    );
    let list_json: serde_json::Value = serde_json::from_slice(&list.stdout).unwrap();
    assert_eq!(list_json.as_array().unwrap().len(), 6);

    let info = run_wsp(&["runtime", "info", "llama-cpp-memt"]);
    assert!(
        info.status.success(),
        "{}",
        String::from_utf8_lossy(&info.stderr)
    );
    let info_out = String::from_utf8_lossy(&info.stdout);
    assert!(info_out.contains("kabedayo / kabe0515"), "{info_out}");
    assert!(
        info_out.contains("relux-works/llama.cpp-memt"),
        "{info_out}"
    );
    assert!(info_out.contains("weightspace-isolated"), "{info_out}");

    // Non-interactive `wsp runtime install` MUST refuse without `--yes` after displaying consent card.
    let install_no_tty = run_wsp(&["runtime", "install", "llama-cpp-memt"]);
    assert!(!install_no_tty.status.success());
    let stderr = String::from_utf8_lossy(&install_no_tty.stderr);
    assert!(stderr.contains("kabedayo / kabe0515"), "{stderr}");
    assert!(stderr.contains("explicit consent required"), "{stderr}");
}
