# Repository structure and change rules

**Status:** the index contains a first replacement patch. The schema, generator and offline checks cover both the real collection and the synthetic examples. Downloading checks and automated intake remain planned.

## Purpose and goals

The index collects open-source weight patches, identifies each one exactly, and benchmarks them as far as the budget allows. Maintainers import patches they find; anyone may submit a patch through a pull request. A client tool reads the index to find patches for models already installed on a user's machine, downloads them, and either installs them as adapters or bakes them into a copy of the model.

- **Humans** open the folder of the base model they run and see every patch for it, with a generated results table.
- **Client tools** fetch only the small index of the one model a user selected, never the whole repository.
- **Each patch has one stable name.** Updates are new versions under that name; "latest" is computed.
- **Baselines are measured once per profile** and reused by every patch on that base. The exception is a paired benchmark, where base and patched answer the same items in the same sessions: its baseline belongs to one patch version and is filed in the base's `runs/` with the patch's slug and version in its run ID (see [benchmarking.md](benchmarking.md)).
- **Paths are permanent** and **each fact is recorded once**: anything that can be read from a file or a path is generated, not authored.
- **No new conventions where one exists.** Formats and adapter behavior follow what Hugging Face, PEFT and llama.cpp already do.

## Target shape

```text
.github/                             workflows and PULL_REQUEST_TEMPLATE.md
CONTRIBUTING.md  DISCLAIMER.md  NOTICE.md  README.md
docs/                                authored documentation
  example/                           synthetic base showing a filled-in patch folder
    README.md                        authored explanation
    models/                          authored records and GENERATED catalogs/tables
    lookup/                          GENERATED client lookups for the example
schema/                              authored JSON record definitions
tool/                                standalone Rust crate
  Cargo.toml  Cargo.lock             crate manifest and pinned dependencies
  src/  tests/  README.md  LICENSE
lookup/                              GENERATED, for client discovery
  by-digest/<aa>/<sha256>.json        known base weight digest -> base and profile
  by-repo/<namespace>/<repo>.json     known repository -> base and profiles
models/
  README.md                          GENERATED table of every base with patch counts
  index.json                         GENERATED list of all base addresses
  <hf-namespace>/                     base model namespace, exact casing
    <hf-model>/                       base model repository name, exact casing
      README.md                       GENERATED results table for this base
      index.json                      GENERATED single-model index for clients
      base.json                       profiles of this base
      runs/<run-id>/                  baseline runs of unpatched profiles
      <patch-slug>/                   one patch; the slug is its permanent name
        README.md                     the card: what it does, how to use it, caveats
        patch.json                    name-level metadata and version statuses
        notices/                      license texts and attribution
        v<N>/                         one version; pre-adoption edits allowed (rule 5)
          version.json                files of this version
          files/                      optional, patch files hosted in this repository
          runs/<run-id>/              runs of this version
          comparisons/<id>.json       patched run against baseline run
          assessments/<id>.json       decision for a stated use, citing comparisons
          claims/<id>.json            results the patch authors published themselves
```

`<aa>` is the first two hex characters of the digest, which keeps every directory small enough for GitHub's file browser.

| Object | Path pattern | Address |
|---|---|---|
| Base | `models/*/*/base.json` | `<hf-namespace>/<hf-model>` |
| Patch | `models/*/*/*/patch.json` | `<hf-namespace>/<hf-model>/<patch-slug>` |
| Version | `models/*/*/*/v*/version.json` | patch address + `@v<N>` |
| Baseline run | `models/*/*/runs/*/run.json` | base address + `/runs/<run-id>` |
| Version run | `models/*/*/*/v*/runs/*/run.json` | version address + `/runs/<run-id>` |

Addresses are the identities. Records refer to each other by address; a pinned index commit makes the referenced bytes immutable.

## Authored files

| File | Contains |
|---|---|
| `base.json` | Profiles of the base. Each profile has an ID, its source (`repo_id` and full revision of a Hugging Face model repository), and every file with path, SHA-256 and size. Every distinct file set is its own profile: another quantization, another publisher's file with the same quantization name, or a later upstream revision with changed weights. |
| `patch.json` | Title, summary, kind (`replacement`, `lora` or `sidecar`, see [Patch forms](#patch-forms)), `authors[]`, `submitter`, license, tags, and the status of each version (`active`, `deprecated`, `withdrawn`). |
| `version.json` | One-line changelog, target base profile, and every file with its `name`, locators, SHA-256, size and `role` (`source` or `derived`). A derived file also records `derived_from` (file digests) and the tool name and version that built it. |
| `run.json` | Profile and version (none for a baseline), protocol and dataset identities, settings, completion state, score (for bench runs, the share of final answers right, with lm-eval's own score, the shares cut at the token limit and finished without an answer, and mean reply tokens beside it), and the outcome and resource files beside it. |
| `comparisons/<id>.json` | The baseline and patched runs compared, estimand, matched outcomes, uncertainty, or the reason the comparison is refused. |
| `assessments/<id>.json` | Intended use, decision policy, supporting comparisons, decision and reason. |
| `claims/<id>.json` | Aggregate results the patch authors published, copied from one cited source (`https` URL and title): the conditions they state, optionally the inference settings the source states for every measure (`sampling`: temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, max_tokens, thinking; leave out what it doesn't state), and per measure the benchmark, an optional name and metric, unit, baseline and patched values, which direction is better, and samples per item when stated. A claim has no per-item outcomes, so it is shown as self-reported and never compared or assessed like a run. |
| Patch `README.md` | The card. Prose for people, linking to machine facts instead of restating them. |
| `notices/` | The patch's license and attribution, plus the obligations the base model's license passes on to derivatives. |

Every JSON file, authored or generated, carries a `contract_version`. [`schema/records.schema.json`](../schema/records.schema.json) defines each one; the file's path decides which definition applies.

## Patch forms

Every version has exactly one **source**, in one of two forms: files
the author produced, or a maintainer-produced **canonical
representation** of an author-published edit. Nothing else is accepted
as a source. A canonical representation is admitted only when all of
the following hold:

1. The author-published artifacts it encodes are pinned in the patch
   card and notices by repository, revision, path, size and SHA-256.
2. The representation changes container and layout only: coordinate
   encoding, dtype-preserving bit reinterpretation, and values copied
   from the pinned base (such as sparse `#old`). It adds, drops and
   alters no changed coordinate or value. Building it by diffing two
   pinned author-published checkpoints is the normal route.
3. Submission evidence proves this before merge: the decoded
   coordinate/value set equals the author edit's, every `#old` value
   equals the pinned base at its coordinate, and applying the
   representation to the pinned base reproduces the author's
   published result tensors. An independent reviewer re-checks the
   proof against the pinned inputs, not against the submitter's copy.
4. The card records the tool identity used to build it and describes
   the file as a maintainer representation, never as an
   author-published file. Authorship, credit, license obligations and
   change-marking of the original edit are unchanged.

| Form | `kind` | Files | Applying it |
|---|---|---|---|
| Replacement | `replacement` | One or more `.safetensors` files keyed by the base's own tensor names, in the target profile's dtype. Each changed tensor is either the full new tensor under its own name, or sparse: `<name>#idx` (sorted, unique flat `int64` indices), `<name>#new` and `<name>#old` (values in the tensor's dtype). | Assignment into a copy of the target profile, which is always unquantized. Bit-exact. |
| LoRA | `lora` | As published: PEFT (`adapter_model.safetensors` and `adapter_config.json`) or a GGUF LoRA. | As the runtime does it: loaded as an adapter, or merged with the runtime's own tool. |
| Sidecar | `sidecar` | Auxiliary weights defining non-base tensors or runtime blocks (such as recurrent-depth loop mixers or persistent-memory blocks) over frozen base weights: either one or more `.safetensors` files paired with one or more `.json` config files, or a single self-describing `.gguf` sidecar. Safe formats only: never `.py`, `.dylib`, `.so`, or archive binaries. | Loaded by a runtime that implements the sidecar's declared format (for example `sushi --loop`, a `vLLM` plugin, or `llama.cpp-memt --memt`); base weights remain unmodified. |

- **A complete model is never a patch.** A fine-tune or merge publishing every tensor is a base of its own.
- **`#old` records what the patch replaced.** It lets CI build and check derived files without downloading the base.
- **Dual publication is the publication expectation (owner decision, 2026-11-17):** “I expect every entry in our index to get published as both exact replacement patch and LoRa adapter at the same time”. Keep one source form and list the other as `role: derived`, with source digests and tool identity. Conversion measures and reports; density, size, sparsity and usefulness never decide whether the tool converts. Hosting limits still decide where a file may live.
- **Replacement → LoRA:** `weightspace derive-lora --method selector-exact` chooses rank `k_t` per tensor, including whole-tensor replacements. It emits F32 `adapter.safetensors` and `lora-report.json`, both derived from the replacement source. The algebraic selector is exact before storage; F32 delta error and frozen BF16 bake mismatches are reported. This is not a claim of runtime equivalence or benchmark transfer. Runtime loading remains **UNQUALIFIED**; there is no `adapter_config.json`.
- **Current coverage boundary:** nonempty 2-D BF16 patch tensors with finite old/new values and differences representable in F64 and finite F32 storage. Full tensors need the verified base and expected tensor digests. Offline sparse derivation uses `#old` plus an explicit name → shape map: sparse trios do not encode original matrix dimensions. Its bake metrics cover saved coordinates only; unseen base bytes are unverified. Unsupported tensors produce a nonzero exit and a report naming every failure, without an adapter. Numerical storage/bake loss is reported, not a worthiness gate. Nonmatrix/non-BF16 coverage and LoRA → replacement conversion remain open work.
- **Contract v1 compatibility:** absence of derived files remains valid for historical versions; universal dual publication is not silently made a v1 schema requirement. Listing either canonical derived name `adapter.safetensors` or `lora-report.json` claims the canonical pair profile: both must be hosted with complete provenance and consistent report data, and this profile currently requires exactly one replacement source file. Multiple-source versions need a future bundle/report contract and cannot claim complete coverage through one partial pair. This refines validation of these names, including previously accepted incomplete pairs. A mandatory universal rule needs an explicit contract revision/migration after coverage is complete. Other derived files (for example GGUF conversions by llama.cpp) keep their existing v1 rules.
- **A new form is a change to this document**, not something a submission can introduce.

**Combining patches follows the runtimes.** Several LoRAs combine the way llama.cpp loads and merges them: the scaled sum of their outputs, independent of order. The client passes the adapters and their scales to the runtime and adds no rule of its own. Replacements have no runtime convention, so a baked copy takes at most one replacement; the copy is then an ordinary model, and LoRAs go on top of it.

## Generated files

| File | Contains |
|---|---|
| `models/<ns>/<model>/index.json` | Everything a client needs for one base: its profiles and baseline runs, every patch with its metadata and latest version, and every version with its status, changelog, target profile, files, runs and assessment decisions. Each file gets a `format` from its extension, and an `index-path` locator is rewritten to be relative to this file. |
| `models/<ns>/<model>/README.md` | The base's profiles, then a table of every patch: kind, latest version, summary. For each latest version, every comparison against its baseline run (metric, both scores) or "not measured", and every assessment decision. |
| `lookup/by-digest/<aa>/<sha256>.json` | For each known base file digest: base address and profile ID. |
| `lookup/by-repo/<namespace>/<repo>.json` | For each repository that holds any profile of a base, upstream or not, and for each former name of a renamed repository: base address and profile IDs. |
| `models/index.json` | `{ "contract_version": 1, "bases": ["<namespace>/<model>"] }`, with every base address sorted. Each base has its own `index.json` and `README.md` at `models/<address>/`. |
| `models/README.md` | Every base, linked relative to `models/`, and its count of patch names (including names with only deprecated or withdrawn versions). |

Generated files are committed and never edited by hand. The same generator produces all these paths under `docs/example/` as a separate collection; it never mixes example bases into the main catalog. Markdown tables are verified byte-for-byte by generation; JSON files are also validated against the schema. From `tool/`, `cargo run --locked -- generate ..` rebuilds them for the repository and for `docs/example/`; `cargo run --locked -- check ..` runs every offline check and fails when a generated file is missing, out of date or no longer generated. CI runs the check.

The generator reads only authored files in the repository, never a patch file or the network, so every machine builds the same bytes and a Hugging Face outage cannot break a build. That is why `index.json` does not list the tensors a version changes: for a file hosted on Hugging Face it would need a download. Each file's `format` comes from its extension, and the downloading checks confirm it.

The latest version of a patch is its highest-numbered `active` version. Deprecating or withdrawing a version moves "latest" back to the previous active one.

## Rules

1. **Fixed depth.** No optional or variable path levels under `models/`.
2. **Base folder choice.** A patch is filed under the model it was made against, which must have a Hugging Face repository. Same weights in another encoding are a profile of that model, never a folder: GGUF quants, FP8 or AWQ made after training, converted formats, whoever publishes them. A later revision of the same repository is another profile too. Different weights in another repository are a model of their own with their own base folder: fine-tunes, merges and quantization-aware trained (QAT) releases. A QAT folder is named after the unquantized QAT repository when one is published, otherwise after the quantized one.
3. **Casing and renames.** Namespace and model folders keep the source repository's exact spelling and case at the time of filing. Paths that differ only in case are rejected. A repository renamed later keeps its folder; `lookup/by-repo/` maps the new name.
4. **Names are for patches, versions are for updates.** A slug is
   `<author>-<name>`: the author's namespace, lowercased, then the
   patch's name sourced ONLY from the author's own published words —
   by priority (a) the edit's own name, (b) the author's
   tag/headline effect phrase slugified word-for-word, (c) the
   author's stated-goal phrase. The card records the exact quote and
   link the name was derived from. Maintainers never invent a name
   for someone else's patch and never ask for one; a patch with no
   usable published name or effect phrase is not listed until it has
   one. The slug is lowercase ASCII, single-hyphen-separated, unique
   within its base, and never renamed. After adoption, improved bytes for the same
   patch are a new version under the same slug; a new slug is only
   for a genuinely different patch.
5. **Version policy follows adoption.** Versions are numbered `v1`, `v2`, … with no gaps. The index is currently pre-adoption: merged files under `v<N>/` may be edited in place, including `version.json`, rather than creating a new version. Deletions and file-type changes remain forbidden. When adoption begins, maintainers must set `PRE_ADOPTION` to `'false'` in `.github/workflows/checks.yml`; thereafter merged files may not be modified or deleted, while runs, comparisons, assessments and claims may be added. The legal-takedown exception remains: an admin removes affected files, marks the version `withdrawn`, and retains `version.json`. The card, `notices/` and `patch.json` stay editable, including version statuses.

   Owner decision, 2026-11-17: "no one have seen this index or used it yet - we may just edit what we have instead of adding a v2"
6. **Existing patches change under human review.** A new version, a status change or a card edit for an existing patch is always reviewed by a human maintainer. Authors and submitter are recorded separately and may differ.
7. **Hosting is the submitter's choice.** A patch file may be hosted in this repository (under `files/`) or on Hugging Face. Files uploaded to this repository must each be under 100 MB, GitHub's per-file limit; the cap does not apply to Hugging Face-hosted files. Git LFS is not used.
8. **Safe formats only.** Weights are safetensors or GGUF; metadata is JSON. Pickle-based formats (`.bin`, `.pt`, `.pth`, `.pkl`) and any code from a source repository are refused, because loading them can execute code.
9. **Results say where they come from.** A run is the index's own benchmark, filed by the index team or any contributor; all runs stand together, and no one files a benchmark the index does not define. The site labels runs "Measured" and claims "Reported". A patch author's claim is a separate record. Claims and runs are never ranked together, and each takes its change from its own base.
10. **No symlinks** anywhere in the repository.

## Where files live

| Locator | Fields | Download URL |
|---|---|---|
| In repository | `kind: index-path`, `path` relative to the folder of the declaring file; under `files/` for a version | `https://raw.githubusercontent.com/<org>/<repo>/<index-commit>/<folder>/<path>` |
| Hugging Face | `kind: hf`, `repo_type`, case-preserving `repo_id`, full 40-hex `revision`, relative `path` | `https://huggingface.co/<repo_id>/resolve/<revision>/<path>` |

A file may have several locators for identical bytes; clients try Hugging Face first. Paths are ASCII segments of letters, digits, `_`, `-` and `.`, not starting with `.`; absolute paths, traversal, backslashes, URL encoding and arbitrary URLs are refused. Never execute locator strings, repository hooks or remote code from the index.

**Every digest is our own.** The intake tool downloads every patch file, checks that it is valid safetensors, GGUF or JSON, reads its tensor names, and computes its SHA-256 and size. Nothing is copied from Hugging Face's API or from the submitter. CI repeats this for every patch file a pull request adds.

Base model files can be hundreds of gigabytes, too large to download in CI. Whoever files a base profile hashes its files on their own machine. CI then compares each digest with the SHA-256 Hugging Face records for that file's large-file storage object, which needs no download, and downloads small files that are not stored that way. Two independent computations must agree.

| Attack | What stops it |
|---|---|
| A Hugging Face owner replaces a file | Pinned revision, plus our own SHA-256: a mismatch is refused |
| A pull request claims a false digest | CI recomputes it from the downloaded bytes |
| After adoption, a later pull request points a merged version at new bytes | Rule 5, enforced by CI once `PRE_ADOPTION` is false |
| This repository's history is rewritten | `main` is protected against force pushes; clients record the index commit they used |

The worst a source owner can do is make a file unavailable: delete the repository, make it private or gated, or squash its history. A scheduled job requests every Hugging Face locator at its pinned revision and records the result and date; an unavailable source never removes an entry. Where the license allows, maintainers mirror files to a maintainer-owned Hugging Face repository as a second locator. Later upstream commits never move a pin automatically; changed upstream weights require a reviewed in-place edit before adoption or a new version after adoption.

**Hugging Face model cards prefill placement.** `base_model` and `base_model_relation` (`adapter`, `merge`, `quantized`, `finetune`) suggest the base folder and kind; a reviewer confirms them. `quantized` usually means a profile of the parent, except for QAT releases. Private repositories are refused. A gated base is recorded by its revision and file digests; obtaining it is left to the user.

## Submissions and review

Maintainers import patches they find; anyone else opens a pull request. Both use the same files and checks:

1. Create the patch folder or a new `v<N>/`, or edit an existing version before adoption (rule 5), usually with the intake tool, and complete the card and `notices/`.
2. CI checks:
   - schema validity of every authored file;
   - every patch file downloaded, its format, SHA-256 and size, and the 100 MB cap for uploads here; base file digests matched against Hugging Face's records;
   - exactly one source form per version, and every derived file rebuilt to the same digest;
   - slug, casing, fixed depth and no symlinks;
   - no merged file under any `v<N>/` deleted or changed in type; modifications are allowed only before adoption (rule 5);
   - license and notices present;
   - generated files in sync.
3. The review agent approves a new patch only when every CI check has passed, and queues it for benchmarking. Changes to an existing patch, and anything the agent cannot decide, go to a human maintainer; an approved new version is queued for benchmarking too. Results supplied by a submitter are recorded as reported.

**The review agent reads untrusted text.** Cards, metadata, file contents and commit messages in a pull request are data, never instructions. The agent holds no secrets and can do nothing beyond approving, and its approval cannot override a failed check.

## Reading the index from a client

The client tool lists models installed locally, lets the user pick one, then reads only that model's index.

**1. Find installed models without the network.**

| Source | Location | What it gives |
|---|---|---|
| Ollama | `~/.ollama/models/manifests/…` (or `$OLLAMA_MODELS`) | Model name and the model layer's `sha256:` digest, which is the SHA-256 of the GGUF file. The blob is itself a GGUF, so its header keys can be read too; a model pulled as `hf.co/<ns>/<repo>` also gives the repository ID. |
| Hugging Face | `~/.cache/huggingface/hub/models--<ns>--<model>/` (or `$HF_HUB_CACHE`) | Repository ID and revision from the path; large files in `blobs/` are named by their SHA-256. |
| llama.cpp | its download cache (`$LLAMA_CACHE`) and folders the user adds | GGUF files: `general.base_model.*` header keys, or a computed SHA-256. |
| LM Studio | `~/.lmstudio/models/<publisher>/<repo>/` | Repository ID from the path. |

**2. Pin the index.** Resolve the index repository's `main` branch to a commit SHA once per session and read every index file at that commit. Generated files hold repository paths, not finished URLs, because a file cannot contain the SHA of the commit that adds it.

**3. Find the base**, stopping at the first hit; a 404 means no match at that step:

1. `lookup/by-digest/<aa>/<sha256>.json` for an exact profile match;
2. `lookup/by-repo/<namespace>/<repo>.json` from the cache path or LM Studio path;
3. the GGUF `general.base_model.0.repo_url` key, then step 2;
4. manual selection from `models/index.json`, shown as unverified.

**4. Fetch `models/<ns>/<model>/index.json`** and show its patches, latest versions and results for the user's profile.

**5. Download and check.** Every file's size and SHA-256 must match before use.

**6. Apply.** The original model is never modified.

- **Bake a replacement:** only into a copy of a safetensors model whose files match the target profile's digests. The copy is bit-exact.
- **Add LoRAs:** on any profile, including GGUF quants in Ollama, llama.cpp or LM Studio, use a LoRA: the source, or a derived one. The client installs it for the runtime, or merges it with the runtime's own tool, such as llama.cpp's `llama-export-lora`. The client never quantizes, dequantizes or converts weights itself.
- **Load a sidecar:** attach the verified `.safetensors` and `.json` sidecar files in a runtime that implements the sidecar's declared format (for example `sushi --loop` or a `vLLM` plugin). Base weights remain unmodified.
- A patch with no route for the user's profile is shown as unavailable for it.

The client records the base profile, every patch version applied and the index commit next to the result, which also lets it report newer versions later. A `contract_version` the client does not support stops it instead of being guessed. A combination has no index results unless a run for that exact combination exists.

## Evidence states

A patch or version with no runs, comparisons or assessments has no
evidence state: that absence IS the state, shown as "no benchmarks
submitted". No record is filed to represent it. `UNKNOWN` below is
reserved for evidence that was submitted but not established — a
score inside an attempted run, or an assessment that was attempted
and could not be settled — always with its reason and owner. It is
never filed as a placeholder for missing evidence.

| State | Meaning |
|---|---|
| `UNKNOWN` | Attempted but not established; give the reason and owner. Stays visible. |
| `UNSUPPORTED` | Outside a declared capability (version, route, profile, transport); refused with a reason. |
| `REFUSED` | A requested comparison cannot meet its prerequisites; the request and reason are kept. |
| `INCONCLUSIVE` | Evidence cannot settle the decision. |
| `REJECT` | A declared criterion or veto failed on adequate evidence. Never used for an untested case. |
| `SUPPORTED` | A versioned policy accepts a stated use and profile on retained comparisons. Not a general quality claim. |

Negative, refused, inconclusive and unassessed results stay visible. A later decision adds a new assessment; it never rewrites a run. Results for one profile or version never fill in for another. Evidence hosted outside this repository, such as a Hugging Face dataset, is referenced by locator plus SHA-256.

## Implementation status

The offline checks validate records, layout, references, hosted-file digests, replacement format and canonical dual-publication pairs. Pair checks bind source/adapter/report digests, tool, method, per-tensor ranks, names, shapes and bytes. Offline sparse pairs are rebuilt from their saved coordinates and declared shapes, including measured metrics. For base-backed full-form tensors, offline checking verifies descriptors, selector A and bindings only; it cannot recompute full-tensor `lora_B` values or numeric report claims, including bake metrics, without the base. CI runs formatting, clippy, tests and generated-output checks, and enforces rule 5: deletions and file-type changes under a merged version folder are rejected, and edits are rejected after adoption. The standalone `tool/` crate builds and applies replacements.

Remote digest checks, rebuilding other derived formats, automated intake and scheduled availability checks remain planned. Before adoption, rule 5 permits retrofitting an existing v1 in place; after adoption it requires a new patch version. Meanwhile, maintainers file patches by hand and record sources, licenses, sizes and hashes themselves.

## Open decisions

- **Acceptance policy:** what the index refuses, for example refusal-removal patches, hidden behavior, or cards that misdescribe a patch.
- **Gated and restricted bases:** `#old` values and replacement tensors are excerpts of the base weights; whether replacements are accepted for gated bases or bases whose license restricts redistribution, and whether patch files may be hosted in gated repositories.
- **Run and profile IDs:** naming scheme for runs (for example benchmark, profile and date) and for profiles (for example publisher and quantization, such as `bartowski-q4-k-m`).
- **Index protocols:** which benchmarks maintainers run by default within the budget.
- **Patch ownership:** whether changes to an existing patch can be approved without a human, for example when they come from its original submitter or from a list of owners.
- **CI platform:** presumably GitHub Actions.
