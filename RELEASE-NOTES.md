# CastleArq Core 0.10.0

## Model Hub and acquisitions

- Discover public Hugging Face repositories using paginated search. Inspect
  GGUF files, quantizations and complete split sets before choosing the
  exact filename and immutable commit SHA.
- Preview the acquisition, including the required disk space and memory
  estimates when sufficient metadata is available. Memory estimates use
  explicit assumptions about the selected profile and available metadata.
  Execution admission performs its own checks on the local artifact and runtime.
- Verify acquired bytes with SHA-256. Core records the local digest, declared
  provider checksum when available, source revision and artifact identity.
  A verified registered artifact can be reused without transferring it again.
- Observe phase and byte progress, request cancellation, and resume eligible
  partial transfers after restarting Core. Recovery across operations requires
  a declared SHA-256 and a valid HTTP Range response. Complete split GGUF sets
  can be acquired and registered with per-file verification.

## GGUF and OpenVINO inference

- The general observed HTTP chat profile can dynamically admit individual
  GGUF artifacts within the supported profiles. It can open sessions without
  a model-specific launch profile. Each request is subject to Core admission.
- The physical campaign verified llama-server build 10666 and Vulkan on an
  Intel Arc Pro B70. It verified session lifecycle, cancellation and timeout
  recovery. Effective context reached 16,384 tokens in the accredited 27B
  profile. Core exposes applicable context constraints and distinguishes
  output-budget exhaustion without visible content from an empty response.
- Core 0.9.0 already managed local OpenVINO IR artifacts and offered OpenVINO
  CPU execution. The 0.10.0 integration accredits the native HTTP route
  through OpenVINO GenAI on Intel Arc Pro B70 for the local Qwen3-4B INT4 IR.
  The tested combination used OpenVINO 2026.4.1 and OpenVINO GenAI 2026.4.1.0.
  The campaign confirmed the effective device and associated DRM activity.
  HTTP returns available telemetry. Unavailable measurements stay unknown.

## Native HTTP API

The native Model Hub contract serves search, repository inspection,
acquisition planning, submission, status and cancellation over loopback.
Desktop can use these routes and the native inference contracts. See the
[HTTP API reference](docs/http-api.md). Graphical workflows and preferences
belong to the separate Desktop release.

Core 0.9.0 already provided the CLI and native HTTP service, a managed local
inventory, local imports, admission, observed GGUF sessions and experimental
opt-ins for SSE, the OpenAI-style adapter, resident reuse, bounded tool
calling and fs-verity. Legacy remains the default.

## Public limitations

- Acquisition of split GGUF sets has fixture evidence. Split inference remains
  blocked pending accreditation.
- Effective contexts above 16,384 tokens and end-to-end automatic context
  selection still require real validation.
- Pre-download memory estimates are advisory. The runtime and local artifact
  must pass execution admission.
- External agent compatibility is limited to the profiles tested. The
  experimental OpenAI-style loopback adapter has scoped evidence for Continue
  text chat. Cline V23 and broader client compatibility remain pending.
- OpenVINO GPU evidence is scoped to the model, SDK, device and configuration
  exercised. Other combinations require their own evidence.
- Report performance metrics only where measured or returned by the runtime.
- fs-verity is an optional protected strategy for explicitly enrolled
  artifacts on a supported filesystem. Full SHA-256 remains the default.
  See the [runtime compatibility reference](docs/runtime-compatibility.md).
- The release CI matrix for CPython 3.11–3.14 is pending. The complete local
  validation uses CPython 3.14.8.
- DEB and APT updates are pending. Desktop follows a separate publication
  process, with P4A-01 still open.
