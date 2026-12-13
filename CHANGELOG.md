# CastleArq Core changelog

## 0.10.0

- Added the native Model Hub HTTP workflow for public Hugging Face GGUFs,
  including paginated discovery, exact selection, planning and verified
  acquisition with progress, cancellation and eligible partial recovery.
- Added verified acquisition and registration of split GGUF sets. Split
  inference remains pending.
- Extended observed HTTP chat admission to individual GGUFs without a
  model-specific launch profile. The tested Vulkan profiles use llama-server
  build 10666 and Intel Arc Pro B70, with up to 16,384 effective tokens in
  the accredited 27B profile.
- Accredited OpenVINO GenAI over native HTTP for Qwen3-4B INT4 on Intel Arc
  Pro B70, with effective device evidence and available runtime telemetry.

See the [0.10.0 release notes](RELEASE-NOTES.md) for scope and limitations.

## 0.9.0

The Linux CLI, native HTTP service, managed inventory and execution admission
retain their existing defaults. Legacy remains the default profile.

### Experimental opt-ins

- Native observed GGUF sessions can stream SSE. A separate OpenAI-style
  loopback adapter authenticates requests with a local Bearer token. Direct
  resident mode keeps one verified slot and sanitizes it before reoffer.
- Bounded tool calling supports a single structured call and continuation
  with a client-supplied result. Core validates the exchange and leaves
  dispatch to the client. The SDK and controlled fixtures were exercised.
  Continue has scoped evidence for textual chat. Cline V23 remains pending.
- Resident fs-verity can replace repeated full-file hashing for an enrolled
  artifact, while preserving the four independent integrity checks. Full
  SHA-256 remains the default strategy. The protected measurement compared
  one turn per strategy on the pinned profile.
- Resident context is configurable. The automatic selector uses native
  memory estimates, and Core requires runtime confirmation of the requested
  slot before offering the model. The 16,384-token default is the largest
  effective context accredited. Larger contexts and end-to-end automatic
  selection lack real validation.
- In the resident adapter, a client can authorize omission of selected old
  rounds when the original request exceeds the context budget. Core recounts
  the retained input and leaves the client's original history intact. Omission
  loses information and provides no semantic summary. Two consecutive turns
  were verified at 16,384 tokens, with 14,335 tokens available for input when
  reserving 2,048 for output and one for the protocol.

### Scope and limitations

The resident campaign used Qwen3.8-27B Q4_K_M, llama-server build 10666 and
Vulkan0 on Intel Arc Pro B70 with 66/66 offload. General compatibility with
OpenAI clients, other models and other hardware has not been established.
BUG-002 remains open. The historical cause of the P2 rejection remains
undetermined. See the [HTTP contract](docs/http-api.md) and
[runtime evidence](docs/runtime-compatibility.md).

## 0.8.0

Source candidate with frozen functional scope. Legacy remains the default.
The Debian target is `castlearq-core 0.8.0-1` with distribution `UNRELEASED`.

### Observed GGUF chat

- Local diagnostics distinguish message UTF-8 bytes, the HTTP request body,
  confirmed turn and operation-ID limits, invalid or oversized restored
  history, rendered input tokens, the generation reserve, a runtime context
  rejection and an unavailable token count. Public response contracts are
  preserved in the validated scope.
- The default remains 4096 UTF-8 bytes per user message. An observed GGUF
  instance can opt into up to 65536 bytes for new and restored user messages.
  The transport and rendered-context guards still apply independently.

### Experimental opt-ins

- The prolonged generation pilot configures a ceiling from 1023 to 2048
  tokens and a 240-second operation deadline. The generation exchange is
  bounded to 175 seconds. Each operation requires a canonical UUID v4.
  A 120-second receipt can have at most one successor issued after fresh
  verification. Revocation is independent of the generation worker,
  confirmation is atomic, and unconfirmed cleanup can quarantine the owned
  runtime slot.
- `model_default` preserves template behavior. `direct` sends the JSON boolean
  `enable_thinking=false` using identical rendering options for counting and
  generation. The session policy is immutable. The pilot requires the pinned
  Qwen 3.8 27B Q4_K_M, llama.cpp build 10666, Vulkan0 on the verified Intel Arc
  Pro B70 and an explicit 16384-token slot. `direct` also verifies the pinned
  template and parser/render libraries.
- OpenVINO, point inference and routes outside the pilot retain the previous
  contracts. See the [configuration and eligibility guide](docs/http-api.md#observed-gguf-chat-configuration).

### Known limitations

- **BUG-002 remains open.** The model can exhaust the budget without visible
  text. Core rejects the result. `direct` mitigated this symptom in two
  synthetic Python tasks, with results scoped to those prompts and the
  verified combination.
- Coding quality depends on the model and task. One refactoring passed 6/6
  isolated checks. The generated-code sample in CA-M02.11 Cierre-04 passed
  syntax and signature checks. Its functional quality remains undetermined.
  The manual 7/7 control verified the evaluator's restricted f-string support.
- CA-M02.11 retained partial traceability after a host restart. Five generation
  submissions were verified and three additional possible submissions were
  reserved conservatively against the campaign limit.
- The local HTTP interface has no streaming, OpenAI-compatible API, validated
  Cline or Continue integration, or automatic conversation compaction.
  Experimental eligibility is limited to the pinned profile. Admission and
  verification can add substantial latency. Renewal preserves authorization
  while valid and a generation can still time out.

## 0.7.1

Maintenance acceptance status is `RELEASE_READY_WITH_KNOWN_LIMITATIONS`.
This source is prepared for packaging and publication validation.

### Fixes

- **FIX-001.** Core closes the partially initialized HTTP server socket when
  construction fails, preserves the original `EADDRINUSE` error and leaves
  the supplied chat registry intact.
- **FIX-002.** Observed GGUF generation emits structured local diagnostics
  with a correlation ID for each attempt and separate events for the primary
  failure and any subsequent cleanup failure. The observed `POST /v1/run`
  transport and response protocol failure branch uses a sanitized fixed message
  while preserving HTTP 503, `EXECUTION_FAILED` and the JSON schema.
- **FIX-003.** Set `--observed-chat-generation-timeout-seconds 60` on
  `castlearq serve` with the observed GGUF configuration to opt into an
  extended HTTP exchange deadline for observed GGUF chat. The accepted range
  is 45–75 seconds. The default of 45 seconds keeps the existing socket
  timeout. Values from 46 to 75 apply a single monotonic deadline to the
  generation exchange. Authorization, counting, final verification and
  cleanup contribute separately to total turn time. Receipt validity remains
  120 seconds and the generation limit remains 1022 tokens.

See the [complete 60-second configuration example](docs/http-api.md#observed-gguf-chat-generation-timeout).

### Known limitations

- **BUG-002 · Open.** Models with separated reasoning can exhaust their
  generation budget without returning visible text. This occurred with
  64 tokens in one run and with 1022 tokens in a separate run. Core continues
  to reject those responses. Automatic retries and reasoning changes are
  outside this maintenance release.
- **BUG-003 · `MITIGATION_VALIDATED — PROFILE SPECIFIC`.** The opt-in
  60-second setting accepted a valid generation exchange of 47.099 seconds
  on Qwen 3.8 27B Q4_K_M, Intel Arc Pro B70, Vulkan0 and llama.cpp build
  10666, at 4096 context and a budget of 1022 tokens. The internal cause
  of the historical timeouts remains undetermined. Other prompts and
  profiles can still time out. The default remains 45 seconds.
- Response quality depends on the model. R3 confirmed both short FastAPI
  requests at the HTTP level and both programming turns in the same session.
  The requested directory structure in the short FastAPI responses and the
  preservation of all three assertions in the programming responses remain
  unverified.

### Validation

- **Ordinary test suite.** 3639 tests and 3045 subtests passed, 4 tests were
  skipped and 0 failed. Receipt-expiry boundaries, correlation, cancellation
  races and cleanup paths were exercised with deterministic fixtures.
- **Real hardware.** Qwen used 66/66 layers on Vulkan0 in the tested profile.
  A valid HTTP generation exchange exceeded 45 seconds. Active cancellation
  completed in 5.22 seconds and server shutdown during generation completed
  in 5.33 seconds. The isolated activity left no processes or listeners behind.

### Debian metadata

The repository's `docs/release/v0.7.1-debian-changelog` declares
`castlearq-core 0.7.1-1` as `UNRELEASED`. The validated CA-09 recipe is
in `castlearq-core_0.7.0-1.debian.tar.xz` from the prior release, outside
the Core source tree. Its SHA-256 is
`1c7d18092c3c5bc65220968bdc7ed8fc91498c972331cd1be7e41847d5a96bd5`.
Use the prepared changelog as `debian/changelog` in the verified Debian
staging tree during the packaging phase.

## 0.7.0 · Independent Core candidate

- Observed GGUF CPU and validated Intel Vulkan profiles support managed artifact identity, compatibility evaluation, strict admission and point inference.
- Live HTTP sessions support explicit GGUF context offers, cancellation, restoration and the R1 reopening fix. Reopening requires fresh admission. Runtime metrics are available where the backend supplies them.
- OpenVINO CPU supports cooperative cancellation and native metrics where available. OpenVINO GPU stays experimental and outside the public support scope.
- Core recognizes `qwen35` after verified Vulkan loading on the tested, pinned llama.cpp build. The 27B artifact generated at 2048 and 4096. One practical turn at 2048 returned 503 with its cause unresolved.
- Publish Core package documentation, offline installation instructions and an observed CPU quick start. Core includes no external runtimes or models.
- The Core-only release verification links successful CI to the exact wheel and sdist for the tagged commit. The version is a local candidate. Desktop and Snap remain outside its distribution scope.

See [installation and the CPU quick start](README.md) and [validated compatibility profiles](docs/runtime-compatibility.md).

Historical entries below describe their own source and verification state.

## 0.6.2 - Unreleased

### Added

- **Artifact integrity persistence**: SHA-256 hashes of imported artifacts are now persisted (commit 349f7bb)
- **Explicit runtime backend selection**: Added capability to explicitly select and validate runtime backends (commit 4b7bfaf)
- **Backend-aware runtime version validation**: Runtime version validation is now backend-aware (commit 153e029)
- **SYCL runtime capability detection**: Experimental SYCL runtime detection added (commit 97ef1ef)
- **SYCL experimental support**: Experimental SYCL backend support added (commit de53f3b)
- **Artifact format in JSON CLI output**: JSON CLI output now includes artifact format information (commit 6e71213)
- **OpenVINO IR artifact support**: Added support for importing IR artifacts, validating them, and using them through inference service and chat/API integration (commit 54e086c)
- **Local OpenVINO model conversion**: Experimental local model conversion support to OpenVINO format (commit 6276721)
- **OpenVINO artifact chat sessions**: Experimental OpenVINO artifact chat session support added (commit 00e03dc)

### Changed

- **SYCL runner dispatch**: Integrated SYCL runner dispatch into run service (commit 3cca47b)
- **Runtime module unification**: Unified execution preparation and runner construction (commit 5708068)
- **Artifact backend contracts**: Enhanced artifact backend contract validation (commit 4e4eee2)
- **OpenVINO service lifecycle**: Improved OpenVINO service lifecycle management (commit 47a3f11)
- **Artifact import flow**: Strengthened artifact integrity enforcement during import and execution (commit a89fbf8)

### Fixed

- **OpenVINO GenAI export compatibility**: Corrected the task configuration used for GenAI exports (commit 20a4bd4)
- **Empty OpenVINO model XML rejection**: Rejection of empty model XML files during import (commit d592763)
- **Imported content identity**: Separated imported content identity from SHA-256 declaration (commit 360a47b)

### Experimental

- **SYCL backend**: Experimental SYCL runtime capability detection and dispatch capabilities
- **OpenVINO integration**: Experimental OpenVINO capabilities including local model conversion, IR artifact import, validation and manifest resolution, and inference / chat sessions

### Known Limitations

- SYCL functionality requires compatible hardware, drivers, and SYCL runtime components
- OpenVINO functionality remains experimental and not yet part of the stable runtime interface

---
*Release verification completed successfully with 65 focused tests passing. Wheel and source distribution SHA-256 integrity verified. Environment isolation confirmed.*
