# Core HTTP API

Run `castlearq serve --host 127.0.0.1 --port 8000 --model-store "$STORE"` for the native API. It uses loopback HTTP without authentication or TLS. Use it from trusted local clients and stop it with Ctrl+C. The [experimental OpenAI adapter](#experimental-openai-adapter) is a separate listener configuration with a local Bearer token.

| Method and path | Contract |
| --- | --- |
| `GET /health` | Returns status and installed Core version |
| `GET /v1/models` | Logical model catalog |
| `GET /v1/artifacts` | Managed inventory, physical IDs and available capabilities such as `chat_vulkan`, where applicable |
| `POST /v1/run` | GGUF point inference. Requires `model_id` and `prompt`. Observed execution also requires explicit `backend`, matching `content_id` and positive integer `max_tokens` |
| `POST /v1/openvino/infer` | OpenVINO point inference. Send `model_id`, `artifact_id`, `content_id`, `device: "CPU"` or `"GPU"`, `prompt` and optional `max_tokens` up to 2048 |
| `POST /v1/chat/sessions` | Opens an admitted session and returns 201 with `session_id`, capabilities and applicable context limits |
| `GET /v1/chat/sessions/{id}` | Reads session status and confirmed turn count where available |
| `POST /v1/chat/sessions/{id}/turns` | Sends `prompt` and optional `max_tokens`. A fresh canonical UUID v4 in `operation_id` identifies a cancellable turn and is required in the experimental GGUF pilot. Success returns the response and confirmed turn count, with metrics when available |
| `POST /v1/chat/sessions/{id}/turns/stream` | Experimental native SSE for eligible observed GGUF pilot sessions. Send the same turn fields with `Accept: text/event-stream`. Text is provisional until the `commit` event. EOF without `commit` leaves the turn unconfirmed |
| `POST /v1/chat/sessions/{id}/cancel` | Send only the active `operation_id` where cancellation is supported. 202 is pending. 200 with `status: "cancelled"` is terminal |
| `DELETE /v1/chat/sessions/{id}` | Closes the session and releases its resources. Success returns 204, then lookup returns 404 |

JSON requests require `Content-Type: application/json`. Use the selected artifact's IDs from inventory. Inventory capabilities, passive evaluation and health are informational. Core evaluates and applies admission as part of the execution or session request. A local artifact can have verified bytes and lack sufficient evidence about architecture, backend or runtime compatibility. No separate client-side admission token is required.

## OpenVINO point inference evidence

A 200 follows artifact resolution, a successful admission and one GenAI generation.
On Linux with the Xe driver, `effective_device` identifies the GPU PCI address only
when one device's render/compute counters increase for the same Core process and
client during generation. Otherwise it is `unverified`. Optional
`runtime_metrics` fields are SDK observations scoped to `point_inference`.

## Observed Vulkan chat by registered artifact

On Linux, an operator can authorize one local llama-server and Vulkan device
for observed chat. Configure the executable hash, PCI address, ICD and Vulkan
plugin hash once for the server. Requests cannot override that configuration.

```bash
castlearq serve --host 127.0.0.1 --port 8000 --model-store "$STORE" \
  --llama-server "$RUNTIME_DIR/llama-server" --llama-server-sha256 "$SERVER_SHA" \
  --observed-vulkan-chat --observed-vulkan "$DEVICE" "$PCI" "$ICD" "$PLUGIN_SHA"
```

This mode is separate from the content-pinned observed profile and the Direct,
OpenAI and SSE pilots. It applies to the native chat session route. Ordinary
CPU and point inference routes retain their existing rules.

1. Read `GET /v1/artifacts`. A registered single GGUF can advertise
   `gguf_chat` with `status: "evaluation_pending"`, runtime family and version,
   `backend: "Vulkan"`, the configured `device` and its `device_fingerprint`,
   and `default_context_tokens`. The offer is informational and does not load
   the model.
2. Send `POST /v1/chat/sessions` with `mode: "observed_gguf"`, the inventory's
   `model_id`, `artifact_id`, `content_id`, the offered device identifier as
   `device`, and its `device_fingerprint`. Supply `context_size` or use the
   reported default. The server validates the context against GGUF metadata and
   the runtime policy before starting the process.
3. Keep the UI in preparation while the request is outstanding. Core verifies
   the artifact, observes the runtime load for that exact target and issues
   an admission decision. HTTP 201 confirms an available session and includes
   `admission.status`, `admission.verdict`, the verified `context_size` and
   `execution_evidence`. An offer or HTTP GET is never an admission.
4. Send turns to that session and close it with DELETE. One observed session
   owns the configured llama-server at a time.

Opening errors in this mode include `status: "rejected"`, `error_code`,
`phase` and `recommended_action` once accepted for evaluation or preparation.
Request syntax, capacity and shutdown still use the existing HTTP errors.

| Code | Phase | Desktop action |
| --- | --- | --- |
| `CHAT_GGUF_SELECTION_REQUIRED`, `MODEL_NOT_FOUND` | Selection | Refresh inventory and select the exact registered artifact |
| `CHAT_VULKAN_UNAVAILABLE`, `CHAT_VULKAN_IDENTITY_MISMATCH` | Selection | Refresh the device offer |
| `CHAT_GGUF_ARTIFACT_INVALID`, `CHAT_GGUF_FORMAT_UNSUPPORTED` | Evaluation | Validate the files and select a single GGUF with a chat template |
| `CHAT_CONTEXT_NOT_SUPPORTED` | Preparation | Select an allowed context |
| `CHAT_CONTEXT_RESOURCES_UNAVAILABLE` | Preparation | Release resources or reduce context |
| `ADMISSION_INSUFFICIENT_EVIDENCE`, `MODEL_INCOMPATIBLE` | Admission | Present the admission verdict and inspect the compatibility evidence |

## GGUF CPU session

Start the observed server profile as shown in the [quick start](../README.md#quick-start). The literals below correspond to the known Llama 3.2 3B GGUF imported with label `p4c-llama`. Replace selectors together for another artifact.

```json
{
  "mode": "observed_gguf",
  "model_id": "p4c-llama",
  "artifact_id": "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff",
  "content_id": "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff",
  "device": "CPU",
  "context_size": 2048
}
```

Send that object to `POST /v1/chat/sessions`, then send a turn to the returned session ID with `{"prompt":"Reply with only CASTILLO.","max_tokens":32,"operation_id":"4a8f318b-aff1-4dda-a493-045e43667601"}`. Close with DELETE when done. For Vulkan, configure `--observed-vulkan DEVICE PCI ICD PLUGIN_SHA256` on `serve`, use the exact inventory device and supply its `device_fingerprint`. For OpenVINO CPU, use `"mode": "openvino"` and `"device": "CPU"` with matching IR identifiers, and omit `context_size`. The [compatibility guide](runtime-compatibility.md) lists the supported profiles.

For restoration, open a new admitted session with matching identity and `initial_history` as alternating complete `{"role":"user","content":"…"}` and `{"role":"assistant","content":"…"}` messages. Vulkan restoration requires the original device fingerprint. Close the prior GGUF session via DELETE before reopening. GGUF cancellation stops the owned runtime with a grace period and requires a new session. OpenVINO CPU cancellation is cooperative. A cancelled turn does not become confirmed history.

## Observed GGUF chat configuration

With the ordinary observed GGUF server arguments and no opt-ins, chat uses
the Legacy message limit of 4096 UTF-8 bytes, the existing 45-second generation
socket timeout and the model's normal rendering. The Legacy policy ceiling is
1022 tokens. The effective session ceiling may be lower. Run the
following with the path and hashes of an eligible local CPU profile.

```bash
castlearq serve --host 127.0.0.1 --port 8000 --model-store "$STORE" \
  --llama-server "$RUNTIME_DIR/llama-server" --llama-server-sha256 "$SERVER_SHA" \
  --observed-content-id "$CONTENT_ID"
```

| `serve` argument | Contract |
| --- | --- |
| `--observed-chat-max-message-bytes N` | Independent of the temporal pilot. For configured observed GGUF chat, accepts 4096 through 65536 UTF-8 bytes per new or restored user message. The whole HTTP body limit of 1 MiB, history limits and the context guard still apply. |
| `--observed-chat-max-generation-tokens N` | Experimental pilot ceiling from 1023 through 2048. Requires the operation deadline option. `generation_limits.max_tokens` reports the ceiling for the open session. A turn can request a smaller `max_tokens`. The default output allowance remains 32 tokens. |
| `--observed-chat-operation-timeout-seconds 240` | Experimental absolute operation deadline. Requires the generation ceiling option. The generation exchange can use at most 175 seconds. The older `--observed-chat-generation-timeout-seconds` option is incompatible with the pilot pair. |
| `--observed-chat-reasoning-mode {model_default,direct}` | `model_default` preserves prior rendering and can be used with or without the pilot. Experimental `direct` requires both pilot options. It sets the JSON boolean `chat_template_kwargs.enable_thinking=false` internally for counting and generation. |

The pilot's rendering mode and configured ceiling are fixed when the session
opens. Turn requests supply a fresh canonical UUID v4 and can select their own
budget. The HTTP client cannot select the rendering mode or supply template options.
Both modes count the fully rendered input `T`, including history, and require
`T + G + 1 <= C`, where `G` is the requested generation budget and `C` the
verified context. Restoring a history applies the same configuration and
counts it before accepting the session. A valid turn is published atomically.
Receipts last 120 seconds. A fresh verification may issue one successor within
the original operation deadline. Cancellation, revocation and cleanup still
apply, with quarantine if cleanup cannot be confirmed.

### Experimental eligibility

The accredited combination uses an existing managed Qwen 3.8 27B Q4_K_M GGUF
(`qwen3.8-27b`, architecture `qwen35`) with llama.cpp build 10666, commit
`4e97ac86e`. The profile requires Vulkan0 on Intel Arc Pro B70 with verified
PCI `0000:03:00.0` (`8086:e223`), 66/66 layers offloaded, a chat template and an
explicit verified context slot of 16384. `direct` checks the exact embedded
template and the required parser/render libraries as well. The ordinary
support profiles have their own eligibility and do not inherit accreditation
for this pilot. [Ordinary compatibility profiles](runtime-compatibility.md)

| Pinned identity | SHA-256 |
| --- | --- |
| GGUF content ID | `e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520` |
| `llama-server` | `94befc7795b2b13aefe1d266c7fd7957f8cf20e99f2fedd77c5d344be4e92769` |
| Vulkan plugin | `139111bedc364f68202bc422561aa44db9a8b446558ac7afd54958b158def27b` |
| Embedded template (`direct`) | `c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041` |
| `libllama-server-impl.so` (`direct`) | `7a46f2c81d04da04c3ebedd579516533e5054b9b93d21e8f16608889888b1043` |
| `libllama-common.so.0.3.0` (`direct`) | `fd18dc070a05ed6f529cf050f35e0f5f6ad85b84385480b25fd3776418188b48` |

For example, set the path variables to your existing eligible installation and
use the pinned hashes above for `SERVER_SHA`, `CONTENT_ID` and
`VULKAN_PLUGIN_SHA`. Core and its observed runtime need separate free ports
(8000 and 8080 in this example).

```bash
CASTLEARQ_CHAT_CONTEXT_MAX=16384 castlearq serve \
  --host 127.0.0.1 --port 8000 --model-store "$STORE" \
  --llama-server "$RUNTIME_DIR/llama-server" --llama-server-sha256 "$SERVER_SHA" \
  --observed-content-id "$CONTENT_ID" \
  --observed-vulkan Vulkan0 0000:03:00.0 "$VULKAN_ICD" "$VULKAN_PLUGIN_SHA" \
  --observed-chat-max-message-bytes 65536 \
  --observed-chat-max-generation-tokens 2048 \
  --observed-chat-operation-timeout-seconds 240 \
  --observed-chat-reasoning-mode direct
```

To open the pilot session, send `mode: "observed_gguf"`, `model_id:
"qwen3.8-27b"`, `device: "Vulkan0"`, `context_size: 16384`, the matching
inventory `artifact_id` and `content_id`, and the Vulkan `device_fingerprint`.
Select `model_default` in the same command to use the pilot with normal
rendering. On a `model_default` instance only eligible sessions receive the
pilot. Ordinary sessions still have to meet their own admission requirements.

An invalid startup combination exits with status 2 and an error on stderr.
An incompatible observed GGUF session in `direct` can return HTTP 422
`CHAT_OBSERVED_UNAVAILABLE` and is never opened as a Legacy fallback. An invalid
or missing pilot operation ID or out-of-range turn budget returns HTTP 400
`REQUEST_INVALID`. An input or reserve exceeding the effective context returns
HTTP 422 `CHAT_CONTEXT_EXCEEDED`. Core distinguishes these restrictions in its
local diagnostics. A timeout or invalid runtime response retains the existing
failure contract and leaves the turn unconfirmed.

## Observed GGUF chat generation timeout

For observed GGUF chat on CPU or Vulkan, `serve` accepts
`--observed-chat-generation-timeout-seconds N` with a whole number from
45 to 75. The option requires the observed llama-server path, SHA-256 and
content ID. This example starts a Vulkan instance with a 60-second deadline.

```bash
castlearq serve --model-store "$STORE" \
  --llama-server "$RUNTIME_DIR/llama-server" --llama-server-sha256 "$SERVER_SHA" \
  --observed-content-id "$CONTENT_ID" \
  --observed-vulkan Vulkan0 "$PCI_BDF" "$VULKAN_ICD" "$VULKAN_PLUGIN_SHA" \
  --observed-chat-generation-timeout-seconds 60
```

Omitting the option or setting it to 45 preserves the existing 45-second
socket timeout. A higher value sets one monotonic deadline for the generation
exchange, from connecting to reading the complete reply. Authorization,
the separate 5-second counting socket timeout and cleanup can add to the
client's total request time. The same admitted 120-second receipt must cover
the generation deadline and the final verification. Failures retain the
existing HTTP contract and a failed turn is not added to history.

With some models, a small token budget can end with separated reasoning
and no visible text. Core rejects that response.

| Status or code | What to check |
| --- | --- |
| 400 `REQUEST_INVALID` | JSON schema, field types and explicit destination |
| 403 `ADMISSION_INSUFFICIENT_EVIDENCE` / `MODEL_INCOMPATIBLE` | Exact artifact and supported runtime evidence. A status of evaluated can still deny |
| 404 | Model or session lookup and prior closure |
| 409 `LOCK_BUSY` / `CHAT_TURN_INTERRUPTED` | Conflicting operation or a turn cancelled during generation. Read the returned code |
| 422 | Selection, preparation, context size or device mismatch. Use the advertised capabilities |
| 500 `EVALUATION_ERROR` | Evaluation could not complete |
| 503 `EXECUTION_FAILED` / runtime/load-specific code | Failure in load, execution or response validation. Preserve the stage, code and Core logs before drawing a conclusion |

The API may report nullable runtime metrics. The absence of a value does not imply zero. Core does not persist conversation storage across processes.

## Experimental OpenAI adapter

Use the pinned GGUF and runtime in [Experimental eligibility](#experimental-eligibility). Set `CASTLEARQ_OPENAI_API_KEY` to a private local token of 32–256 characters and add `--openai-compatible` to the configured serve command. This selects the adapter in place of the native API. The tested resident configuration uses `--observed-chat-reasoning-mode direct --openai-resident`. The HTTPS and remote deployment scenarios are outside this loopback contract.

- Send `Authorization: Bearer <token>` to `GET /v1/models` and `POST /v1/chat/completions`. The catalog lists the model while it is available. Send the full client-managed history in `messages`. The adapter accepts JSON or SSE with `stream: true`. Confirm SSE success from its finish chunk and `[DONE]`.
- Tool calling is an additional Direct opt-in with `--openai-tools`. The bounded contract validates structured calls and matching client-supplied results and allows at most one call per turn. Core leaves tool dispatch to the client. Parallel calls and arbitrary OpenAI parameters are outside this contract.
- For the protected resident path, pass `--openai-verity-registration RECORD RECORD_SHA256` and use the managed store tied to the already protected inode and its manifest. The operator reviews and pins the registration digest. An expired, revoked or mismatched record prevents authorization. The ordinary full SHA-256 path remains the default.
- In resident mode, `--openai-resident-context-size` defaults to 16384. It accepts explicit multiples of 256 between 16384 and 65536 within the model's limit, or `auto` to select a recommendation from native memory estimates. The automatic profile requires the verified memory planner from the pinned runtime. Core offers the model only if the observed context matches the requested one. Only 16384 has been accredited in real use. End-to-end automatic selection still requires real validation.
- A resident client can send `"castlearq_compaction": {"discardable_turns": [0]}`. Indexes are zero-based historical user rounds, including each round's replies and complete tool exchanges. Leave required instructions and facts in the system message or unmarked rounds. The active round is ineligible. Only if the original exceeds the budget does Core omit the authorized rounds and count the revised input. The settled JSON or SSE finish chunk reports the original and compacted counts and the omitted indexes. `usage` describes the retained input. The original remains with the client. Omission loses information and generates no semantic summary.

Both paths use the confirmed effective context. For 16384 tokens with a budget of 2048 output tokens and one reserved token, the maximum rendered input is 14335 tokens. The input includes the template, history and applicable tool definitions and results. Resident replies are subject to authorization, confirmation, slot sanitation and authenticated reoffer.

## Model Hub

The native server exposes these loopback routes for public Hugging Face GGUFs.
The curated `GET /v1/models` and local `GET /v1/artifacts` keep their roles.
The OpenAI-compatible listener does not serve these routes.

| Method and path | Request | Response |
| --- | --- | --- |
| `GET /v1/model-hub/search` | `query`, optional `limit` and opaque `cursor` | `200` with `candidates` and `next_cursor` |
| `GET /v1/model-hub/repository` | `repository`, optional `filename` and commit `revision` | `200` with metadata, variants, complete `split_sets` when present and the requested selection |
| `POST /v1/model-hub/plan` | Selection JSON | `200` with the declarations at that commit, weight estimate and disk plan |
| `POST /v1/model-hub/acquisitions` | Selection JSON | `202` with `operation_id`, `status_path`, `request`, `status` and `progress` |
| `GET /v1/model-hub/acquisitions/{operation_id}` | No query or body | `200` with current status, progress and terminal result when available |
| `POST /v1/model-hub/acquisitions/{operation_id}/cancel` | No query or body | `202` when accepted, `200` when already cancelled, `409` after registration starts or another terminal outcome |

A selection accepts `repository`, `filename`, `revision` and optional
`provider: huggingface`. Use the exact filename and full commit SHA from the
preview. The plan is read-only. Acquisition resolves the same commit and
rechecks provider declarations and local disk before transferring. In a
plan, `required_disk_bytes` covers the complete selection and
`remaining_disk_bytes` accounts for eligible staged bytes.

```bash
core=http://127.0.0.1:8000
hub=$core/v1/model-hub
curl -fsSG "$hub/repository" --data-urlencode "repository=$REPOSITORY" \
  --data-urlencode "filename=$FILENAME"
# Set REVISION to selection.revision.value from the inspection response.
selection=$(jq -n --arg repository "$REPOSITORY" --arg filename "$FILENAME" \
  --arg revision "$REVISION" '{repository:$repository, filename:$filename, revision:$revision}')
curl -fsS "$hub/plan" -H 'Content-Type: application/json' -d "$selection"
job=$(curl -fsS "$hub/acquisitions" -H 'Content-Type: application/json' -d "$selection")
status_path=$(jq -r .status_path <<< "$job")
curl -fsS "$core$status_path"
curl -fsS -X POST "$core$status_path/cancel"
```

### Progress, cancellation and recovery

Poll the operation to observe `progress.phase` (`planning`, `transferring`,
`verifying`, `registering`, then the terminal state), `transferred_bytes`,
`reused_bytes`, `total_bytes`, `percent`, `current_file`,
`completed_files`, `total_files`, `verification` and `registration`.
Byte progress includes retained bytes and can reach 100 percent before hash
verification and registration. Unknown totals and percentages are null.
A plan with insufficient disk or an unknown size blocks the transfer.

`running` and `cancelling` are nonterminal. Terminal states are
`succeeded`, `reused`, `cancelled`, `blocked` and `failed`. Each server
runs one acquisition at a time. Duplicate active requests return the same
ID and share its cancellation. A different selection receives
`409 MODEL_HUB_BUSY`. Search and inventory remain available. The last 32
operation records are retained in memory. IDs expire on restart or eviction.

A cancellation request is confirmed at a worker checkpoint during transfer
or hashing. Model-file network I/O uses a five-second inactivity timeout.
The worker closes the response and preserves eligible staging files.
Registration is a commit point. After it starts, cancellation returns
`409 MODEL_HUB_CANCEL_TOO_LATE` and the operation continues to its terminal
state. Shutdown requests cancellation and waits for cleanup or registration.

Start the same selection again to recover after a restart. Staging is bound
to provider, repository, immutable revision, exact filenames, sizes and
declared checksums. Recovery across operations reuses bytes only when the
source declared a SHA-256. Core requires a valid HTTP Range response and
verifies the final checksum before publication. An unsupported or invalid
Range leaves the partial unpublished. An already registered, verified
selection returns `reused` with zero transferred bytes.

### Split GGUF

Select the first canonical fragment, such as
`model-Q4_K_M-00001-of-00002.gguf`. Core groups exact sibling names under the
same prefix, repository and SHA, checks complete ordered indices, valid
sizes and consistent declarations, and exposes the ordered files as one
selection. Supported splits have 2 to 512 root-level files. The first file
is the llama.cpp entrypoint. Files remain separate and are acquired
sequentially.

Core checks the local `split.no`, `split.count` and consistency of the
optional tensor count. The library path becomes visible only after each
file has passed size validation and hashing and Core has registered the
whole set. `GET /v1/artifacts` reports the entrypoint, file sizes, declared
checksums, local SHA-256 IDs and a separate package ID. `content_id` retains
its existing meaning for the entry file. A missing declared digest yields
`source_checksum: unknown` even when Core recorded the local digest.
`castlearq validate` verifies the registered set.

Pre-download estimates use the sum of the file sizes for CPU weights.
Architecture support, available VRAM and RAM, context, buffers and backend
behaviour require local runtime evidence. Core currently blocks inference
for split sets until its admission path can verify evidence for the whole
set. The acquisition fixture establishes integrity and lifecycle behavior.

Immediate failures use `error_code` and `error`. Terminal failures return
these fields under `result`. The server requires a local peer and matching
loopback Host and Origin if supplied. It caps search pages at 100, metadata
work at four concurrent requests and selection JSON at 4 KiB. Outbound
requests use the fixed Hugging Face origin and explicitly allowed HTTPS
storage redirects. Progress is available by polling.
