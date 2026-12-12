# Core HTTP API

Run `castlearq serve --host 127.0.0.1 --port 8000 --model-store "$STORE"` for the native API. It uses loopback HTTP without authentication or TLS. Use it from trusted local clients and stop it with Ctrl+C. The [experimental OpenAI adapter](#experimental-openai-adapter) is a separate listener configuration with a local Bearer token.

| Method and path | Contract |
| --- | --- |
| `GET /health` | Returns status and installed Core version |
| `GET /v1/models` | Logical model catalog |
| `GET /v1/artifacts` | Managed inventory, physical IDs and available capabilities such as `chat_vulkan`, where applicable |
| `POST /v1/run` | GGUF point inference. Requires `model_id` and `prompt`. Observed execution also requires explicit `backend`, matching `content_id` and positive integer `max_tokens` |
| `POST /v1/openvino/infer` | OpenVINO point inference. Send `model_id`, `artifact_id`, `content_id`, `device: "CPU"`, `prompt` and optional `max_tokens` up to 2048 |
| `POST /v1/chat/sessions` | Opens an admitted session and returns 201 with `session_id`, capabilities and applicable context limits |
| `GET /v1/chat/sessions/{id}` | Reads session status and confirmed turn count where available |
| `POST /v1/chat/sessions/{id}/turns` | Sends `prompt` and optional `max_tokens`. A fresh canonical UUID v4 in `operation_id` identifies a cancellable turn and is required in the experimental GGUF pilot. Success returns the response and confirmed turn count, with metrics when available |
| `POST /v1/chat/sessions/{id}/turns/stream` | Experimental native SSE for eligible observed GGUF pilot sessions. Send the same turn fields with `Accept: text/event-stream`. Text is provisional until the `commit` event. EOF without `commit` leaves the turn unconfirmed |
| `POST /v1/chat/sessions/{id}/cancel` | Send only the active `operation_id` where cancellation is supported. 202 is pending. 200 with `status: "cancelled"` is terminal |
| `DELETE /v1/chat/sessions/{id}` | Closes the session and releases its resources. Success returns 204, then lookup returns 404 |

JSON requests require `Content-Type: application/json`. Use the selected artifact's IDs from inventory. Inventory capabilities, passive evaluation and health are informational. Core evaluates and applies admission as part of the execution or session request. A local artifact can have verified bytes and lack sufficient evidence about architecture, backend or runtime compatibility. No separate client-side admission token is required.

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
