# Core HTTP API

Run `castlearq serve --host 127.0.0.1 --port 8000 --model-store "$STORE"`. The current service is local loopback HTTP without authentication or TLS. Use it only from trusted local clients and stop it with Ctrl+C. The protocol is CastleArq's own HTTP contract. OpenAI-style clients and third-party integrations are outside the validated scope.

| Method and path | Contract |
| --- | --- |
| `GET /health` | Returns status and installed Core version |
| `GET /v1/models` | Logical model catalog |
| `GET /v1/artifacts` | Managed inventory, physical IDs and available capabilities such as `chat_vulkan`, where applicable |
| `POST /v1/run` | GGUF point inference. Requires `model_id` and `prompt`. Observed execution also requires explicit `backend`, matching `content_id` and positive integer `max_tokens` |
| `POST /v1/openvino/infer` | OpenVINO point inference. Send `model_id`, `artifact_id`, `content_id`, `device: "CPU"`, `prompt` and optional `max_tokens` up to 2048 |
| `POST /v1/chat/sessions` | Opens an admitted session and returns 201 with `session_id`, capabilities and applicable context limits |
| `GET /v1/chat/sessions/{id}` | Reads session status and confirmed turn count where available |
| `POST /v1/chat/sessions/{id}/turns` | Sends `prompt` and optional `max_tokens`. For cancellation, send a fresh UUID as `operation_id`. Success returns the response and confirmed turn count, with metrics when available |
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
