# Runtime compatibility

CastleArq Core is a Linux-first local model engine for technical users. The recommended public profiles are observed GGUF CPU, observed GGUF Vulkan on the tested Intel stack, and OpenVINO CPU with its separately installed SDK. Intel-first describes a technical focus. CastleArq is independent.

## Capability matrix

**Validated** refers to the tested artifacts and profiles below. **Limited** means validated with limitations. **Experimental** means the path was exercised but is outside the supported public scope. The HTTP session lives in memory. A client may restore complete turns it saved using a newly admitted session.

| Capability | Observed GGUF CPU | Observed GGUF Vulkan | OpenVINO CPU | OpenVINO GPU |
| --- | --- | --- | --- | --- |
| Local import and inventory | Validated | Validated | Validated | Experimental |
| Managed identity and integrity checks | Validated | Validated | Validated | Experimental |
| Evaluation and admission | Validated | Limited to configured evidence and device | Validated | Experimental via isolated IR compilation |
| Single prompt | Validated | Limited to tested artifact/runtime profiles | Validated | Experimental |
| Persistent live chat | Validated | Limited to tested artifact/runtime profiles | Validated | Experimental |
| Active cancellation | Validated, stops owned runtime | Validated, stops owned runtime | Validated, cooperative | Not available |
| Turn metrics | Limited to fields observed | Limited to fields observed | Native metrics with nullable fields | Native metrics not available |
| Configurable context | Advertised for eligible build and artifact | Advertised for eligible build, artifact and device | Not available | Not available |
| Close and restore | Validated, fresh admission on reopen | Validated, fresh admission and PCI identity | Validated on TinyLlama | Experimental |

The base wheel needs Python 3.11 or later and declares no third-party base Python dependencies. Core CI covers Python 3.11–3.14 on Linux. The physical results below used Python 3.14.8 on Ubuntu 26.10, kernel 7.3.0-11-generic, an Intel Core i5-14600K, 48 GB installed RAM, and an Intel Arc Pro B70 with 32 GB VRAM. The GPU was PCI `0000:03:00.0` (`8086:e223`) through the `xe` driver, render node `renderD128`, Mesa Vulkan 26.2.4 and Vulkan loader 1.4.357.0. These are observations. Resource needs vary by model, context and backend. Other Intel GPUs, AMD, NVIDIA, other distributions and wider SDK/Python combinations lack equivalent release evidence.

| Exact tested model | Format and architecture | Runtime and device | Effective context or limit | Observed result |
| --- | --- | --- | --- | --- |
| Llama 3.2 3B Instruct Q4_K_M | GGUF, `llama` | llama-server build 10666, CPU and Vulkan0 | 2048 and 4096 Vulkan, 2048 CPU | Point inference, live sessions, cancellation and reopening. The 4096 Vulkan practical sample had 76.44–107.57 decode tokens/s |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 INT4, asymmetric group 64 | OpenVINO IR, `llama` | OpenVINO 2026.4.1 and GenAI 2026.4.1.0, CPU | SDK configuration, no product selector | Point inference and Chat, cooperative cancellation and native metrics. About 49.6–54.0 tokens/s for the sampled turns |
| Same TinyLlama IR | OpenVINO IR, `llama` | Same SDK, B70 GPU | SDK configuration, no product selector | Point and live chat tested experimentally, outside public support |
| Qwen3-8B INT4 | OpenVINO IR, `qwen3` | Same SDK, CPU | SDK configuration, no product selector | Two confirmed turns, 8.78–8.98 tokens/s. Cancellation and restoration of this artifact remain unvalidated |
| Qwen_Qwen3.8 27B Q4_K_M | GGUF v3, `qwen35` | llama-server build 10666, B70 Vulkan0 | 2048 and 4096 | 66/66 layers. Short generation at 2048, four practical tasks around 22–23 decode tokens/s at 4096, cancellation and restore |

The rates describe different prompts and timing sources. GGUF uses runtime decode timing when supplied and consistent with token counts. OpenVINO uses SDK metrics. They are historical samples, without cross-product or cross-machine guarantees. A practical Qwen turn returned HTTP 503 with 2048 context and a 300-token output cap. The retry at 4096 with larger caps succeeded. The first runtime payload was unavailable, and both variables changed. The supported Qwen example remains the bounded profile below.

## qwen35 on observed Vulkan

The proven artifact is `Qwen3.8-27B-Q4_K_M.gguf`, with content and artifact ID `e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520`. The observed server was llama.cpp `0.3.0-dev`, build `10666`, revision `4e97ac86e`. Its executable SHA-256 was `94befc7795b2b13aefe1d266c7fd7957f8cf20e99f2fedd77c5d344be4e92769`. The Vulkan plugin SHA-256 was `139111bedc364f68202bc422561aa44db9a8b446558ac7afd54958b158def27b`, with Mesa's Intel ICD at `/usr/share/vulkan/icd.d/intel_icd.json`.

Core supplements its architecture knowledge for that evaluation after a positive verified Vulkan load on the pinned executable, with the exact GGUF architecture and initialized backend. The configured PCI destination and plugin must also pass verification. A filename, a readiness response alone, or a matching version string on another executable leaves the required architecture evidence unresolved. The declaration preserves explicit negative knowledge and all other admission checks. Other Qwen families, CPU for this artifact, other builds and larger contexts remain outside this validation.

## Experimental resident and client evidence

The Direct resident pilot with this Qwen3.8-27B GGUF, build 10666 and Arc Pro B70 achieved 66/66 offload at 16,384 effective tokens. The scoped evidence covers native SSE, the loopback OpenAI-style adapter, consecutive resident turns with confirmation and sanitation, and authenticated reoffer. The JavaScript SDK exercised structured tool calling with controlled fixtures. Continue was validated for textual chat. Cline V23 remains pending. These results apply to the recorded profiles and clients.

The protected fs-verity path retained four independent integrity checks. In the one-turn-per-strategy comparison, authenticated reoffer took 30.764 seconds with full SHA-256 and 1.069 seconds with fs-verity. The selected path avoided 14 full reads in the compared sequence. The two arms ran in separate campaigns, with different storage and without matching cache or temperature conditions. These results describe infrastructure latency. Model generation time was essentially unchanged in that comparison.

Selective compaction was confirmed across two turns at 16,384 tokens. It omits client-authorized rounds with information loss and no semantic summary. Larger contexts and end-to-end automatic mode remain unvalidated in real use. BUG-002 remains open and the cause of the historical P2 rejection is undetermined. See the [experimental HTTP profile](http-api.md#experimental-openai-adapter).

## OpenVINO GPU exposure

OpenVINO GPU is **experimental and outside the recommended public support scope**. Core requires an explicit `GPU` selection to use that device, isolates the IR precompile in the R2 helper and keeps admission and final destination checks in Core. Failure, timeout or contradictory evidence deny the operation. There is no silent CPU fallback. The tested GPU stack used OpenVINO 2026.4.1, GenAI 2026.4.1.0, Tokenizers 2026.4.1.0, Intel OpenCL ICD 26.27.39122.14-1 and Mesa 26.2.4.

The GenAI pipeline prepares and compiles its own graph inside Core after the helper. Previous trials observed native signals, and the helper's isolation cannot contain a failure in this later stage. Active cancellation, native turn metrics and configurable context are unavailable on GPU. This document delimits support. The API currently exposes an explicit GPU request when available and has no separate experimental opt-in or enforced user acknowledgment. A future public GPU offer needs a separately reviewed access and containment decision.

External runtimes and models are installed separately. See [the HTTP contract](http-api.md) for request fields and the [README](../README.md) for installation.
