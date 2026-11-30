# Mooncake traces (FAST'25)

`conversation_trace.jsonl`, `toolagent_trace.jsonl` and `synthetic_trace.jsonl`, unchanged, from https://github.com/kvcache-ai/Mooncake
(`FAST25-release/traces/`, commit 8711b303a21c83a9305f476a019d5593b17cc2e0, the head of the default branch when downloaded on 2026-11-30).
The files were fetched from raw.githubusercontent.com; they are 3,029,533, 4,415,857 and 1,136,313 bytes (about 8.6 MB).

| File | Requests | SHA-256 |
|---|---|---|
| `conversation_trace.jsonl` | 12,031 | `b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df` |
| `toolagent_trace.jsonl` | 23,608 | `48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71` |
| `synthetic_trace.jsonl` | 3,993 | `bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131` |

License: Apache License 2.0, as stated by the repository.

Attribution: R. Qin, Z. Li, W. He, M. Zhang, Y. Wu, W. Zheng and X. Xu, "Mooncake: Trading More Storage for Less Computation, A KVCache-centric
Architecture for Serving LLM Chatbot," in Proc. FAST 2025, arXiv:2407.00079.

Fields, one JSON object per line: `timestamp` (arrival time in milliseconds from the start of the trace; the conversation and tool-and-agent
traces span about 3,537 s, the synthetic trace about 1,022 s), `input_length` (prompt tokens, including the prefix that a cache serves),
`output_length` (generated tokens) and `hash_ids` (one identifier per 512-token block of the prompt, for the prefix-cache analysis; not used
here). The tokenizer is that of the served model, which the repository does not name.

Used by `kvroofline/workload/request_trace.py` (`load_mooncake`) and `kvroofline/dse/real_traffic.py` for the step-weighted mean context of
real traffic (Phase 5). The synthetic trace is a generated workload, not a recording, and is reported as such.
