# Midstone 8 evaluation report

**Model:** qwen2.5:7b<br>
**Run at:** 2026-12-22T07:22:04.854573+00:00<br>
**Langfuse status:** configured (saved-run metadata; not rechecked during report generation)

## Method

SQL correctness requires the gold query to execute against the project SQLite database and match the stored expected value, while the assistant value and user-facing answer also match. Numeric comparisons use a 0.01 tolerance. SQL groundedness is not applicable and is recorded as null, per the Midstone specification.

RAG correctness checks refusal behavior, expected numbers, and expected source citations. Groundedness requires every citation to appear in the retrieved source set. Agent correctness checks required tool calls, minimum cited sources, required topic terms, and an LLM judge. Agent groundedness checks every report/source URL against URLs actually returned by tools.

Latency covers each complete case (including SQL gold verification and the Agent quality judge). Token counts are provider-reported only; missing usage remains null. Ollama cost is $0.00. Unknown hosted model pricing remains null. P95 uses nearest-rank. A trace ID is retained only when the SDK returns an ID and flush completes without raising; the SDK does not guarantee immediate read visibility.

## Results

| part | cases | correctness | groundedness | avg_latency_ms | p95_latency_ms | total_cost_usd |
|---|---|---|---|---|---|---|
| sql | 16 | 100.0 | - | 10578.9 | 25710.681 | 0.000000 |
| rag | 15 | 100.0 | 100.0 | 6179.9 | 22678.835 | 0.000000 |
| agent | 15 | 80.0 | 93.3 | 189759.4 | 417569.739 | 0.000000 |
| **All cases** | 46 | 93.5 | 96.7 | 67572.9 | 267635.479 | 0.000000 |

## Failures

- `agent-01` (agent): ValueError: Model response must begin with the supplied student number.
- `agent-09` (agent): RuntimeError: Required research tools were not successfully invoked; saved-run finalization failed: RuntimeError: Saved run is missing a required tool invocation.
- `agent-14` (agent): ValueError: Research report is shorter than the required 100 words; saved-run finalization failed: ValueError: Research report is shorter than the required 100 words.

## Langfuse

Project: [Langfuse project](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m)
Saved results contain 46 trace IDs (46 unique); 46 are marked API-visible in the saved run.
Visibility reflects the per-case verification recorded during that run; this report generation did not query Langfuse.
Add a screenshot of an actual trace at `eval/langfuse_trace.png` when available.
- `sql-01`: [3799866bc2d57de2ac4f03aa22f62dc1](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/3799866bc2d57de2ac4f03aa22f62dc1)
- `sql-02`: [fb1aa7e9dac0eac32930439d4d49697a](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/fb1aa7e9dac0eac32930439d4d49697a)
- `sql-03`: [e197d44e8e2483845ac77802d0756ca8](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/e197d44e8e2483845ac77802d0756ca8)
- `sql-04`: [fd414d27bab1970153d66f7fb2419031](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/fd414d27bab1970153d66f7fb2419031)
- `sql-05`: [7b655dd1a7d9f02cbc741d1f3ae65fbb](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/7b655dd1a7d9f02cbc741d1f3ae65fbb)
- `sql-06`: [d172bd4b54b71c1855436b09ad4bc618](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/d172bd4b54b71c1855436b09ad4bc618)
- `sql-07`: [202f372b91a0ab057f254488217cf6b4](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/202f372b91a0ab057f254488217cf6b4)
- `sql-08`: [616624258cbe04dd33aa9867e822097e](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/616624258cbe04dd33aa9867e822097e)
- `sql-09`: [60b859c2918c9141ab3bc7001d3d1589](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/60b859c2918c9141ab3bc7001d3d1589)
- `sql-10`: [e50990c8bd9c61c6ed7a07a1cae113c4](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/e50990c8bd9c61c6ed7a07a1cae113c4)
- `sql-11`: [a5a82739cdeb31926456d3f7d9ed9d96](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/a5a82739cdeb31926456d3f7d9ed9d96)
- `sql-12`: [2a06ec4f9108bf8ed1bed945b44232ef](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/2a06ec4f9108bf8ed1bed945b44232ef)
- `sql-13`: [bbfdfc070dbd78021ec031766c9d9d1e](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/bbfdfc070dbd78021ec031766c9d9d1e)
- `sql-14`: [39bfdd5e6547d66b31d21df486a202f0](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/39bfdd5e6547d66b31d21df486a202f0)
- `sql-15`: [42afafd31f103d1fe6b157572957a0ef](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/42afafd31f103d1fe6b157572957a0ef)
- `sql-16`: [0c5a0ea92a85814563f53c340e0f9fd8](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/0c5a0ea92a85814563f53c340e0f9fd8)
- `rag-01`: [daec093fe3e9f61fd868dfb653d16788](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/daec093fe3e9f61fd868dfb653d16788)
- `rag-02`: [341dbe63b9bdc2cb1eb617f7ac26c48e](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/341dbe63b9bdc2cb1eb617f7ac26c48e)
- `rag-03`: [434774f9d2debf5bccf763f4ab60f3b3](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/434774f9d2debf5bccf763f4ab60f3b3)
- `rag-04`: [dc955e1c9bbfc45d251f30c505c28e6a](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/dc955e1c9bbfc45d251f30c505c28e6a)
- `rag-05`: [5c68f2899c31a1d2a57af640c2219f84](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/5c68f2899c31a1d2a57af640c2219f84)
- `rag-06`: [a330b0b292554fa00419d77b104fe955](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/a330b0b292554fa00419d77b104fe955)
- `rag-07`: [fc236354904899d39cf1ca329ab3d66e](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/fc236354904899d39cf1ca329ab3d66e)
- `rag-08`: [6230ed602e7f3666d8b506001b113ae1](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/6230ed602e7f3666d8b506001b113ae1)
- `rag-09`: [489a8bf2175a5d7264c74ea7ea6630aa](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/489a8bf2175a5d7264c74ea7ea6630aa)
- `rag-10`: [eb694bddd77f9649e35c20125134b6d2](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/eb694bddd77f9649e35c20125134b6d2)
- `rag-11`: [dbe0e640f2d8e68e95112a9bac621430](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/dbe0e640f2d8e68e95112a9bac621430)
- `rag-12`: [6a0bfda3b8fba53b2917dc9190e6d932](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/6a0bfda3b8fba53b2917dc9190e6d932)
- `rag-13`: [5151343f286a4c4037e5501ea02a9706](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/5151343f286a4c4037e5501ea02a9706)
- `rag-14`: [0c3b0bb470d7b89dcd543c155a933ec8](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/0c3b0bb470d7b89dcd543c155a933ec8)
- `rag-15`: [3007381c4514888896ed4b586d7d286f](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/3007381c4514888896ed4b586d7d286f)
- `agent-01`: [79324cff0f0afafdacc6703bba1ab565](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/79324cff0f0afafdacc6703bba1ab565)
- `agent-02`: [906d16deabbc1895d9bdadb848a4fa88](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/906d16deabbc1895d9bdadb848a4fa88)
- `agent-03`: [571cb89f61bdf6055fc15f1176cf43c9](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/571cb89f61bdf6055fc15f1176cf43c9)
- `agent-04`: [855a4559043fec78f6e7ec3998499870](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/855a4559043fec78f6e7ec3998499870)
- `agent-05`: [fc94e6be1b12185372cde7d933f77939](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/fc94e6be1b12185372cde7d933f77939)
- `agent-06`: [f92beb3b040a9f04c82c693903eecc7d](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/f92beb3b040a9f04c82c693903eecc7d)
- `agent-07`: [2f25490e6dcad4522063c29881a96322](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/2f25490e6dcad4522063c29881a96322)
- `agent-08`: [6af5d9a402cc3def5f5d6d0c9c2f8d6e](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/6af5d9a402cc3def5f5d6d0c9c2f8d6e)
- `agent-09`: [9a8ce527eed180a290eae7537d1d03cb](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/9a8ce527eed180a290eae7537d1d03cb)
- `agent-10`: [e7479743ed6759c9e5735dd1bf32f8d0](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/e7479743ed6759c9e5735dd1bf32f8d0)
- `agent-11`: [f59aecbb162118c8d4eef12e606ee07f](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/f59aecbb162118c8d4eef12e606ee07f)
- `agent-12`: [37153e7efd10704c358e703662e1b0ff](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/37153e7efd10704c358e703662e1b0ff)
- `agent-13`: [c3e44df444265f080c5ebcbf0d3881d8](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/c3e44df444265f080c5ebcbf0d3881d8)
- `agent-14`: [788f46a243ed763cd3c7b3da039e4514](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/788f46a243ed763cd3c7b3da039e4514)
- `agent-15`: [324e9c8e76d0a9822f131cf819f7984b](https://cloud.langfuse.com/project/cmxenmuue033nad0jwudo909m/traces/324e9c8e76d0a9822f131cf819f7984b)
Screenshot: not captured by this run; no screenshot is represented as available.

## Conclusions

Evaluation cases are recorded. Review the failures and per-part metrics above before drawing deployment conclusions.
