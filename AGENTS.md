# Moksha AGENTS (working rules)

## Critical
- Doxygen-style auditing is required for every component/piece.
- Work is piece-by-piece: every component is an absolute piece with a harness/test measuring time, bytes, throughput, calls/streams, correctness.
- No component is "done" without a harness number (before/after evidence).
- Workflow per component (agnostic): baseline impl -> candidate impl(s) -> keep fastest correct -> next component.
- Use `docs/COMPONENT_AUDIT.md` as the primary TODO.
- Use `docs/HARNESS_SPEC.md` as the harness contract (line tester, JTAG probes).
- References: `C:\Users\rr\Desktop\sources\` (compare methods/approaches; keep fastest correct). Use llama.cpp binaries for reference logits/speed where useful; check online refs for RDNA2/Vulkan caveats.
- Scope: every model type, every quant, speculation/draft quantization, tokenizer, KV, attention, MoE/dense FFN, sampler, loader, server.
