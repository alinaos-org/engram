# Continual learning with memory on Qwen: what changed since October, and a more efficient architecture

*Draft, 2026-12-26. Asks how Engram gets to a model that keeps learning about its user, built on Qwen, and whether a more efficient architecture than the October design exists. It builds on [fast-memory-design.md](fast-memory-design.md), [landscape.md](landscape.md), [base-model-shortlist.md](base-model-shortlist.md) and the geometry note in PR #21. Every number is the authors' claim, read on 2026-12-26 from the abstract or HTML page linked; none is reproduced. Several pages were only partly readable, and the note says so where it matters.*

## Summary

- **The strongest new result fits Engram almost exactly, and it is not gradient test-time training.** RPMem ([arXiv 2609.23466](https://arxiv.org/html/2609.23466), Fudan with Alibaba's Qwen unit) keeps Qwen3-8B frozen with thinking off, the same base Engram pre-registered. A trained compiler turns each session into a latent vector in one pass, a learned gate merges it into a fixed-size per-user state, and a decoder turns that state into LoRA weights at question time. It reports 85.5% on PERMA against about 72.5% for full context, with a state of about 36.6 MiB that stays flat from 1 to 64 sessions. The shared compiler cost about 338 GPU-hours to train.
- **A warning for Engram's Design A.** A December study of In-Place TTT on pretrained LLMs ([2612.20740](https://arxiv.org/abs/2612.20740)) finds that continued pretraining teaches the model to *limit* how much its fast-weight updates change the computation, and that much of the gain comes from better attention, not from the fast weights. If that holds, TTT-NTP-style deltas may store little after a context wipe. Only the summary was readable; it gives no numbers.
- **"Write by inference, not by gradient" is the efficient design.** RPMem, Doc-to-LoRA ([2602.15902](https://arxiv.org/abs/2602.15902), ICML 2026) and Microfitting ([2611.20258](https://arxiv.org/abs/2611.20258)) all turn new text into an adapter with a trained generator or a cached one-off fit, rather than running backprop inside every session. Writing a session becomes one forward pass, the base stays frozen, and the per-user state is a small detachable file. That matches Engram's privacy rules, as long as the generator is trained only on synthetic data.
- **The efficient-architecture frontier in Qwen is now hybrid plus sparse lookup memory.** Qwen4-35B-A3B (4 Dec 2026, Apache-2.0) is a 3:1 Gated DeltaNet / sparse-attention MoE with about 3B active parameters and a separate ~20B-parameter n-gram lookup table kept in CPU RAM ([SysArt](https://sysart.consulting/insights/qwen-4-self-hosting/), [Geeky Gadgets](https://www.geeky-gadgets.com/alibaba-qwen-4-35b-ngram-module/)). A lookup table read a few rows per token is the same shape as Engram's "sparse slots" container, but nobody has shown it can be written per user. There is no small Qwen4 yet.
- **Recommendation.** Keep frozen Qwen3-8B for Phase 1. Add a fourth fast-memory candidate, **Design D: an amortized writer** (session in, per-user latent or LoRA out), and make it the lead candidate alongside Design B. Add a fast-weight-utilization check to the TTT-NTP reproduction so Design A can be dropped early. Track Qwen3.5-9B and Qwen4 as the efficient-architecture path for Phase 2+, not as Phase 1 bases.

---

## 1. Engram's goal, restated

From the README and pre-registration: a frozen open base, never trained on users; a per-user module that is detachable, encrypted and deletable; fast memory written during use, consolidated offline ("sleep") into a durable adapter; and a retrieval log for exact details. Success is beating same-base retrieval (B3) and Mem0 (B5) on updates and forgetting while staying non-inferior on recall (H4), with zero leakage (H5). Pilot numbers: no memory 0.28, frontier + retrieval 0.86–0.87, full context 0.98; retrieval is weak on forget (0.42), update (0.70) and temporal (0.71–0.80).

"Continual learning" for Engram therefore means **per-user** learning on a frozen shared model, not updating the shared weights. That rules out most of the continual-learning literature (regularisation and replay for one shared model) and puts the weight on how the per-user module is written and kept.

## 2. What is new since the October notes

### 2.1 RPMem: recurrent parametric memory across sessions (most relevant)
[arXiv 2609.23466](https://arxiv.org/html/2609.23466). Date not readable on the HTML page; references run into 2026. The page was truncated after Appendix C.6, and the main table was garbled in extraction, so RAG and Mem0 scores could not be read.

- **Write.** Stage 1 trains a *compiler* (frozen context encoder, Perceiver resampler, LoRA decoder) so that the frozen backbone with the generated LoRA and *no* session text matches its next-token distribution *with* the session in context. This is context distillation, amortised into one forward pass. Training data: about 671K sessions, 6.7M query-response pairs, about 526M tokens; about 338 GPU-hours (authors' estimate).
- **Consolidate.** Stage 2 trains only a gate: h_t = z_t ⊙ h_{t−1} + (1 − z_t) ⊙ q_t, about 13 minutes on one GPU per PERMA fold.
- **Read.** At query time the decoder maps the state (shape L × M × r × d, d = 512) to LoRA weights for the frozen backbone.
- **Results on Qwen3-8B.** PERMA 85.52% (Metis-9B about 80.2%, full context about 72.5%, SFT about 60.4%, all derived from the stated gaps). PersonaMem-v2 40.22%, 8.58 points above SFT. PrefEval at 300 turns 74.81% versus 73.52% for LightMem.
- **Efficiency.** State about 36.6 MiB at 64 sessions, constant in the number of sessions; no history tokens in the prompt.
- **Transfer.** Swapping the backbone needs only a new decoder. Tested on Qwen3-4B, Ministral-3-8B, Qwen3.5-9B and Qwen3.5-35B-A3B.
- **Gaps for Engram.** No deletion operation (only session, query and replace events), so forgetting one item means rebuilding from the log. Older sessions fade through the gate. The authors say the consolidation policy is tailored to the target task. Its code link points to `Quark-Medical/rpmem`, which this session could not open, so whether code and weights are released is **unverified**.
- **Privacy note.** The compiler is a shared component trained across many sessions. Under Engram's threat model it must be trained on synthetic or public data only. RPMem's training data is persona benchmarks, which would need checking.

### 2.2 Other amortized writers
- **Doc-to-LoRA** (Charakorn, Cetin, Uesaka, Lange; [2602.15902](https://arxiv.org/abs/2602.15902), ICML 2026). A hypernetwork meta-trained to approximate context distillation in one forward pass, generating a LoRA for an unseen document. The abstract claims near-perfect needle-in-a-haystack accuracy at more than 4× the target model's native context, and beating standard context distillation with lower peak memory and update latency. The abstract does not name the target model or give numbers. Same group as Text-to-LoRA (landscape §8).
- **Microfitting** ([2611.20258](https://arxiv.org/abs/2611.20258), 17 Nov 2026). One small adapter per document, trained once offline on synthetic questions aimed at the base model's weaknesses, then cached. 38.2% relative gain over the base on an enterprise document QA benchmark, on DeepSeek V4 Flash. Base and earlier adapters never change, so nothing is overwritten. No code linked.

### 2.3 Warning: pretrained LLMs barely use their fast weights
**Test-Time Training for Pretrained LLMs: An Empirical Study of Limited Fast-Weight Utilization** (Kim et al., [2612.20740](https://arxiv.org/abs/2612.20740), 15 Dec 2026). Read only through a summary page ([ArXivSignals](https://arxivsignals.io/papers/2612.20740)); models and numbers not visible.

- In-Place TTT can change performance without the model relying on test-time updates.
- Training progressively limits how strongly the updates change the computation.
- Amplifying updates at inference keeps long-context retrieval but degrades pretrained ability, which may be why training suppresses them.
- The model learns to attend more strongly to relevant evidence even without updates.

**For Engram.** Design A (TTT-NTP-style W_down deltas) relies on fast weights carrying information after the context is gone. If the gain mostly comes from attention, it vanishes after a wipe. This makes a cheap kill test essential before spending on Design A (§5, E4).

### 2.4 Sleep and consolidation
- **Importance-prioritized replay in nightly LoRA consolidation** (Akdoğan, [alphaXiv](https://www.alphaxiv.org/abs/2612.importance-prioritized-replay-lora-consolidation), 21 Dec 2026). Qwen3-1.7B, one LoRA trained each night on synthetic worlds, 10% replay. Prioritising important facts gives +5.9 points on them and −6.4 on the rest, net −0.4 (not different from zero). Equal replay still cost 2.03 points on ARC-C and HellaSwag between nights 5 and 10. "Prioritisation moves memory towards what is labelled important; it does not enlarge it." An all-facts-in-context baseline scored higher. For Engram: replay weighting is a knob, not a capacity fix, and general-ability drift over nights is real at small scale (relevant to H3's ≤ 2.0-point secondary).
- **Language Models Need Sleep** (Behrouz et al., 2606.03979) is already in landscape §3; its experiment section was not readable this time.

### 2.5 Sparse memory slots: still only at 0.5B
Two Michigan papers retrofit product-key memory layers onto **Qwen2.5-0.5B-Instruct** ([2605.03229](https://arxiv.org/html/2605.03229), [2604.05248](https://www.alphaxiv.org/abs/2604.05248)). In the additive mode (the MLP kept, a memory branch added at scale 0.01), sparse updates to the top 512 rows gain 2.5–3.4 points on MedMCQA with WikiText perplexity unchanged or better (13.15 → 12.72) and TriviaQA nearly unchanged (0.256 → 0.252). LoRA rank 16 learns more (0.390) but forgets more (perplexity 15.47, TriviaQA 0.193). Replacing the MLP instead forgets badly. Code: [prakharg55/SMF-ICML-FG](https://github.com/prakharg55/SMF-ICML-FG). **For Engram:** additive placement is the one to try; nobody has done it at 4–8B.

## 3. Efficient architectures for continual learning and memory

Matt asked for a more efficient architecture. Efficiency here has three parts: cost per token served, cost to **write** a session into memory, and per-user state size. The table compares the options on Qwen.

| Option | Write cost per session | Per-user state | Base frozen? | Deletion | Evidence on Qwen |
|---|---|---|---|---|---|
| A. Gradient fast weights in W_down (TTT-NTP) | Ridge solve per adapted layer | 604 MB full rank, ~13 MB at rank 64 | Not in the papers (backbone trained) | Rebuild from log | 0.6B–4B within one context; utilization doubtful (§2.3) |
| B. Titans-style side memory | Gradient step per chunk | ~1.3–8 MB | Yes (Titan-Llama, 1B Llama) | Rebuild from log | None on Qwen |
| C. Sparse slots (PKM) | Sparse gradient on touched rows | ~8 KiB per slot | Yes, additive retrofit | Per slot, exact | Qwen2.5-0.5B only |
| **D. Amortized writer (RPMem, Doc-to-LoRA)** | **One forward pass** | **~37 MiB, constant** | **Yes** | Rebuild from log | **Qwen3-8B, PERMA 85.5%** |
| E. Hybrid recurrent state carry-over (Qwen3.5 / Qwen4 Gated DeltaNet) | None: save the state | Per-sequence state, ~0.05 GB for Qwen3.5-9B (shortlist estimate) | Yes | Drop the state | Qwen3.5 4B → 9B state handoff lowers NLL by 0.75 nats/token ([LatentPort](https://arxiv.org/abs/2609.25053v1)); not tested across sessions |
| F. Per-user rows in a conditional-memory lookup table (Qwen4 n-gram table, DeepSeek Engram) | Sparse write to a few rows | Small; rows live in CPU RAM | Yes | Per row, exact | **None**: an idea, no one has tried per-user writes |

Reading:

- **D is the most efficient write path and the best-evidenced on Engram's exact base.** It replaces test-time backprop with a forward pass and keeps the state constant in size. Its costs are a one-off shared training run (~338 GPU-hours in RPMem, inside Phase 1's 700–1,500 budget) and the privacy constraint on what that run may see.
- **E is nearly free and should be a baseline, not the design.** Hybrid recurrent state is fixed-size, and landscape §6 already notes that fixed-state memories cannot do every kind of recall. But saving and reloading a Qwen3.5-9B DeltaNet state across sessions costs nothing to try and tells us how much "memory for free" a hybrid gives.
- **F is the genuinely new architectural idea.** Qwen4 shows a production model where a large, sparsely read lookup table sits outside GPU memory. If per-user overlay rows could be written into such a table, it would give Design C's exact per-fact deletion at almost no serving cost. It is speculative: the table is keyed by token n-grams, not by facts, and nothing shows it can store new associations. Worth a design note, not a GPU run yet.
- **Don't build a new architecture from scratch.** Every result above keeps a pretrained Qwen frozen and adds a small module. That is also what Engram's privacy story needs. A from-scratch LLM stays the separate learning project Matt mentioned, not Engram's path.

## 4. Proposed architecture (revision of the README diagram)

1. **Frozen Qwen3-8B** (4-bit for serving, per PR #21). Unchanged.
2. **Within a session:** ordinary context.
3. **Session end, fast memory = Design D.** A shared session compiler, trained only on synthetic sessions from `engram-bench`'s generator and the Phase 1 corpus, maps the session to a latent update; a learned gate merges it into the user's state; a decoder emits a LoRA at question time. Design B stays as the gradient-written comparator.
4. **Sleep:** unchanged in principle (synthesise, then distil from an in-context teacher), but the target can now be the same LoRA space the decoder writes into, so sleep refines the state rather than training a second adapter. Track general-ability drift per night (§2.4).
5. **Facts that must be exact or deletable:** the retrieval log, and later sparse slots (C) or lookup rows (F) if those retrofits work at 8B.
6. **Deletion:** destroy the user's state and key; for one item, rebuild the state by re-running the compiler over the log without it. Because writing is one forward pass, rebuilding 64 sessions is cheap, which is a real advantage over gradient designs.

## 5. Experiments, in order of cost

| # | Experiment | Compute | Decides |
|---|---|---|---|
| E1 | Mem0 (B5) on the full 10-user pilot, already proposed | No GPU (subscription models) | How high the bar is for H4's co-primary |
| E2 | Check whether RPMem code and weights are released; if so, run it on `engram-bench` dev with Qwen3-8B, including forget, update and the leakage harness | A few GPU-hours of inference if weights exist | Whether Design D clears H1 and H4 before we train our own |
| E3 | Hybrid state carry-over baseline: Qwen3.5-9B, save the DeltaNet and conv state at session end, reload next session | ~1 GPU-hour on the GPU day | How much a hybrid remembers for free (option E) |
| E4 | Add to the planned TTT-NTP reproduction on Qwen3-0.6B: zero the fast-weight updates at inference and measure the drop, plus a write-then-wipe arm | No extra runs beyond the planned 40–70 GPU-hours | Whether Design A's fast weights carry anything; drop A if not |
| E5 | Train a small amortized writer at Qwen3-0.6B/1.7B on synthetic sessions only (RPMem's stage 1 objective) and compare with B4 LoRA after a wipe | Rough guess 20–60 GPU-hours at ≤1.7B (**our assumption**) | Whether Design D works without user data |
| E6 | Additive sparse-memory retrofit at Qwen3-1.7B, then 8B | 0.5B result exists; 1.7B is a modest run | Container decision G6 |

E1 needs no GPU. Everything else needs Matt's go-ahead for each launch, per the standing rule.

## 6. Changes this implies for other documents (not edited here)

- **fast-memory-design.md:** add Design D; note §2.3 as a risk to Design A.
- **phase-1-preregistration.md:** the fixed setup does not name a fast-memory design, so adding D needs no amendment. If RPMem itself is run, report it as an external comparator (exploratory), not as E-fast.
- **README "Where the evidence points":** add the amortized-writer result and the utilization warning.
- **open-questions.md:** OQ1 gains a second route (amortized writing); OQ11 applies to the compiler.

## Sources (opened 2026-12-26)

- RPMem: https://arxiv.org/html/2609.23466 (partly read; main table garbled)
- Limited fast-weight utilization: https://arxiv.org/abs/2612.20740 via https://arxivsignals.io/papers/2612.20740
- Doc-to-LoRA: https://arxiv.org/abs/2602.15902 (abstract only)
- Microfitting: https://arxiv.org/abs/2611.20258
- Importance-prioritized replay: https://www.alphaxiv.org/abs/2612.importance-prioritized-replay-lora-consolidation
- Sparse memory finetuning on Qwen2.5-0.5B: https://arxiv.org/html/2605.03229, https://www.alphaxiv.org/abs/2604.05248
- LatentPort: https://arxiv.org/abs/2609.25053v1
- Qwen4-35B-A3B: https://sysart.consulting/insights/qwen-4-self-hosting/ and https://www.geeky-gadgets.com/alibaba-qwen-4-35b-ngram-module/ (secondary sources; the model card was not opened)
- Not readable this session (fetch limit): "How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory", https://arxiv.org/html/2612.28608v1, which bears directly on option E.
