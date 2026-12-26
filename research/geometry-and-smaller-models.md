# Geometry and a smaller Engram

*Draft, 2026-12-26. Asks whether "geometric reasoning" offers a way to build Engram on a smaller, more efficient model than the 8B base recommended in [base-model-shortlist.md](base-model-shortlist.md). Every number below is the authors' claim, read from the paper on 2026-12-26; none is reproduced. Where a page was truncated and a number could not be read, the note says so.*

## Summary

- **"Geometric reasoning" means at least six different things in the 2025–26 literature.** Only two of them make a language model smaller, and neither is new: compression guided by the geometry of the weights and activations (rotation and lattice quantization, intrinsic-dimension pruning), and constraining the geometry of updates so that many small writes do not interfere (orthogonal and null-space writes). The rest either target long math reasoning chains, which Engram does not produce, or have no evidence on language.
- **The cheapest "smaller model" is a quantized 8B, not a smaller base.** On Qwen3, GPTQ 4-bit 8B keeps MMLU at 73.4 (FP16: 74.7), while FP16 Qwen3-4B scores 69.7 and takes more memory ([Zheng et al. 2025](https://arxiv.org/abs/2505.02214), Table 4). Below 4 bits both collapse to chance.
- **Memory methods seem to need about 8B.** Two 2026 memory papers ran the same method at several sizes. TSUBASA's evolving memory helps only above 8B ([2604.07894](https://arxiv.org/abs/2604.07894)). Latent Personal Memory loses to plain retrieval at 1.7B and beats it at 4B and 8B ([2606.20911](https://arxiv.org/abs/2606.20911)). That argues against dropping below 4B.
- **One geometric result is a warning for Engram's deletion story.** Sequence models trained to memorize facts store them as a global geometry over all entities rather than as independent lookups, and the authors expect that to hurt editing and unlearning ([Noroozizadeh et al.](https://arxiv.org/abs/2510.26745)). Shown only on synthetic graphs, but it is one more reason to keep each user in a separate, droppable module.
- **Recommendation.** Do not adopt a geometric architecture. Keep Qwen3-8B as the research base, and add two cheap things: (1) a size-and-precision ladder (Qwen3-4B, 8B, 8B-GPTQ-4bit) on the B0/B3/B4 baselines during the GPU day, and (2) orthogonal or null-space-constrained writes as an ablation for fast memory and the nightly adapter (open question 9).

---

## 1. Six meanings of "geometric", and what each offers

| Meaning | Representative work | Makes the model smaller? | Fits Engram? |
|---|---|---|---|
| A. Reasoning as a trajectory through hidden-state space | GLR, The Geometric Reasoner, "Flowing logics", manifold separability | Shorter reasoning, not fewer parameters | Low: Engram's answers are short |
| B. Non-Euclidean (hyperbolic) representations | HypLoRA | No | Untested; numbers not verified |
| C. Geometry of weights during training | mHC, Muon, modular manifolds | No; helps pretraining stability | Only for training the memory module |
| D. Geometry-aware compression | QuIP#, rotations for quantization, PCA-guided width pruning | **Yes** | **Yes, for serving** |
| E. Geometry of how facts are stored | "Deep sequence models memorize geometrically" | No | **Yes, as a risk to deletion** |
| F. Geometric deep learning (equivariance, geometric algebra, tiny recursive nets) | GATr, Versor, TRM | Yes, but only where data has spatial symmetry | No evidence on language |

### A. Latent geometric reasoning

- **Geometric Latent Reasoning** ([2606.02248](https://arxiv.org/abs/2606.02248), [code](https://github.com/idiap/GLR)). A ~1–4M-parameter linear head predicts a step in embedding space, and the model "thinks" in those continuous steps before writing text. Qwen3-0.6B to 8B, fine-tuned (only the input embeddings frozen) on 10K math examples. At 1.7B, the median number of steps to a correct answer falls by 77–81% on GSM8K, MATH500 and SVAMP, and latency on MATH500 by 5.3× (45.7 s to 8.6 s). At tight budgets it wins by a lot (GSM8K at 256 steps: CoT-SFT 0.1%, GLR 63.7%), but with the full budget plain chain-of-thought "recovers and often outperforms" it. Math only.
- **The Geometric Reasoner** ([2601.18832](https://arxiv.org/abs/2601.18832)). Training-free search over latent anchors on Qwen3-8B. It beats the base by up to about 13 points of pass@k AUC, but ties or beats the strongest RL baseline by under a point, at 1.1× the inference cost.
- **Interpretability work** on Qwen3-0.6B to 8B ([2510.09782](https://arxiv.org/abs/2510.09782), [2602.20338](https://arxiv.org/abs/2602.20338)) finds that logical structure shows up in the velocity and curvature of hidden-state trajectories, and that intermediate answers become linearly separable just before they are written. Neither paper trains anything or measures efficiency.
- **For Engram.** These save tokens on long reasoning chains. Engram's benchmark answers are a sentence long, and thinking is turned off for benchmarks. A latent-reasoning head would also change the base model, which Engram keeps frozen. Not worth pursuing now.

### B. Hyperbolic representations

- **HypLoRA** ([2410.04010](https://arxiv.org/abs/2410.04010), NeurIPS 2025) measures token embeddings of LLaMA-3-8B, Gemma-7B and others as strongly tree-like (relative δ-hyperbolicity 0.06–0.12, where a tree is 0 and a sphere 0.99), and proposes LoRA that works on the hyperbolic manifold. The abstract reports "substantial" gains on arithmetic and commonsense reasoning. **The results table could not be read** (page truncated twice), so the size of the gain over LoRA is unverified.
- **For Engram.** A per-user adapter is a LoRA, so HypLoRA could be dropped in as one B4 variant. It does not make the base smaller. Low priority until its numbers are checked.

### C. Geometry of weights during training

- **mHC** ([2512.24880](https://arxiv.org/abs/2512.24880), ICML 2026) constrains residual mixing matrices to the doubly-stochastic set to stabilize large-scale pretraining, at 6.7% extra training time. Its benchmark tables were not in the parts of the page that could be read.
- **Muon and other manifold-constrained optimizers** are likewise about training dynamics (not read in full for this note).
- **For Engram.** The base is frozen, so these apply only to training Engram's own memory module. LaCT already found Muon the best inner optimizer for fast weights ([fast-memory-design.md §1.5](fast-memory-design.md)), which is a reasonable default for Design B.

### D. Geometry-aware compression (the real "smaller model" lever)

- **Quantization on Qwen3** ([2505.02214](https://arxiv.org/abs/2505.02214), Table 4, group size 128):

  | Model | FP16 MMLU | 8-bit (GPTQ) | 4-bit GPTQ | 4-bit AWQ | 3-bit AWQ |
  |---|---|---|---|---|---|
  | Qwen3-8B | 74.7 | 74.7 | 73.4 | 69.3 | 33.2 |
  | Qwen3-4B | 69.7 | 69.7 | 67.6 | 64.1 | 31.5 |

  8-bit is lossless. 4-bit GPTQ costs 1.3 points at 8B. 3-bit and below collapse. Using the shortlist's 0.55 bytes per parameter, 8B at 4 bits is about 4.5 GB of weights against about 8 GB for 4B in bf16.
- **Rotations and lattices.** QuIP# ([2402.04396](https://arxiv.org/abs/2402.04396)) rotates weights with a randomized Hadamard transform so they become roughly Gaussian, then quantizes them in 8-dimensional blocks with an E8-lattice codebook, which is what makes 2–3 bits workable on Llama 2. A June 2026 survey of 43 transform methods ([2608.25188](https://arxiv.org/abs/2608.25188)) finds that which rotation helps depends on the number format (MXFP4 vs NVFP4) and that a rotation can hurt on an ideal floating-point grid. Its numeric results were not in the readable part.
- **Intrinsic-dimension pruning** ([2611.32782](https://arxiv.org/abs/2611.32782), NeurIPS 2026). Measuring how many principal components each layer's MLP actually uses, then pruning width per layer to match, beats uniform pruning under distillation. With Qwen3-8B as teacher: 67.48 vs 65.20 on a 5-task average, and after SFT, ARC-C 85.58 vs 74.57. The gain is small for 1B-class teachers (under 0.6 points), students trained on only 1.6–4.2B tokens, and the uneven widths ran 5.3% slower in vLLM.
- **For Engram.** Quantization is the mature, no-research way to shrink the served model, and Phase 3 already assumes it ([experiment-plan.md](experiment-plan.md)). Two Engram-specific unknowns: whether a per-user LoRA or fast-memory delta trained against a bf16 base still works on a 4-bit base, and whether quantization hurts stored personal facts more than MMLU suggests. Allen-Zhu and Li find int4 cuts knowledge capacity from about 2 to about 0.7 bits per parameter in their synthetic setting ([2404.05405](https://arxiv.org/abs/2404.05405)), though that concerns facts stored in the quantized weights, whereas Engram's user facts live in an unquantized module. Both are cheap to measure on the GPU day. Distilling a custom pruned student is a Phase 3 option at best: it needs billions of tokens of training and breaks the tokenizer-and-architecture ladder the plan relies on.

### E. How facts are stored

- **"Deep sequence models tend to memorize geometrically; it is unclear why"** ([2510.26745](https://arxiv.org/abs/2510.26745), ICML 2026). Transformers and Mamba trained to memorize the edges of a graph store them as embeddings that encode the whole graph's structure (close to Laplacian eigenvectors), not as independent key-value pairs. That lets them answer multi-hop questions they were never trained on. The authors suggest this may help discovery but hurt editing, unlearning and exact retrieval, and cause false associations. Symbolic graphs and models trained from scratch only; they call the jump to natural language "highly non-trivial". The paper also shows the geometric form is *not* more compact, so it offers no size savings.
- **For Engram.** If personal facts written into a dense adapter spread into a global geometry, deleting one item by gradient edits gets harder. That supports the existing plan to delete by rebuilding from the log or by dropping slots (OQ12), and adds a concrete test: after "forget X", probe for facts that were only *related* to X.

### F. Geometric deep learning and tiny networks

- **Equivariance** helps data and compute efficiency where the data has a symmetry. On 3D rigid-body simulation, the Geometric Algebra Transformer reaches about half the baseline's loss at each compute budget ([2410.23179](https://arxiv.org/abs/2410.23179)). Text has no such symmetry.
- **Versor** ([2602.10195](https://arxiv.org/abs/2602.10195)) claims a 6.6K-parameter geometric-algebra model beats Transformers on n-body physics. Its language results were in a truncated section, and nobody has replicated it.
- **Tiny Recursive Model** ([2510.04871](https://arxiv.org/abs/2510.04871)): 7M parameters, 45% on ARC-AGI-1 and 87% on Sudoku-Extreme. It maps grids to grids and is not a language model. A follow-up ([2512.11847](https://arxiv.org/abs/2512.11847)) finds accuracy falls from 40% to 0% without the puzzle's ID token, 1,000-sample voting adds 11 points, and most of the accuracy comes from the first recursion step.
- **For Engram.** No path to a smaller conversational model here.

## 2. Does Engram need 8B?

- **Evidence that memory needs scale.**
  - TSUBASA (Qwen3, LoCoMo F1): at 4B and 8B, a static memory beats an evolving one, and the evolving memory only pays off above 8B. Its best result at 4B is 32.8 F1, against 34.5 at 8B.
  - Latent Personal Memory (frozen Qwen3, PersonaMem accuracy): LPM, a learned per-user memory, trails retrieval at 1.7B (30.1 vs 31.9), then beats it at 4B (44.7 vs 42.4) and 8B (48.2 vs 44.5). Full context stays ahead at every size.
  - Both papers keep a frozen or LoRA-tuned base, which is Engram's setting.
- **Evidence that a smaller base is not ruled out.** The Phase 1 literature mostly works at 4B: TTT-NTP and In-Place TTT run their main results on Qwen3-4B, LSTMem on Qwen3-4B-Instruct ([fast-memory-design.md](fast-memory-design.md)). Qwen3.5-4B is Apache-2.0, has a base checkpoint and 262K native context, but is a hybrid model with a vision encoder, so it would not share architecture with Qwen3-8B ([model card](https://huggingface.co/Qwen/Qwen3.5-4B)).
- **Reading.** Research at 4B is cheaper and well supported. A deployed Engram below 4B looks risky on current evidence. A quantized 8B gives most of the size benefit without the capability loss.

## 3. Recommendations

1. **Keep Qwen3-8B as the research base.** Nothing here justifies a geometric architecture, and the frozen-base premise rules out methods that retrain the base (A, C).
2. **Add a size-and-precision ladder to the GPU day** ([docs/aws-gpu.md](../docs/aws-gpu.md)), on the arms it already runs (B0, B3, B4):
   - Qwen3-4B (bf16), Qwen3-8B (bf16), Qwen3-8B (GPTQ 4-bit).
   - For B4, train the LoRA on bf16 and also evaluate it on the 4-bit base.
   - Decision rule (proposed): if 8B-4bit is within the 95% CI of 8B-bf16 on every category, make 4-bit the serving default. If 4B is within the CI of 8B on B3 and B4, run the Phase 1 reproductions at 4B first.
   - The extra arms add an estimated 1–2 hours to the day on the same g6e.xlarge (**our assumption**, untimed). Like the rest of the GPU day, this needs Matt's go-ahead for the launch.
3. **Add orthogonal and null-space writes as a Phase 1 ablation** for fast memory and the nightly adapter, alongside AC4's projection bounds ([adaptive-control-and-test-time-memory.md](adaptive-control-and-test-time-memory.md)). Prior evidence is modest: OLieRA beats the next-best orthogonal method by 0.1 points on LLaMA-7B ([2509.06100](https://arxiv.org/abs/2509.06100)), and AlphaEdit and StableEdit work on fact triples (landscape §10). The question for Engram is whether it slows the collapse under hundreds of sleeps (OQ9), which none of them test.
4. **Add a related-fact probe to the forget category**, motivated by section 1E: after a forget request, ask about facts linked to the forgotten one and check none of the forgotten content resurfaces.
5. **Park** latent reasoning heads, hyperbolic LoRA and equivariant or geometric-algebra architectures. Revisit HypLoRA only if its table checks out and B4 turns out to be the bottleneck.

## Sources fetched (2026-12-26)

arXiv full text or HTML (parts as noted above): [2606.02248](https://arxiv.org/abs/2606.02248), [2601.18832](https://arxiv.org/abs/2601.18832), [2510.09782](https://arxiv.org/abs/2510.09782), [2602.20338](https://arxiv.org/abs/2602.20338), [2410.04010](https://arxiv.org/abs/2410.04010) (results table not read), [2512.24880](https://arxiv.org/abs/2512.24880) (results not read), [2505.02214](https://arxiv.org/abs/2505.02214), [2402.04396](https://arxiv.org/abs/2402.04396), [2608.25188](https://arxiv.org/abs/2608.25188) (results not read), [2611.32782](https://arxiv.org/abs/2611.32782), [2510.26745](https://arxiv.org/abs/2510.26745), [2404.05405](https://arxiv.org/abs/2404.05405), [2410.23179](https://arxiv.org/abs/2410.23179), [2602.10195](https://arxiv.org/abs/2602.10195), [2510.04871](https://arxiv.org/abs/2510.04871), [2512.11847](https://arxiv.org/abs/2512.11847), [2509.06100](https://arxiv.org/abs/2509.06100), [2604.07894](https://arxiv.org/abs/2604.07894), [2606.20911](https://arxiv.org/abs/2606.20911). Also the [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B).
