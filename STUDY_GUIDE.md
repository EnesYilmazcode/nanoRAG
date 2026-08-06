# nanoRAG: Building the Fastest RAG from Scratch

### A from-scratch study guide — understand every nanosecond before you write a line of C++

*A self-study curriculum covering retrieval-augmented generation from embeddings to hand-tuned SIMD kernels. 12 chapters, each independently fact-checked (correctness) and clarity-reviewed (pedagogy) before assembly.*


---


## Introduction

A large language model is a brilliant student sitting a closed-book exam. It reasons beautifully and writes fluently, but when the question covers material printed after it stopped studying — or locked inside your company's private handbook — it does something dangerous: rather than admit ignorance, it *confidently invents* a plausible-sounding answer. **Retrieval-Augmented Generation (RAG)** hands that student the right books and says, "open book — but flip to the right page *fast*." The model still supplies the reasoning and the prose; the corpus supplies the facts. **nanoRAG: Building the Fastest RAG from Scratch** is a study guide about the second half of that sentence — the *flip to the right page fast* — built up from the silicon, one nanosecond at a time.

The mental model that anchors the whole guide is simple and load-bearing: **RAG = retrieval + generation.** Generation owns the *clock* (in a typical request it is ~96-99% of wall-clock time), but retrieval owns the *craft*. Generation is mostly someone else's matrix-multiply on a GPU; retrieval is *your* graph traversal, *your* cache behavior, *your* SIMD kernels — a self-contained arena where the deep systems CS actually lives. So this guide deliberately plays the **fastest-retrieval / throughput** game (queries per second, vector-DB backends, offline eval), not the end-to-end game where Amdahl's law makes a 10x retrieval win invisible behind a 2-second LLM. We build retrieval because it is the part we control, the part that scales with corpus size and query volume, and the part where understanding the machine pays off.

The philosophy is **understand every nanosecond.** We do not treat any layer as magic. We open the embedding model (text becomes a learned point in meaning-space), make "near" precise (dot product, cosine, the normalization trick), build the brute-force oracle that defines ground truth, and then earn our speed through exactly three multiplicative moves: **don't look at everything** (HNSW graphs, IVF cells), **make each comparison cheaper** (product quantization, scalar quantization), and **use the hardware fully** (SIMD lanes, cache-friendly layout, prefetch). Each idea is built from the dirt up — analogy first, then math, then a worked numeric example, then the C++ that makes it real, then the pitfalls that bite everyone.

The honest goal is not to dethrone FAISS — that is a multi-year research career. It is to *match or approach* the in-RAM, single-node leaders (HNSWlib's neighborhood) on a focused, read-heavy workload **while being able to explain, down to the cache line, why your numbers are what they are.** That mastery — SIMD, the memory hierarchy, ANN algorithms, and honest benchmarking — is the real deliverable. By the end you will have a runnable C++ engine, an oracle to measure it against, and a recall-vs-latency Pareto curve you can defend. Let's flip to the right page.


---


## How to Use This Guide

The twelve sections form a deliberate dependency chain: each one earns the right to exist by closing a gap the previous one opened. You can stop after any section and have a coherent picture, but the ordering below is the path of least confusion.

### The dependency spine

```
   1  Big Picture (why RAG, where time goes, the 3 ideas)
        │
        ├─ 2  Embeddings (text → vectors; the "meaning-space")
        │       │
        │       └─ 3  Geometry of Similarity (dot, cosine, normalization)
        │               │
        │               └─ 4  Brute Force (the exact oracle; O(N·d))
        │                       │
        │        ┌──────────────┼──────────────┐
        │        │              │              │
        │   5 HNSW          6 Quant/PQ/IVF   7 SIMD/Cache
        │  (fewer cmps)    (cheaper cmps)   (use the HW)
        │        └──────────────┼──────────────┘
        │                       │
        │                  8  Putting It Together (stack all 3)
        │                       │
        │       ┌───────────────┼───────────────┐
        │       │               │               │
        │   9 Benchmarking  10 Landscape    11 Hiding LLM Latency
        │  (measure "fast")  (the players)   (end-to-end reality)
        │                       │
        └───────────────── 12  Build Plan (C++ roadmap + layout)
```

**Reading notes on what builds on what:**

- **Sections 1-4 are the foundation and are strictly sequential.** Section 1 frames the whole project (Amdahl's law, the three ideas). Section 2 produces the vectors; Section 3 defines how to compare them (and the normalization trick reused everywhere); Section 4 builds the brute-force oracle that *every* later section measures against. Do not skip Section 4 — without the oracle you cannot compute recall.
- **Sections 5, 6, 7 are the three ideas and are mutually parallel.** They map one-to-one onto Section 1's spine: 5 = *fewer comparisons* (HNSW), 6 = *cheaper comparisons* (quantization/PQ/IVF), 7 = *use the hardware* (SIMD/cache). They can be read in any order, but 7 explains *why* 5 and 6 exist (reducing memory traffic), so reading 5 → 6 → 7 lets 7 tie the knot.
- **Section 8 only makes sense after 5-7** — it shows how real systems (IVF-PQ, HNSW, DiskANN) stack all three ideas.
- **Sections 9-11 depend on 4-8.** Benchmarking (9) needs the oracle (4) and the knobs `ef`/`nprobe` (5, 6). The landscape (10) and latency-hiding (11) assume you know the mechanics.
- **Section 12 is the capstone** and references almost everything — read it last (or keep it open as a build companion).

### A suggested afternoon schedule (~4-5 hours)

| Time | Read | Why |
|---|---|---|
| 0:00-0:30 | §1 Big Picture | Get the frame and the three ideas; the rest hangs off this. |
| 0:30-1:15 | §2 Embeddings + §3 Geometry | Understand what a vector *is* and what "near" means. |
| 1:15-1:45 | §4 Brute Force | Build the oracle in your head; it's the ruler for everything. |
| 1:45-2:45 | §5 HNSW | The centerpiece. Slowest read, highest payoff. Take breaks. |
| 2:45-3:15 | §6 Quantization/PQ/IVF | The second multiplicative lever. |
| 3:15-3:45 | §7 SIMD/Cache | The "fastest from scratch" obsession; ties 5+6 together. |
| 3:45-4:05 | §8 Putting It Together | See the three ideas composed into real indexes. |
| 4:05-4:35 | §9 Benchmarking | Learn to make a "faster" claim that survives scrutiny. |
| 4:35-5:00 | §12 Build Plan | The C++ roadmap; what to write tonight. |

Sections **10 (Landscape)** and **11 (Hiding LLM Latency)** are best saved for a second sitting — they widen the context (other systems, end-to-end UX) rather than deepening the core engine, so they reward a fresh head.

### If you only read 3 sections

For the reader who wants the irreducible core of *fast retrieval from scratch*:

1. **§5 — HNSW Deep Dive.** The single most important algorithm in modern vector search, and the centerpiece of nanoRAG. If you internalize the layered graph, the `ef`-beam, and the neighbor-selection heuristic, you understand 80% of the field.
2. **§7 — Using the Hardware (SIMD, Cache, Memory Bandwidth).** The section that earns the word "fastest." It reframes everything: your dataset's most important property is whether it fits in cache, and the real enemy is memory traffic — which is *why* §5 and §6 exist.
3. **§4 — Brute Force.** The humble, mandatory oracle. You cannot measure, tune, or trust anything approximate without it. Short, foundational, non-negotiable.

(Runner-up if you can stretch to four: **§1**, for the Amdahl framing that explains *why* this whole project is a defensible thing to build.)


---


## Table of Contents

1. [The Big Picture: What RAG Is and Where the Time Goes](#1-the-big-picture-what-rag-is-and-where-the-time-goes)
2. [Embeddings Demystified: From Text to Vectors](#2-embeddings-demystified-from-text-to-vectors)
3. [The Geometry of Similarity: Dot Product, Cosine, and Normalization](#3-the-geometry-of-similarity-dot-product-cosine-and-normalization)
4. [Exact Search: The Brute-Force Baseline](#4-exact-search-the-brute-force-baseline)
5. [ANN Idea #1 — Navigating a Graph: HNSW Deep Dive](#5-ann-idea-1-navigating-a-graph-hnsw-deep-dive)
6. [ANN Idea #2 — Cheaper Comparisons: Quantization, PQ, and IVF](#6-ann-idea-2-cheaper-comparisons-quantization-pq-and-ivf)
7. [ANN Idea #3 — Using the Hardware: SIMD, Cache, and Memory Bandwidth](#7-ann-idea-3-using-the-hardware-simd-cache-and-memory-bandwidth)
8. [Putting It Together: How Real Systems Stack the Three Ideas](#8-putting-it-together-how-real-systems-stack-the-three-ideas)
9. [Measuring "Fast": Benchmarking Methodology](#9-measuring-fast-benchmarking-methodology)
10. [The Landscape: Existing Systems and What Each Optimizes](#10-the-landscape-existing-systems-and-what-each-optimizes)
11. [End-to-End: Hiding LLM Latency](#11-end-to-end-hiding-llm-latency)
12. [The Build Plan: C++ Roadmap and Memory Layout](#12-the-build-plan-c-roadmap-and-memory-layout)
- [Notation Reference](#notation-reference)
- [Glossary](#glossary)
- [Further Reading](#further-reading)
- [Editor's Notes: Completeness Audit](#editors-notes-completeness-audit)


---


## Notation Reference

A single reference for every mathematical symbol used across the guide. Vectors are lowercase; the same symbol may appear as a point (in space) or an arrow (from the origin) — they mean the same thing.

| Symbol | Meaning |
|---|---|
| `q` | The query vector — a user's text embedded into the same space as the documents. |
| `x_i` | The `i`-th database (document) vector, one per indexed chunk, `i = 1..N` (or `0..N-1`). |
| `x` | A generic database vector when the index isn't needed; also a generic vector in identities. |
| `a`, `b`, `u`, `v` | Generic vectors used in distance/similarity identities and worked examples. |
| `N` | Number of vectors in the corpus / index (the running example uses `N = 1,000,000`). |
| `d` | Embedding dimensionality — the length of each vector (the running example uses `d = 768`). |
| `d*` (`d/m`) | PQ sub-vector dimensionality: `d` divided by the number of subquantizers `m`. |
| `d_padded` | `d` rounded up to a multiple of 16 floats so one array feeds AVX2/AVX-512 with no scalar tail. |
| `k` | Number of nearest neighbors to return (top-`k`); also k-means cluster count = 256 in PQ codebooks. |
| `a · b`, `q · x`, `⟨a,b⟩` | Dot (inner) product: `sum_{i} a_i * b_i` — `d` multiplies and `d-1` adds. |
| `\|\|a\|\|` | L2 norm (Euclidean length) of `a`: `sqrt(a · a) = sqrt(sum_i a_i^2)`. |
| `\|\|a - b\|\|` | Euclidean (L2) distance between `a` and `b`; lower = more similar. |
| `\|\|a - b\|\|^2` | Squared L2 distance: `\|\|a\|\|^2 - 2(a·b) + \|\|b\|\|^2`; `= 2 - 2(a·b)` for unit vectors. |
| `â` (`a_hat`) | Unit-normalized vector: `a / \|\|a\|\|`, length exactly 1 (on the unit sphere). |
| `θ` (`theta`) | Angle between two vectors; small θ = aligned = similar. |
| `cos(θ)` | Cosine similarity: `(a·b) / (\|\|a\|\| \|\|b\|\|)`, in `[-1, 1]`; equals the dot product for unit vectors. |
| `sim(u, v)` | Generic similarity function (usually cosine) used in contrastive learning. |
| `R^d`, `R^768` | The `d`-dimensional real vector space where embeddings live. |
| `embed(text)` | The learned map `text → R^d` implemented by the embedding model. |
| `τ` (`tau`) | Temperature in InfoNCE (e.g. 0.05), and separately the cosine threshold for a semantic-cache hit. |
| `L` | The training loss (e.g. InfoNCE); minimized by gradient descent. |
| `ln`, `log` | Natural logarithm (base `e`) — the convention throughout (cross-entropy / InfoNCE). |
| `(a, p)`, `(a, n_j)` | Contrastive pairs: anchor + positive, and anchor + the `j`-th negative. |
| `recall@k` | `\|{approx top-k} ∩ {true top-k}\| / k`, averaged over queries; the accuracy metric vs the oracle. |
| `M` | HNSW max neighbors (degree) per node on upper layers (typ. 16-48). |
| `M_max` / `M_max0` | HNSW degree cap; `M_max0 = 2·M` at the dense base layer (layer 0), `M` above it. |
| `ef` / `efSearch` | HNSW query-time beam width (candidate-list size); the main recall/speed knob (`ef ≥ k`). |
| `efConstruction` | HNSW build-time beam width; larger = higher-quality graph, slower build. |
| `mL` | HNSW level-assignment scale, `mL = 1 / ln(M)`, used in `l = floor(-ln(U(0,1))·mL)`. |
| `l` | The randomly drawn top layer assigned to a newly inserted HNSW node. |
| `m` | PQ number of subquantizers (sub-vectors); code size in bytes (e.g. `m = 96` → 96 B/vector). |
| `LUT[j][c]` | PQ/ADC lookup table: partial distance from query subspace `j` to codebook centroid `c`. |
| `nlist` | IVF number of Voronoi cells (clusters); rule of thumb `nlist ≈ sqrt(N)`. |
| `nprobe` | IVF number of cells probed per query; the recall/speed dial (`nprobe = nlist` = brute force). |
| `r` | A residual vector `x - centroid(cell)` (PQ-coded in IVF-PQ); also a chosen neighbor in HNSW heuristic. |
| `p` | Amdahl's law: the fraction of total time spent in the part being optimized. |
| `s` | Amdahl's law: the speedup factor applied to that part. |
| `f` | Fan-out: number of component queries one user request waits on (tail-at-scale). |
| `p50 / p95 / p99 / p99.9` | Latency percentiles (e.g. p99 = 1-in-100 slowest); reported instead of the mean. |
| `O(·)` | Big-O complexity, e.g. `O(N·d)` brute force, `O(N log k)` heap selection, `O(M·log N + ef·M)` HNSW search. |
| `TTFT` / `TPOT` | Time-To-First-Token / Time-Per-Output-Token — the two LLM latency metrics. |


---


## 1. The Big Picture: What RAG Is and Where the Time Goes

Imagine a brilliant student sitting an exam. She has read enormous amounts, she reasons beautifully, and she writes fluently. But the exam covers a textbook published *after* she stopped studying, plus your company's internal handbook that she has never seen. If you force her to answer from memory alone — **closed book** — she will do something dangerous: rather than admit ignorance, she will *confidently invent* plausible-sounding answers. That is a **hallucination**.

Now hand her the textbook and the handbook and say: *"open book — but you only have 30 seconds, so flip to the right page fast."* Suddenly she's unstoppable. She still supplies the reasoning and the fluent prose; the book supplies the *facts*. This is **Retrieval-Augmented Generation (RAG)** in one image:

- The **smart student** = a Large Language Model (LLM).
- The **books on the desk** = your document corpus (the knowledge).
- **Flipping to the right page fast** = retrieval (this is where nanoRAG lives).
- The **closed-book bluffer** = a plain LLM with no retrieval — it hallucinates.

Hold this analogy in your head for the whole guide. Every optimization we make is some version of *"flip to the right page faster."*

### Why RAG exists: four concrete failures of a plain LLM

An LLM packs its knowledge into billions of frozen weights at training time. That design has four expensive failure modes, and RAG fixes each one by moving knowledge *out* of the weights and *into* a searchable store.

1. **Knowledge cutoff.** The model's weights freeze on some date. Ask about an event from last week and it cannot know — the textbook was printed before the event. Retrieval reads from a corpus you can update *today*, with no retraining.
2. **Hallucination.** When facts aren't in the weights, the model generates the *statistically likely-looking* continuation, which is often wrong but fluent. Grounding the prompt in retrieved, real text dramatically cuts this — the student is reading, not guessing.
3. **Private / proprietary data.** Your internal wiki, contracts, and codebase were never in the public training set and never will be. You cannot ship them to a model maker. RAG keeps them in *your* index and injects only the relevant snippets at query time.
4. **Cost of fine-tuning.** "Just bake the knowledge into the weights" means re-running an expensive training job every time a document changes — and it *still* doesn't give you citations or easy deletion ("forget this customer's data"). Updating an index is adding/removing a row. Fine-tuning is rebuilding the textbook from scratch.

> The deep idea: **fine-tuning changes how the student *thinks*; RAG changes what the student is allowed to *read*.** Most "the model doesn't know X" problems are reading problems, not thinking problems — so RAG is usually the cheaper, faster, more auditable fix.

### The full query pipeline

Here is the whole journey of a single user question, end to end. Read it top to bottom; the right column is a realistic latency budget per stage on a typical setup.

```
 STAGE                          WHAT HAPPENS                                  TYPICAL LATENCY
 ----------------------------------------------------------------------------------------------
 [1] User query                "What is our refund policy for EU orders?"          ~0 ms
        |
        v
 [2] Embed query               text  ->  q : a d-dim vector (e.g. d = 768)      ~5 - 50 ms
        |                       run the query through an embedding model
        v
 [3] ANN search                find the ~k nearest x_i to q in the index        ~1 - 10 ms   <== nanoRAG
        |                       (x_i = document vectors, one per indexed                       lives here
        |                       document, i = 1..N; N can be millions)
        v
 [4] Fetch top-k docs          map the k vector IDs back to their text          ~5 - 100 ms
        |                       (a key-value / disk / DB lookup)
        v
 [5] Build the prompt          stitch: system instructions + retrieved          ~0 - 5 ms
        |                       snippets + the user's question
        v
 [6] LLM generation            the "student" writes the answer,                 ~500 - 5000 ms  <== dominates
        |                       token by token, conditioned on the prompt                      wall-clock
        v
 [7] Answer                     "EU orders can be refunded within 30 days..."
```

A few things to internalize about each stage:

- **Embed query (`q`).** The user's text becomes a single vector `q` in `R^d`. This is the *same* embedding model used to build the index — query and documents must live in the same geometric space, or "nearby" means nothing. (We treat embeddings as a black box for now; the *Embeddings & Vector Space* section opens it.)
- **ANN search.** "ANN" = **Approximate Nearest Neighbor**. We do *not* scan all `N` vectors (that's exact, brute-force kNN, covered in *Brute-Force Search & the Distance Kernel*). We use an index that finds *almost* the true neighbors — the `~k` closest document vectors `x_i` (one per indexed document, `i = 1..N`) — while looking at a tiny fraction of the data. This is the heart of the guide.
- **Fetch top-k.** ANN returns *IDs* (integers), not text. We then look up the actual passages — often the sneaky-slow stage if it touches disk or a remote database.
- **Build prompt + generate.** The retrieved snippets are pasted into the prompt as context; the LLM reads them and writes the answer. Generation is sequential (one token at a time), which is why it's by far the slowest stage.

### Where the time *actually* goes — and the trap that follows

Add up a realistic budget for one query:

```
embed query     ~ 30 ms
ANN search      ~  3 ms     <- everything nanoRAG optimizes
fetch docs      ~ 20 ms
build prompt    ~  1 ms
generation      ~ 1500 ms
-----------------------------
TOTAL           ~ 1554 ms
                  ^^^^
   generation alone is ~96% of wall-clock
```

This is the single most important fact in the whole guide, and it cuts two ways.

**Amdahl's law** formalizes the trap. If a stage is fraction `p` of total time and you speed *that stage* up by factor `s`, the overall speedup is:

```
speedup_total = 1 / ( (1 - p) + p/s )
```

Plug in retrieval (embed + ANN + fetch ~= 53 ms out of 1554 ms, so `p ~= 0.034`) and suppose we make *all of retrieval* *infinitely* fast (`s -> infinity`, retrieval drops to 0):

```
speedup_total = 1 / ( (1 - 0.034) + 0 ) = 1 / 0.966 ~= 1.035x
```

Making **all of retrieval literally instant** speeds up the *end-to-end* answer by about **3.5%**. And nanoRAG's actual target is narrower still: the ANN stage alone (~3 ms of that 53 ms). Zeroing *just ANN* gives `p ~= 3/1554 ~= 0.0019`, a **~0.2%** end-to-end win. From the user's stopwatch, a brilliant ANN optimization is nearly *invisible* when generation dominates. (The *Putting It Together: End-to-End Benchmarks & Amdahl's Law* section — Section 11 — revisits this with measured numbers.)

So why does this entire project obsess over those 3 milliseconds? Because **there are two completely different games**, and you must know which one you're playing.

| The game | What you minimize | When it's the right game | Does Amdahl's law hurt you? |
|---|---|---|---|
| **Fastest retrieval** | Latency of stages [2]-[4] only (and throughput: queries/sec) | The LLM is elsewhere/parallel; you serve *many* queries; you're a vector-DB or search backend; reranking (re-scoring candidates); offline eval (millions of test queries in a batch) | No — generation isn't in your budget |
| **Fastest end-to-end** | Total wall-clock to the user's answer | One user, one synchronous answer | Yes — generation dwarfs everything |

nanoRAG plays the **fastest-retrieval** game, and that is a *deliberate, defensible* choice, not a contradiction of Amdahl's law:

- **Throughput, not just latency.** A server answering 50,000 queries/sec spends *all* its CPU in retrieval if generation is offloaded to GPUs or another service. Here retrieval *is* the bottleneck, so — when retrieval is what you're paying for — a 3x speedup is a 3x cheaper machine bill.
- **Generation is increasingly parallel/elsewhere.** Batching, GPU streaming, and speculative decoding shrink generation's share; the moment it stops dominating, retrieval pops to the top of the profile.
- **It's where the deep systems CS lives.** Generation speed is mostly someone else's matrix-multiply on a GPU. Retrieval is *your* graph traversal, *your* cache behavior, *your* SIMD kernels — a perfect, self-contained arena to learn how to make code genuinely fast on real hardware.

> **Key insight:** Generation owns the *clock*, but retrieval owns the *craft*. We optimize retrieval because it's the part *we* build, it's the part that scales with corpus size and query volume, and it's the part where understanding the machine pays off.

### The three ideas of fast ANN (the spine of this guide)

Brute force checks `q` against all `N` vectors, each comparison costing `O(d)` work — so `O(N*d)` per query. With `N = 1,000,000` and `d = 768`, that's ~768 million multiply-adds *per query*. Every ANN technique in this guide is one of exactly **three moves** to shrink that number:

```
Brute force cost  =        N        x         d            x   (cost per op)
                          ^^^                ^^^                    ^^^
   Idea 1: DON'T LOOK AT EVERYTHING   Idea 2: CHEAPER COMPARISON   Idea 3: USE THE
   shrink the N you touch             shrink/quantize per-vector   HARDWARE FULLY
   (graphs / HNSW, IVF, trees)        work (PQ, scalar quant,      (SIMD, cache layout,
                                       fewer dims)                  prefetch, threads)
```

1. **Don't look at everything.** Just as you find a word in a dictionary by jumping to roughly the right region instead of reading every entry, these structures pre-organize vectors by similarity so a query can hop toward its neighborhood and ignore the rest. Build a structure — a navigable graph (HNSW), an inverted file of clusters (IVF), trees — so a query visits only `O(log N)`-ish candidates instead of all `N`. (In practice it isn't exactly `O(log N)` — graph search trades a *tunable* amount of work for recall — but the point is it grows far slower than `N`.) This is the *Graph-Based Search (HNSW)* and *IVF* sections.
2. **Make each comparison cheaper.** A full `d=768` float comparison is expensive. The idea (Product Quantization, detailed later) is to precompute distances to a small set of representative sub-vectors, so each comparison becomes adding up a handful of cached numbers — the count equals the number of subquantizers — instead of 768 multiply-adds. Scalar quantization takes a different route: it stores each value in low precision (e.g. 8-bit ints) and does cheap low-precision arithmetic on those codes. Or you can simply reduce `d`. This is the *Quantization & Compression* section.
3. **Use the hardware fully.** SIMD = **Single Instruction, Multiple Data**: one CPU instruction operating on a whole lane of values at once (e.g. 8 `float32`s in a 256-bit AVX2 register). That makes the same arithmetic run roughly **4-8x** faster with AVX2 (8 lanes), and **up to ~16x** with AVX-512 (16 lanes) or fused multiply-add, hardware permitting — real speedups are often a bit lower because the kernel becomes memory-bound. Add cache-friendly memory layouts, prefetching, and multithreading on top. This is the *Distance Kernel*, *SIMD*, and *Memory Layout* sections — nanoRAG's namesake obsession.

These three multiply: cutting `N` you touch *and* cheapening each comparison *and* running it on tuned hardware compounds into 100x-1000x over brute force.

### A tiny worked example to anchor the scale

Suppose `N = 1,000,000` documents, embeddings of `d = 768` `float32`s.

```
bytes per vector  = 768 dims x 4 bytes        = 3,072 bytes  ~= 3 KB
total raw index   = 1,000,000 x 3 KB          ~= 3 GB in RAM
brute-force ops/q = N x d = 1e6 x 768         ~= 7.68e8 multiply-adds per query
```

3 GB fits in RAM, but a brute-force scan must *stream the entire 3 GB index from RAM on every query*, so it is **memory-bandwidth bound**: at a typical single-core bandwidth of 20-80 GB/s, reading 3 GB per query caps you at roughly **10-50 queries/sec on one core** (the arithmetic itself — ~7.68e8 multiply-adds at a few GFLOP/s scalar — lands in the same ballpark, so neither ceiling saves you). A fully SIMD-optimized, multi-core scan does better, but the single-core naive baseline is firmly low-double-digit q/s. And at `N = 100M` the raw index is 300 GB and brute force is hopeless. The three ideas turn "scan 1,000,000 vectors" into "visit ~a few hundred", "compare compressed codes instead of 3 KB floats", and "do it with vector instructions" — which is how production systems answer in **single-digit milliseconds**.

### Common pitfalls & misconceptions

- **"RAG is just fine-tuning with extra steps."** No — fine-tuning edits the *weights* (how the model thinks) and is slow, opaque, and hard to update or audit. RAG edits the *context* (what the model reads) and updates instantly with citations. They solve different problems and often combine.
- **"If retrieval is only 3% of latency, optimizing it is pointless."** That's the *end-to-end* game. nanoRAG plays the *throughput / fastest-retrieval* game, where retrieval is 100% of the cost you control — and where Amdahl's law does not apply because generation isn't in your budget.
- **"More retrieved documents = better answers."** Stuffing the prompt with `k=50` weakly-relevant snippets adds latency, cost, and noise, and can *bury* the right passage. Precision of the top few usually beats raw quantity.
- **"ANN returns the exact nearest neighbors."** The "A" is for *Approximate*. You trade a little **recall** (did you find the true neighbors?) for enormous speed. Measuring and tuning that recall is a first-class skill — see the *Recall, Metrics & Evaluation* section.
- **"The embedding model for the query and the documents can differ."** They must be the *same* model (or an explicitly compatible pair). Query vector `q` and document vectors `x_i` have to live in the same space, or geometric "closeness" is meaningless.
- **"Compression replaces arithmetic with free lookups."** It replaces *expensive* arithmetic with *cheap* work, not zero work: Product Quantization sums one cached number per subquantizer (typically 8-96 of them), and scalar quantization does low-precision integer math — both far cheaper than 768 float multiply-adds, but still real per-vector cost.
- **"The vector index stores the document text."** It stores *vectors and IDs*. Stage [4] (fetch top-k) maps IDs back to text via a separate store — and forgetting how slow that lookup can be is a classic way to "optimize ANN to 1 ms" and still ship a 100 ms retriever.


> **🎯 Key takeaways**
> - RAG = a smart student (LLM) doing an open-book exam: the model supplies reasoning and prose, the retrieved corpus supplies facts. It fixes four plain-LLM failures — knowledge cutoff, hallucination, private data, and the cost of fine-tuning — by moving knowledge out of frozen weights and into an updatable, searchable, citable store.
> - Fine-tuning changes how the model *thinks* (edit the weights, slow/opaque); RAG changes what it's allowed to *read* (edit the context, instant/auditable). Most 'the model doesn't know X' problems are reading problems, not thinking problems.
> - In the end-to-end pipeline, generation dominates wall-clock (~1500/1554 ms ~= 96%). By Amdahl's law, zeroing *all* of retrieval (p~=0.034) buys only ~3.5% end-to-end, and zeroing *just* the ANN stage (~3 ms) buys only ~0.2% — so retrieval optimization is nearly invisible to a single synchronous user.
> - There are two games. nanoRAG plays the fastest-retrieval / throughput game (queries/sec, vector-DB backends, reranking, offline eval), where retrieval is 100% of the cost you control and Amdahl's law doesn't bite — not the end-to-end game. Generation owns the clock; retrieval owns the craft.
> - Brute force costs O(N*d) = ~768M multiply-adds/query at N=1M, d=768. Fast ANN is exactly three multiplicative moves: (1) don't look at everything (HNSW/IVF/trees -> sublinear, but tunable not exactly O(log N)); (2) make each comparison cheaper (PQ table sums, scalar-quant low-precision math, or smaller d); (3) use the hardware fully (SIMD ~4-8x on AVX2 / up to ~16x on AVX-512, cache layout, prefetch, threads). Together: 100x-1000x.
> - A naive single-core brute-force scan is memory-bandwidth bound — it streams the whole ~3 GB index per query — capping it at roughly 10-50 q/s; at N=100M (300 GB) brute force is hopeless, which is why the three ideas (visit a few hundred vectors, compare compressed codes, use vector instructions) are what get production systems to single-digit milliseconds.
> - Watch the gotchas: ANN is approximate (you trade recall for speed); query and document embeddings must come from the same model; the index stores vectors+IDs, not text, so the fetch-top-k lookup can silently dominate; compression makes comparisons cheap, not free.


---


## 2. Embeddings Demystified: From Text to Vectors

Before a RAG system can *retrieve* anything, it has to turn messy, variable-length text — a sentence, a paragraph, a code comment — into something a CPU can compare with arithmetic. That "something" is an **embedding**: a fixed-length list of floating-point numbers. In nanoRAG, every document chunk and every query becomes a vector of, say, `d = 768` floats (about 3 KB at 4 bytes each). The entire retrieval engine you'll build downstream — the distance functions, the SIMD kernels, the HNSW graph — operates *only* on these numbers. The text itself is gone by then. So if the embedding is bad, nothing else can save you. Let's understand exactly what it is and why it works.

### The master analogy: color is a 3-D embedding

You already understand embeddings, because you already use one every day: **color**.

A color is a perceptual thing — "that warm orange of a sunset." But your screen represents it as just three numbers: `(R, G, B)`, each a coordinate in a 3-dimensional space. Orange might be `(255, 140, 0)`. Now here's the magic property: **colors that look similar are close together in this space, and colors that look different are far apart.**

The diagram below is an honest 2-D projection: we drop the blue axis and plot each color by its actual `R` (horizontal) and `G` (vertical) values, so the positions *are* the numbers — distances you eyeball match distances you'd compute.

```
   G (green) ^
        255  |      * yellow (255,255,0)       * lime (180,255,60)
             |
             |
             |
         140 |      * orange (255,140,0)
             |
          60 |  * blue (30,60,220)   <-- far from orange (low R, low G)
           0 +----------------------------------------> R (red)
             0         30  180        255
```

Yellow sits directly above orange — same `R = 255`, just more green (255 vs 140), exactly a 115-step climb on the G axis. Lime is up high too (high `G`), and warm reds cluster on the right (high `R`). Blue lands far down in the low-`R`, low-`G` corner — "across the room" from orange, just as the prose promised. You can *measure* perceptual similarity with plain geometry — the distance between two points. You can even do crude arithmetic: `red + green ~ yellow` (`(255,0,0)+(0,255,0)=(255,255,0)`). Nobody decided "coordinate 1 means warmth." The three numbers *together* encode the color; meaning lives in the **geometry**, not in any single axis.

A text embedding is exactly this idea, generalized:

- Instead of 3 dimensions (R, G, B) we use **768** (or 384, or 1024).
- Instead of *color* space, it's a **"concept space" / "meaning space."**
- Instead of "similar colors are close," it's **"similar meanings are close."**

That's the whole intuition. A 768-D embedding is a *point in a 768-dimensional meaning-space*, placed so that texts about the same thing land near each other. Everything below is just making that precise and explaining how a model learns to place the points so well.

### What the number actually is: a learned compression of meaning

An embedding is **not** a hash, not a checksum, not a random fingerprint. It is a *learned, lossy compression of meaning.*

Think of it like a JPEG. A JPEG throws away pixel detail your eye won't miss, keeping the perceptually important structure. A sentence embedding throws away surface detail (exact word order, synonyms, punctuation) and keeps the *semantically* important structure. "The cat sat on the mat" and "A feline rested on the rug" share almost no characters, but a good model maps them to nearly the same point — because it compressed both down to roughly the same *meaning*.

The word "learned" is the load-bearing word. The function

```
embed : text  ->  R^768
```

is implemented by a neural network (a transformer) whose millions of internal weights were *tuned by training* so that this map has the nice geometric property. Nobody hand-wrote rules. We'll see the training next. But first, how does text physically flow through the model to produce one vector?

### The pipeline: tokens -> contextual embeddings -> pooling -> one vector

A sentence-embedding model is a small assembly line. Concretely, for the input `"A feline rested on the rug"`:

```
  "A feline rested on the rug"
            |
   (1) TOKENIZE  -> integer IDs (subword pieces)
            |
   [CLS] a  fel ##ine  rested on the rug [SEP]
    101  37  4998  219   8217  19  31  9421  102
   ([CLS] = special slot prepended to summarize the sentence;
    [SEP] = end-of-sequence marker)
            |
   (2) TRANSFORMER (stack of attention layers)
       each token "looks at" every other token
            |
   one CONTEXTUAL vector per token (each 768-D):
   v_CLS  v_a  v_fel  v_##ine  v_rested ... v_SEP
            |
   (3) POOLING: collapse T token-vectors -> 1 sentence vector
       mean-pool (masked):  s = (sum_t mask_t * v_t) / (sum_t mask_t)
            |
   (4) (optional) L2-NORMALIZE: s_hat = s / ||s||
            |
        s_hat  in  R^768   <-- THE embedding
```

Let's unpack the four stages.

**(1) Tokenize.** Text is split into *subword* tokens (so "rested" might stay whole but "feline" could become `fel` + `##ine`). Each token maps to an integer ID, and each ID indexes a *learned lookup table* — an embedding matrix of shape `[vocab_size x 768]`, where the ID is just a row index. Row `4998` literally *is* the starting vector for `fel`. Crucially, this starting vector is *context-free* — "bank" gets the same row whether it's a river bank or a money bank.

**(2) Transformer / contextual embeddings.** The stack of attention layers fixes that. Each layer lets every token "read" every other token and update itself. Concretely, each token computes a similarity score against every other token, then replaces itself with a *weighted average* of their vectors (the weights are the scores) — so "bank" near "river" pulls in the influence of "river," and "bank" near "deposit" pulls in "deposit." (That content-weighted average is the whole mechanism of attention; the full math is out of scope here.) After this, "bank" near "river" and "bank" near "deposit" have *different* vectors. This is the key upgrade over old word-embedding tables (word2vec/GloVe — older, non-contextual word-embedding lookup tables): these are **contextual** embeddings. There is still one vector *per token*, though — and we want one vector *per sentence*.

**(3) Pooling.** We collapse the `T` token vectors into a single sentence vector. Two common recipes:

- **Mean pooling:** average the token vectors — but it's a *masked* mean over the actual (non-padding) tokens, `s = (sum_t mask_t * v_t) / (sum_t mask_t)`, where `mask_t = 0` for padding. Whether `[CLS]`/`[SEP]` are included is part of the model's recipe — averaging them in indiscriminately is itself a source of the "subtly wrong vectors" warned about below. Simple, robust, very common (this is what models like the MiniLM / MPNet sentence-transformers use).
- **CLS pooling:** the tokenizer prepends a special `[CLS]` token; you just take *its* final vector and discard the rest. This yields a usable sentence vector **only when the model was fine-tuned to put the summary there** (e.g., with a contrastive objective). Note: a raw masked-LM BERT `[CLS]` vector is a *notoriously poor* sentence embedding straight out of the box — that exact failure is what motivated Sentence-BERT (which mean-pools instead). So treat `[CLS]`-style as a pooling *choice*, not a quality guarantee.

For nanoRAG you don't implement the transformer — you call a model (e.g., an ONNX export) that already does steps 1-3 and hands you the vector. But knowing pooling exists explains a real bug class: if you mean-pool but the model was trained for CLS pooling (or vice-versa), your vectors will be subtly wrong and recall will tank for no obvious reason.

**(4) L2-normalize (often).** Many models divide by length so every vector lands on the unit sphere, `||s_hat|| = 1`. **When both vectors being compared are on the unit sphere, dot product equals cosine similarity** — so you can use the cheaper dot product everywhere. (The precondition is that *both* operands are normalized, which is why a real pipeline must normalize the query the same way it normalized the corpus; normalizing only one side breaks the identity.) We exploit this heavily in **Section 3: Similarity & Distance Metrics** and again in the SIMD kernels.

### How it's trained to be useful: contrastive learning

Here's the central question: *why* do similar meanings end up close? Because the model is explicitly *trained* to make that true. The dominant technique is **contrastive learning**, and the intuition is a magnet.

> Imagine every sentence is a tiny magnet floating in the 768-D space. Training repeatedly does two things: it **pulls** magnets that mean the same thing toward each other, and it **pushes** magnets that mean different things apart. Run that for millions of pairs and the space self-organizes into neighborhoods of meaning.

We feed the model **pairs**:

- A **positive pair** = two texts that *should* be close. E.g., a question and its correct answer, a sentence and its paraphrase, a query and a relevant passage. Call them `(a, p)`.
- **Negative pairs** = texts that should be *far*: `(a, n_1), (a, n_2), ...` — unrelated passages.

We define a similarity `sim(u, v)`, usually cosine, `sim(u,v) = (u . v)/(||u|| ||v||)`. The model's job: make `sim(a, p)` large and every `sim(a, n_j)` small. A widely used loss is **InfoNCE** (softmax over one positive against many negatives):

```
                    exp( sim(a, p) / tau )
L = - ln  ---------------------------------------------
            exp( sim(a,p)/tau ) + sum_j exp( sim(a,n_j)/tau )
```

(Throughout this section `log`/`ln` means the **natural logarithm**, base `e` — the standard for cross-entropy and InfoNCE.) Read it like a classifier: "out of {the positive and all the negatives}, pick the positive." Minimizing `L` *forces* the positive's similarity up and the negatives' down. `tau` (temperature, e.g. 0.05) sharpens the contest.

**A tiny worked example.** Suppose for anchor `a` we have one positive `p` and two negatives, with cosine sims `sim(a,p)=0.9`, `sim(a,n1)=0.2`, `sim(a,n2)=0.1`, and `tau = 1` for simplicity. Then (using natural log):

```
numerator   = e^0.9                       = 2.460
denominator = e^0.9 + e^0.2 + e^0.1
            = 2.460 + 1.221 + 1.105       = 4.786
L = -ln(2.460 / 4.786) = -ln(0.514)       = 0.666
```

Gradient descent nudges the weights to push that 0.514 toward 1.0 — which means raising `sim(a,p)` and lowering the negatives next time. After millions of such updates across diverse data, the geometry we wanted *emerges*: meaning-neighborhoods. The model never memorized "cat ~ feline"; it discovered that placement because doing so lowered the loss on countless cat/feline-like pairs.

A practical wrinkle worth knowing: **in-batch negatives.** Instead of sourcing explicit negatives, training often treats every *other* sentence in the same batch as a negative for your anchor. A batch of 256 gives you 255 free negatives per example — cheap and effective. Bigger batches => more negatives per example => a harder "pick the positive" task => a stronger learning signal, so better contrast — a recurring theme.

### Distributed representation: meaning is smeared across all dimensions

A natural but **wrong** mental model: "dimension 12 is the animal-ness score, dimension 80 is the formality score, ..." That is *not* how learned embeddings work. They use a **distributed representation**: each concept is encoded by a *pattern* across many dimensions, and each dimension participates in *many* concepts. No single axis is interpretable on its own — just like no single one of R, G, B *is* "warmth," yet `(255,140,0)` *is* warm.

```
   One-feature-per-dim (NOT how it works):
     dim:   0      1       2        3
          [cat] [dog] [formal] [past-tense]   <- a clean dictionary

   Distributed (how it actually works):
     "feline"  = [ 0.12, -0.44,  0.91,  0.03, -0.27, ... ]   <- 768 entangled numbers
     "cat"     = [ 0.10, -0.41,  0.88,  0.05, -0.30, ... ]   <- nearly the same PATTERN
     "invoice" = [-0.55,  0.30, -0.12,  0.77,  0.41, ... ]   <- a different region entirely
```

This is why you can't "read" an embedding by inspecting components, but *can* compare two of them with a single dot product. It's also robust: corrupting a few dimensions barely moves the point, the same way smudging one pixel doesn't change a JPEG's content.

### Why more dimensions help: room to separate concepts

If meaning is a pattern spread across `d` dimensions, why pick `d = 768` instead of `d = 8`? Because high-dimensional space has astonishing **room** — specifically, the number of *roughly mutually-orthogonal* directions (near-90-degree, "independent" directions) grows extremely fast as `d` increases.

Intuition: in 2-D you get only ~2 truly independent axes; in 3-D, 3; but pack vectors at *roughly* 90 degrees to each other and the count of such near-orthogonal directions explodes with `d` (you can fit exponentially many as `d` grows). In 768-D there's enough elbow room to give millions of distinct concepts their own near-independent neighborhood without crowding. Few dimensions force unrelated ideas to share directions (collisions => bad retrieval); more dimensions buy separation and nuance.

But it's a trade-off, not free real estate:

| Axis | Few dims (e.g. 64) | Many dims (e.g. 768-1536) |
|---|---|---|
| Expressiveness / separation | Cramped; concepts collide | Rich; room to separate nuances |
| Memory per vector | Tiny (256 B) | Larger (3-6 KB) |
| Distance compute cost | Cheap (~`d` mults+adds) | ~`d` mults+adds per compare |
| Index size for N=1M | ~256 MB | ~3-6 GB |
| Curse of dimensionality | Noticeable already | Severe (see below) |

(A single dot product or L2 distance over `d`-dim vectors is `d` multiply-adds — that's why compute scales with `d`; quantified in **Section 3**.) Even at `d = 64`, partitioning-based exact search (KD-trees) has *already* stopped helping and distance concentration is measurable — the curse is a matter of degree across this row, not "absent at 64, present at 768." For N = 1,000,000 docs at `d = 768`, you're holding ~3 GB of raw float vectors in RAM — which is *exactly* why later sections obsess over compression (quantization) and cache-friendly memory layout.

### Curse of dimensionality (a preview, settled in Section 5)

The same high-D "room" that helps representation *hurts* search. In very high dimensions, a counterintuitive thing happens: **distances start to look the same.** The gap between your nearest and farthest neighbor shrinks relative to the average distance, so "closest" becomes a faint signal. Worse, the space is so vast that *partitioning* it (the trick KD-trees use in 2-D/3-D) stops pruning anything — you end up checking almost every point anyway.

*Why* does partitioning stop pruning? A KD-tree can skip a branch only when the query's distance to the splitting plane exceeds its best-found neighbor so far. But in high-D, the query is almost always *closer to the plane* than to any actual data point, so the "safe to skip" condition is almost never met — and nearly every branch must be opened. (Unpacked fully in Section 5.)

```
  Low-D: a query's neighbors are clearly nearer than the rest.
     near | . . . |        far far far
   High-D: everything clumps at a similar distance.
            . .|. . .|. .|. .   <- nearest barely beats farthest
```

That's why nanoRAG does **not** use KD-trees and instead reaches for graph-based approximate search (HNSW). We dissect this fully in **Section 5: Why Exact Search Fails — The Curse of Dimensionality**. For now, just file away: more dimensions = better *meaning*, but harder *search* — and that tension is the reason this whole engine exists.

### Word arithmetic: `king - man + woman ~ queen` (illustrative, with caveats)

The famous demo: take the vectors and compute

```
   v(king) - v(man) + v(woman)  ~=  v(queen)
```

The intuition is gorgeous and *real*: certain semantic relationships show up as roughly consistent **directions**. Picture a **parallelogram** on two axes — horizontal = "gender" (male -> female), vertical = "royalty" (commoner -> royal):

```
   royalty ^
    royal  |   king * ------------------> * queen
           |        \   (king->queen, same arrow as man->woman)
           |         \
           |   (the "royalty" offset: king - man,
           |    same vector as queen - woman)
           |          \
 commoner  |    man * ------------------> * woman
           +-----------------------------------------> gender
              male                       female
```

The two horizontal arrows (`man -> woman` and `king -> queen`) are **parallel** — that's the consistent "gender direction." The two vertical sides are parallel too — the "royalty" offset. So `v(king) - v(man)` *is* that upward royalty arrow; add it to `v(woman)` and you walk the same offset up to land near `queen`. The arithmetic works precisely *because* these offsets form a parallelogram.

**The caveats matter (this is a teaching guide, not a hype reel):**

- It's `~` (approximately), never `=`. The result is *near* `queen` — you find queen by nearest-neighbor lookup, and only after excluding the input words, which often rank highest by leftover similarity.
- It's clearest for classic **word2vec/GloVe word** embeddings. Modern **contextual sentence** embeddings (the ones nanoRAG uses) don't promise clean linear analogies — they optimize sentence-level similarity, not word algebra.
- Real meaning relationships are curved and messy; straight-line arithmetic is a first-order approximation, not a law.

Use it as a *picture* of why the geometry is meaningful — directions carry meaning, distances carry similarity — not as an API you call.

### Closing the loop: why this geometry powers retrieval

Now the payoff, and the hand-off to the next section. Because the embedding map was *trained* so that **semantic similarity = geometric closeness**, the question "which documents are relevant to this query?" becomes the purely numeric question **"which `x_i` are nearest to `q`?"**

```
   query q  --embed-->  q (768-D point)
                          |
                          |  find the k closest x_i
                          v
        x_1 x_2 ... x_N (the embedded corpus, points in the same space)
                          |
                          v
              top-k nearest = most relevant chunks  -> feed to the LLM
```

That single reduction — *relevance becomes nearest-neighbor search* — is the foundation of RAG, and of everything you'll build next. **Section 3: Similarity & Distance Metrics** makes "nearest" precise (cosine vs. dot vs. L2, and why normalized vectors let us cheat). **Section 5** explains why we can't just check all N points exactly, and the graph-search sections (HNSW) show how to find the neighbors fast. But it all rests on what you now understand cold: an embedding is a *learned point in a meaning-space*, and good RAG is just good geometry.

### Common pitfalls & misconceptions

- **"Each dimension means one thing."** No — representations are *distributed*. Meaning is a pattern across all `d` dims; no axis is individually interpretable. Don't try to read or hand-edit components.
- **"An embedding is a deterministic fingerprint like a hash."** A hash makes similar inputs map to *unrelated* outputs (that's the point of a hash). An embedding makes similar inputs map to *nearby* outputs. They are opposites.
- **"Word arithmetic is exact and works on any model."** It's `~`, it's best on classic *word* embeddings, and modern sentence models don't guarantee it. Treat it as intuition, not a feature.
- **"More dimensions are strictly better."** They improve representational room but cost memory and compute *and* worsen the curse of dimensionality for search. There's a real trade-off.
- **"Pooling choice doesn't matter."** Mixing up mean-pool vs. CLS-pool (or forgetting L2-normalization, or mean-pooling over padding/special tokens instead of a masked mean) silently corrupts your vectors and quietly destroys recall. Always match the model's intended pooling.
- **"Raw `[CLS]` from any BERT is a good sentence vector."** Only after the model was fine-tuned to summarize into `[CLS]`. Out-of-the-box masked-LM `[CLS]` embeddings are weak — that's why Sentence-BERT mean-pools.
- **"Dot product always equals cosine."** Only when *both* vectors are L2-normalized (on the unit sphere). Normalize the query the same way as the corpus, or the identity breaks.
- **"Query and document embeddings live in separate spaces."** For retrieval they must be embedded by the *same* model into the *same* space — otherwise distances between `q` and `x_i` are meaningless. (Some advanced setups use paired query/doc encoders, but they're trained jointly to share one space.)


> **🎯 Key takeaways**
> - An embedding is a learned, lossy compression of meaning into a fixed-length vector (d=768 ~ 3 KB), placed so that semantic similarity equals geometric closeness — the RGB color cube is the exact same idea in 3-D, and the section's diagram is now an honest R-vs-G projection where eyeballed distances match computed ones.
> - The pipeline is tokenize -> contextual per-token vectors (transformer attention = a content-weighted average that lets 'bank' differ near 'river' vs 'deposit') -> pooling -> optional L2-normalize. Token IDs are row indices into a learned [vocab x 768] lookup table; mean pooling is a masked mean over non-padding tokens.
> - Contrastive learning (InfoNCE) pulls positive pairs together and pushes negatives apart; the worked example computes L = -ln(0.514) = 0.666 using natural log (the convention used throughout). Bigger batches give more in-batch negatives = a harder pick = a stronger learning signal.
> - More dimensions buy room to separate concepts (the count of near-orthogonal directions explodes with d) but cost memory/compute and worsen the curse of dimensionality — even at d=64, KD-tree partitioning has already stopped helping because the query sits closer to every splitting plane than to any data point.
> - Word arithmetic (king - man + woman ~ queen) works because the offsets form a parallelogram of consistent semantic directions; it's approximate, best on word2vec/GloVe word embeddings, and not guaranteed by contextual sentence models.
> - Real failure modes: pooling mismatch (mean vs CLS, or averaging in padding/special tokens), assuming raw BERT [CLS] is a good sentence vector (it isn't without fine-tuning), assuming dot equals cosine when only one side is normalized, and embedding queries and documents with different models into different spaces.


---


## 3. The Geometry of Similarity: Dot Product, Cosine, and Normalization

Everything in a RAG system rests on one deceptively simple claim: **"similar" means "geometrically close."** An embedding model takes a chunk of text and hands you a list of `d` numbers — a point in `d`-dimensional space. Two chunks that *mean* the same thing land near each other; two that mean different things land far apart. Retrieval is then nothing more than "find the database points nearest my query point." But "near" is not free of choice — there are several ways to measure it, they behave differently, and picking the right one (plus a one-time trick) buys you a permanent speedup on every single query. This section makes "near" precise.

### The analogy: arrows from the origin

Picture every vector as an **arrow** starting at the origin and pointing somewhere in space. The embedding for *"how do I reset my password?"* is one arrow; the embedding for *"I forgot my login credentials"* is another. Because they mean nearly the same thing, the model has trained them to point in **nearly the same direction** — the angle `theta` between the arrows is small. A query about *"best pizza in Naples"* is an arrow pointing off at a wide angle from both.

So there are two distinct things you could measure about a pair of arrows:

1. **How aligned are they?** (the angle `theta`) — this is *direction*, ignoring length.
2. **How far apart are the arrowheads?** (straight-line gap) — this mixes direction *and* length.

Hold that distinction. It is the entire reason cosine, Euclidean, and inner product exist as three different metrics.

```
                 x_i  (a database vector)
                ^
               /
              /
             /
            / ) theta   <- the angle that encodes "alignment"
   --------+------------------> q  (the query vector)
        origin
```

### The dot product: the one operation underneath everything

The dot product (a.k.a. inner product) of two vectors `a` and `b`, each with components `a_1..a_d` and `b_1..b_d`, is:

```
a.b = sum_{i=1..d} a_i * b_i
    = a_1*b_1 + a_2*b_2 + ... + a_d*b_d
```

It is `d` multiplications and `d-1` additions — a single tight loop, which is exactly why hardware loves it (see **SIMD and the Inner-Product Kernel** for how this becomes one fused-multiply-add stream). The dot product secretly contains *both* the lengths and the angle, via the geometric identity:

```
a.b = ||a|| * ||b|| * cos(theta)
```

where `||a||` is the **L2 norm** (the length of the arrow):

```
||a|| = sqrt(a.a) = sqrt(sum_i a_i^2)
```

Read that identity slowly: the dot product is "length of a, times length of b, times how aligned they are." If `a` and `b` point the same way, `cos(theta) = 1` and the dot product is maximal. If perpendicular, `cos(theta) = 0` and the dot product is `0`. If opposite, `cos(theta) = -1` and it goes negative.

### Cosine similarity: alignment, stripped of length

Solving the identity above for the angle term isolates pure direction:

```
cos(theta) = (a.b) / (||a|| * ||b||)
```

This is **cosine similarity**. It lives in `[-1, 1]` and answers *only* "are these pointing the same way?" — it deliberately throws away how long the arrows are. That is usually what you want in text retrieval: a long document and a short one about the identical topic should score as similar even though one arrow is far longer than the other. Length in embedding space often tracks artifacts like token count or model confidence, not meaning, so cosine's length-invariance is a feature.

### Worked numeric example (3-D, by hand)

Take two small vectors so you can check every digit:

```
a = (2, 1, 2)
b = (1, 3, 0)
```

**Step 1 — dot product:**
```
a.b = 2*1 + 1*3 + 2*0 = 2 + 3 + 0 = 5
```

**Step 2 — norms:**
```
||a|| = sqrt(2^2 + 1^2 + 2^2) = sqrt(4+1+4) = sqrt(9)  = 3.0000
||b|| = sqrt(1^2 + 3^2 + 0^2) = sqrt(1+9+0) = sqrt(10) = 3.1623
```

**Step 3 — cosine:**
```
cos(theta) = 5 / (3.0000 * 3.1623) = 5 / 9.4868 = 0.5270
theta = arccos(0.5270) = 58.2 degrees
```

So these two arrows are only moderately aligned (58 degrees apart) — they share *some* direction but are far from synonyms.

### Why normalizing makes dot product == cosine

Here is the linchpin optimization. **Normalizing** a vector means rescaling it to length 1 (a "unit vector"), keeping its direction:

```
a_hat = a / ||a||
```

Its length is now exactly 1, because `||a_hat|| = ||a|| / ||a|| = 1`. Now plug two unit vectors into the cosine formula and watch the denominator vanish:

```
cos(theta) = (a_hat . b_hat) / (||a_hat|| * ||b_hat||)
           = (a_hat . b_hat) / (1 * 1)
           = a_hat . b_hat
```

**For unit vectors, the dot product IS the cosine similarity.** No division, no norms at query time — just the bare sum-of-products.

Verify it with our example. Normalize each:
```
a_hat = (2/3,   1/3,   2/3)   = (0.6667, 0.3333, 0.6667)
b_hat = (1/3.1623, 3/3.1623, 0) = (0.3162, 0.9487, 0.0000)
```
Their dot product:
```
a_hat . b_hat = 0.6667*0.3162 + 0.3333*0.9487 + 0.6667*0
              = 0.2108 + 0.3162 + 0
              = 0.5270   <- identical to cos(theta) above
```

### The three metrics, and how they relate

There are three measures you'll meet in vector databases. They are *not* arbitrary — two of them collapse into the same ranking once vectors are unit length.

- **Cosine similarity** — `a.b / (||a|| ||b||)`. Direction only. Higher = more similar.
- **Inner product (IP / dot)** — `a.b`. Direction *and* magnitude. Higher = more similar. Equal to cosine **iff** vectors are normalized.
- **Euclidean / L2 distance** — `||a - b||`, the straight-line gap between arrowheads. Lower = more similar.

The beautiful part is how L2 and dot product connect for unit vectors. Expand the squared L2 distance:

```
||a - b||^2 = (a - b).(a - b)
            = a.a - 2(a.b) + b.b
            = ||a||^2 - 2(a.b) + ||b||^2
```

For **unit** vectors `||a||^2 = ||b||^2 = 1`, so:

```
||a - b||^2 = 1 - 2(a.b) + 1
            = 2 - 2(a.b)
```

Check against our example: `2 - 2*(0.5270) = 0.9459`, and computing `||a_hat - b_hat||^2` directly also gives `0.9459`. They match.

Now read what `||a - b||^2 = 2 - 2(a.b)` *means*: the L2 distance is just a **decreasing function** of the dot product. As `a.b` goes up, the distance goes down — there is no crossover. Therefore:

> **Minimizing L2 distance and maximizing dot product produce the exact same ranking** of nearest neighbors (for normalized vectors). They are interchangeable for *who* is closest; they differ only in the *number* reported.

```
 dot product (a.b):  -1 ............ 0 ............ +1
                      |              |              |
 cos(theta):       opposite     perpendicular   identical
 L2^2 = 2 - 2(a.b):   4 ............ 2 ............  0
                   farthest                      closest
```

This equivalence is why an HNSW index built for L2 and one built for inner product navigate to the same neighbors on normalized data — see **HNSW: Navigable Small-World Graphs** for how the search actually walks the graph, and **Distance Metrics in Practice** for the metric-selection decision in code.

### The optimization: pre-normalize once at build time

Stack the facts:

1. Cosine is what we want semantically.
2. Cosine on unit vectors == plain dot product.
3. Normalizing is a per-vector operation: `x_hat = x / ||x||`, costing one norm (`d` mults, `d-1` adds, one `sqrt`) and `d` divides.

A naive cosine implementation computes, **on every comparison**, the dot *and* both norms *and* the division — that is **two extra `sqrt` operations and a divide for every (q, x_i) pair**, billions of times across a search. But the database vectors `x_i` never change after indexing. So normalize them **once** when you build the index, store the unit versions, and also normalize the query **once** when it arrives. From then on, every comparison is a single dot product.

```
  NAIVE (cosine computed live, per comparison):
    for each x_i in candidates:
        d   = dot(q, x_i)          # d mults, d-1 adds
        nq  = sqrt(dot(q,q))       # sqrt  (recomputed every time!)
        nx  = sqrt(dot(x_i,x_i))   # sqrt
        cos = d / (nq * nx)        # divide
    cost per comparison: 1 dot + 2 sqrt + 1 div

  OPTIMIZED (pre-normalized at build, q normalized once):
    build time, once per vector:   x_hat_i = x_i / ||x_i||
    query time, once per query:    q_hat   = q   / ||q||
    for each x_hat_i in candidates:
        score = dot(q_hat, x_hat_i)   # just the loop
    cost per comparison: 1 dot
```

You pay `N` normalizations once at build, and you delete two square roots and a division from the inner loop **forever**. For `N = 1,000,000` vectors at `d = 768` (~3 KB per `float32` vector), a single query touching, say, a few thousand candidates per search now runs a bare dot-product kernel — which the **SIMD and the Inner-Product Kernel** section turns into near-peak throughput because there are no transcendental `sqrt` stalls breaking the pipeline.

### Trade-off: pre-normalize at build vs. compute cosine at query time

| Axis | Naive: cosine live per query | Optimized: pre-normalize at build |
| --- | --- | --- |
| Inner-loop cost / comparison | 1 dot + 2 `sqrt` + 1 divide | 1 dot only |
| Query latency | Higher (sqrt stalls the SIMD pipeline) | Lower (pure FMA stream) |
| Build cost | Zero extra | `N` normalizations, one-time |
| Memory | Same (store raw `x_i`) | Same (store `x_hat_i` instead) |
| Accuracy / recall | Exact cosine | Identical ranking — math-equivalent |
| Code complexity | Distance fn is bulky | Distance fn is one clean loop |
| Flexibility | Can switch to raw IP later | Original magnitudes are discarded |

The only real cost is that you **overwrite** the raw vectors with their unit versions, so the original magnitudes are gone. In RAG retrieval that magnitude carried no meaning we wanted anyway, so it is a pure win — a textbook case of moving work from the hot path (every query, forever) to the cold path (build, once).

### Common pitfalls & misconceptions

- **"Cosine and L2 can disagree on the nearest neighbor."** Only when vectors are *not* normalized. Once every vector is unit length, `||a-b||^2 = 2 - 2(a.b)` guarantees identical rankings — they cannot disagree.
- **Forgetting to normalize the query.** Pre-normalizing the database but feeding a raw query computes `q.x_hat = ||q|| * cos(theta)` — the `||q||` factor is the same constant for all candidates, so it does *not* change the ranking, but it does scale and distort the scores (and breaks any absolute similarity threshold you set). Normalize both sides.
- **Dividing by zero on a zero vector.** A vector of all zeros has `||a|| = 0`, so `a/||a||` is undefined. Empty or degenerate embeddings must be filtered out before normalization, or guarded with an epsilon.
- **Assuming the embedding model already returns unit vectors.** Some do (and document it); many do not. Never assume — measure `||x||` on a sample, and normalize defensively at build time regardless.
- **Confusing "inner product" search with "cosine" search on un-normalized data.** Raw inner product rewards *long* vectors, so a verbose document can outrank a perfectly on-topic short one purely because its arrow is longer. If you want cosine semantics, you must normalize first.
- **Normalizing twice, or normalizing per query.** Normalization is idempotent in *direction* but you only need it once per stored vector (at build) and once per query. Re-normalizing already-unit vectors in the inner loop silently reintroduces the exact `sqrt` cost you were trying to remove.


> **🎯 Key takeaways**
> - The dot product a.b = sum_i a_i*b_i factors as ||a|| * ||b|| * cos(theta), so it secretly contains both arrow lengths and their angle; cosine similarity cos(theta) = a.b / (||a|| ||b||) isolates pure direction in [-1, 1].
> - Normalizing vectors to unit length (a_hat = a / ||a||) makes the cosine denominator equal 1, so for unit vectors the plain dot product IS the cosine similarity — no norms or division needed at query time.
> - For unit vectors ||a - b||^2 = 2 - 2(a.b), a strictly decreasing function of the dot product, so minimizing L2 distance and maximizing dot product yield identical nearest-neighbor rankings.
> - Pre-normalizing all database vectors once at index-build time (and the query once on arrival) collapses every query-time cosine into a single dot product, removing two sqrt operations and a divide from the inner loop forever.
> - This is a cold-path-vs-hot-path trade: pay N normalizations once at build to delete transcendental sqrt stalls from billions of per-query comparisons, at no memory or accuracy cost (rankings are math-equivalent).
> - Always normalize BOTH sides and guard against zero vectors; never assume the embedding model already returns unit-length vectors, and remember raw inner product (un-normalized) wrongly rewards longer vectors.


---


## 4. Exact Search: The Brute-Force Baseline

Before you can build "the fastest RAG," you must first build the *slowest* one — on purpose. Brute-force exact search is the ruler against which every clever trick later gets measured. It is also, surprisingly often, the right answer in production. Let's earn both claims from scratch.

### What problem are we actually solving?

You have a pile of `N` document vectors, each a point in `d`-dimensional space: `x_0, x_1, ..., x_{N-1}`. A user query arrives as another vector `q` in the same space. The retrieval question is:

> "Which `k` document vectors are *closest* to `q`?"

That set of `k` closest vectors is the **k-nearest-neighbors (k-NN)** of `q`. "Closest" needs a definition — a *similarity* (bigger = more similar) or a *distance* (smaller = closer). The two you'll meet constantly:

```
Squared L2 (Euclidean) distance:   dist2(q, x) = ||q - x||^2 = sum_{j=0..d-1} (q_j - x_j)^2
Dot product:                       q.x = <q,x> = sum_{j=0..d-1} q_j * x_j
Cosine similarity:                 cos(theta) = (q.x) / (||q|| * ||x||)
```

Note that dot product and cosine similarity coincide *only* when both vectors are unit-length (`||q|| = ||x|| = 1`); otherwise cosine is the magnitude-normalized version of the raw dot product. (The full why-and-when of these metrics lives in **Metrics & Geometry of Similarity**; the one-line takeaway you need now: use dot product for already-normalized embeddings, L2 when vector magnitude carries meaning.) A beautiful fact ties L2 and dot product together: if every vector is **L2-normalized** so that `||q|| = ||x|| = 1`, then

```
||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2 = 1 - 2 q.x + 1 = 2 - 2 q.x
```

The first step just expands the squared norm the way `(a - b)^2 = a^2 - 2ab + b^2` does for scalars, except `a` and `b` are vectors, so the middle cross-term `2ab` becomes the dot product `2 q.x`. With unit norms, `||q||^2` and `||x||^2` are each `1`. So minimizing L2 distance is *exactly* maximizing dot product. This is why so much of nanoRAG reduces to "compute a lot of dot products fast."

#### The analogy: the librarian who reads every spine

Imagine a library with one million books on a single impossibly long shelf. You walk in holding a book and ask, "Give me the 10 books most like this one." A brute-force librarian doesn't use the catalog, doesn't use sections, doesn't use intuition. She walks the shelf end to end, picks up **every single book**, scores how similar it is to yours, and keeps a sticky-note list of the best 10 seen so far. When she reaches the end, that list *is* the answer — and it is *provably correct*, because she literally looked at everything. She is slow, but she is never wrong. That is brute force.

### The algorithm, precisely

```
brute_force_knn(q, X[N][d], k):
    heap = min-heap of (score, index), capacity k     # smallest score on top
    for i in 0 .. N-1:
        s = similarity(q, X[i])                        # O(d) work
        if heap.size < k:
            heap.push((s, i))
        else if s > heap.top().score:                  # better than worst kept
            heap.pop()
            heap.push((s, i))
    return heap sorted descending                      # the true top-k
```

**Convention:** the pseudocode, the diagram, and the rest of this section rank by *similarity* (higher = better, so the test is `s > ...`). For a *distance* metric (smaller = better), negate the scores or flip every comparison — pick one convention and stick to it, as the pitfalls list reiterates.

Two phases live inside that loop: **scoring** (compute `similarity(q, X[i])`) and **selection** (decide whether `X[i]` belongs in the running top-k). We analyze each.

### Scoring cost: O(N · d) and what that *feels* like

Each similarity is a sum over `d` dimensions — one multiply and one add per dimension, i.e. `d` **multiply-accumulate (MAC)** operations. Do that for all `N` vectors:

```
work per query = N * d  multiply-adds
```

Plug in the guide's running example, `N = 1,000,000`, `d = 768`:

```
1,000,000 * 768 = 768,000,000 MACs  ≈ 768 million per single query
```

That is for **one** query. If you serve 100 queries per second, that's ~77 billion MACs/sec (~154 GFLOP/s). A single modern core executing scalar code can't sustain that, and even a SIMD/FMA core (AVX2/AVX-512 peaks roughly in the 50–200 GFLOP/s fp32 range, two FMA units at a few GHz) is being pushed hard. But — and this is the section's whole thesis, proven below — the real wall you hit first is **memory bandwidth, not the ALU**: the core spends most of its time waiting for bytes, not multiplying them. That is exactly why later sections obsess over SIMD (**SIMD & Memory-Bandwidth Optimization**) and approximate indexes. The cost scales *linearly* in both `N` and `d`: double the corpus, double the work; double the embedding dimension, double the work. There is no logarithm hiding anywhere in the scan — that linearity is the whole motivation for everything that follows.

### Why brute force is sacred: it defines ground truth

Here's the load-bearing point. Approximate Nearest Neighbor (ANN) methods — IVF, HNSW, PQ — trade correctness for speed. They might return 9 of the true 10 neighbors and one impostor. To *quantify* that trade, you need to know what the true 10 were. **Brute force is the only thing that gives you the true 10 without circular reasoning**, because it has no approximation to second-guess.

The metric is **recall@k** (developed fully in **Measuring Recall & Benchmarking**):

```
recall@k = |{ approx top-k } ∩ { exact top-k }| / k
```

Concretely: brute force says the true top-5 indices are `{42, 7, 991, 12, 305}`. Your shiny HNSW index returns `{42, 7, 991, 12, 88}`. The intersection has size 4, so `recall@5 = 4/5 = 0.80`. You *cannot compute this number at all* without a brute-force oracle producing the denominator's ground truth. Every benchmark plot of "recall vs latency" in this field has brute force quietly sitting at `recall = 1.0` as the anchor point. Build it first, keep it forever as your test harness.

### Selection: why you must NOT fully sort N

A tempting beginner move: score all `N` vectors into an array, sort the whole thing, take the first `k`. Don't. Sorting a million scores to read only the top 10 is like alphabetizing the entire library to hand back 10 books. Let's compare the three real options.

**1. Full sort — `O(N log N)`.** Sorts everything, throws away `N - k` of the result. For `N = 1e6`, `log2(N) ≈ 20`, so ~20 million comparison-moves. Wasteful: you paid to order positions 11 through 1,000,000 that nobody reads.

**2. Bounded min-heap of size k — `O(N log k)`.** This is the one in the pseudocode above. You keep a heap holding only the best `k` scores seen so far, with the **worst** of those `k` on top (a min-heap, because the smallest kept score is the one most likely to get evicted). For each new score, compare against the top in `O(1)`; only if it's better do you pop+push at `O(log k)`. The genius is `log k`, not `log N`:

```
N log k = 1,000,000 * log2(10) ≈ 1,000,000 * 3.32 ≈ 3.3 million ops
```

That's ~6x fewer than full sort *and* far better cache behavior, since the heap (k=10) fits in a few cache lines. In practice most candidates fail the cheap `s > heap.top()` test and never trigger a heap update at all — the common case is a single comparison.

**3. `std::nth_element` / `std::partial_sort` — `O(N)` average.** These are the C++ STL weapons. `std::nth_element` uses quickselect to *partition* the array so the `k`-th element sits in its final position with everything better before it. The reason this is `O(N)` and not `O(N log N)`: quickselect only ever recurses into the *single* partition that contains the `k`-th element, so the work telescopes `N + N/2 + N/4 + ... = 2N = O(N)` on average. The "average" caveat matters — naive quickselect degrades to `O(N^2)` on adversarial input, which is why libstdc++ actually uses **introselect** (quickselect with a heap-select fallback) to guarantee `O(N log N)` worst case. After partitioning, you `std::sort` just the `k` partitioned elements, so the whole `nth_element`-then-sort path costs `O(N + k log k)` overall. (`std::partial_sort` is a different tool: it heap-orders the top `k` while scanning the whole range, so it is `O(N log k)`, not `O(N + k log k)` — don't confuse the two.) The catch with both STL routines: they want the whole `N`-element score array in memory at once, whereas the heap streams and keeps only `k`. Rule of thumb:

- Scores already materialized in a buffer, single shot → `std::nth_element` then sort the `k`.
- Streaming / online / memory-tight / fused with the scan → bounded min-heap.

| Selection method | Time complexity | Extra memory | Streaming-friendly? | Notes |
|---|---|---|---|---|
| Full `std::sort` | `O(N log N)` | `O(N)` scores | no | Wasteful — orders data you discard |
| Bounded min-heap (size k) | `O(N log k)` | `O(k)` | **yes** | Fuses with scan; tiny hot set; usual choice |
| `std::nth_element` (+ sort k) | `O(N + k log k)`, `O(N)` partition avg | `O(N)` scores | no | Fastest when all scores fit in a buffer; introselect caps worst case at `O(N log N)` |
| `std::partial_sort` (top k) | `O(N log k)` | `O(N)` scores | no | Heap-orders top k in one scan; needs full buffer |

#### ASCII: the linear scan feeding a size-k heap

```
   flat contiguous array X  (row-major, N rows x d floats)
   +--------+--------+--------+--------+ ... +--------+
   |  x_0   |  x_1   |  x_2   |  x_3   |     | x_{N-1}|
   +--------+--------+--------+--------+ ... +--------+
       |        |        |        |              |
       v        v        v        v              v        (each: O(d) dot product vs q)
     s=0.31   s=0.88   s=0.05   s=0.91   ...   s=0.42
        \        \        |        /             /
         \        \       |       /             /
          ---------> compare to heap.top() -----
                          |
                          v   keep only the best k (=3 shown), worst on top
                   min-heap (capacity k=3)
                        [ 0.42 ]      <- top = worst kept; evict this first
                       /        \
                   [ 0.88 ]   [ 0.91 ]
              after scan -> pop all, reverse -> true top-k descending: 0.91, 0.88, 0.42
```

The three best of the shown stream `{0.31, 0.88, 0.05, 0.91, 0.42}` are exactly `{0.91, 0.88, 0.42}`, which is what the heap holds — `0.42` (the worst of the kept three) sits on top, ready to be evicted first if a better score arrives. Note the data flows **one direction, once, left to right**. We never revisit `X[i]`. That property is the key to the next subsection.

### The hidden truth: brute force is memory-bandwidth-bound

A naive reading says "768M multiply-adds, so it's compute-bound." On modern hardware, usually **not**. Walk the numbers. Each vector is `768 floats * 4 bytes = 3,072 bytes ≈ 3 KB`. The whole corpus is:

```
1,000,000 * 3 KB ≈ 3 GB  that must stream from RAM through the CPU, once per query
```

A single CPU core — even with AVX2/AVX-512 FMA peaking in the tens-to-low-hundreds of GFLOP/s — can issue MACs far faster than the memory subsystem can deliver 3 GB. The dot product does only ~2 flops per 4 bytes loaded (one multiply, one add per float) — a dismal **arithmetic intensity** of ~0.5 flop/byte. So the core spends most of its time *waiting for bytes*, not computing; this is the bottleneck that bites before the compute ceiling does. The saving grace, and the reason brute force is even tolerable, is the access pattern: the scan reads `X` **sequentially through a flat contiguous array**. Sequential reads let the hardware prefetcher run full tilt and saturate DRAM bandwidth, and they're SIMD-perfect — SIMD (**S**ingle **I**nstruction, **M**ultiple **D**ata: one CPU instruction operating on a whole vector of values at once) lets you load and multiply 8 or 16 floats per instruction (a 256-bit AVX2 register holds 8 float32s; a 512-bit AVX-512 register holds 16). A row-major, tightly packed layout is therefore not a detail — it's the difference between bandwidth-bound (good) and latency-bound cache-miss hell (catastrophic). This is the launchpad for **SIMD & Memory-Bandwidth Optimization**, where we make every one of those 3 GB count.

The deeper implication: since you're memory-bound, **shrinking the bytes per vector buys speed almost for free**. Store `float16` instead of `float32` and the corpus halves to ~1.5 GB — roughly 2x faster scans at negligible accuracy loss. Quantize to `int8` and it's ~0.75 GB. That insight is the seed of **Product Quantization & Compression**.

### Naive brute force vs ANN: the master trade-off

| Axis | Brute force (exact) | ANN (IVF / HNSW / PQ) |
|---|---|---|
| Accuracy / recall@k | **1.0, exact, provable** | < 1.0, tunable (e.g. 0.90–0.99) |
| Query latency | `O(N·d)` — slow, grows linearly with N | sublinear *in practice* — HNSW empirically ~`O(log N)` at fixed `ef`; IVF ~`O(sqrt(N)·d)` when `nlist ≈ sqrt(N)`; PQ mainly shrinks the per-distance constant, not the candidate count |
| Index build cost | **zero** (just store the array) | minutes to hours (clustering / graph build) |
| Memory | raw vectors only (~3 GB here) | raw + index overhead (graph links, centroids, codes) |
| Add / delete a vector | trivial — append to array | costly — rebuild or incremental graph surgery |
| Implementation complexity | **a loop and a heap** | high (covered in IVF & HNSW sections) |
| Determinism | fully deterministic | may vary with `ef`, seeds, insertion order |

The pattern to internalize: brute force is *worse at exactly one thing* — query latency at scale — and *better at everything else*. ANN exists solely to fix that one weakness, and it pays for the fix in build time, memory, complexity, and a sliver of recall.

### When brute force is the *right* choice

Don't reach for HNSW reflexively. Brute force wins when:

- **Small `N`.** Below ~10k–100k vectors, the scan finishes in microseconds-to-low-milliseconds and an ANN index is pure overhead and bug surface. Per-user document sets, a single PDF, a chat session's history — just scan.
- **Exactness is mandatory.** Legal/medical/financial retrieval where missing the true top result is unacceptable, or anything where "approximately the right document" is the wrong answer.
- **High churn.** Data changes faster than you could rebuild an index — append-only or constantly-mutating corpora. Brute force has zero build cost, so there's nothing to invalidate.
- **GPU batched search.** A dot product against all of `X` is a dense matrix–vector (or matrix–matrix for batched queries) multiply — exactly what GPUs eat for breakfast. `Q[B x d] · X^T[d x N] = scores[B x N]` runs at tens of TFLOPs; brute force over millions of vectors can be *faster* than a CPU ANN index, with `recall = 1.0`.
- **As the ground-truth oracle.** Even when production uses ANN, you keep brute force around forever to generate the labels that measure that ANN (see **Measuring Recall & Benchmarking**).

The mental model for the rest of nanoRAG: we will spend most of our energy beating brute force on latency, while treating its *answers* as the definition of correct. You can't outrun something you can't measure — so we measure with this.

### Common pitfalls & misconceptions

- **"Sort all N scores, take k."** Almost never right — you pay `O(N log N)` to read `k` results. Use a size-`k` heap (`O(N log k)`) or `std::nth_element` (`O(N)` avg partition). Sorting `N` is the single most common brute-force performance bug.
- **"It's compute-bound, so SIMD alone fixes it."** It's usually *memory-bandwidth-bound* (arithmetic intensity ~0.5 flop/byte). SIMD helps, but the bigger lever is moving fewer bytes (contiguous layout, `float16`/`int8`), because you're waiting on DRAM, not the ALU. See **SIMD & Memory-Bandwidth Optimization**.
- **Mixing up min-heap vs max-heap.** To keep the top-`k` *largest* similarities you use a **min**-heap so the *worst kept* score sits on top for cheap `O(1)` eviction tests. (For distances where smaller is better, flip the comparison or negate scores — keep one convention.)
- **Assuming `std::nth_element` is unconditionally linear.** It's `O(N)` *on average*; naive quickselect is `O(N^2)` worst case. Standard libraries use introselect to cap it at `O(N log N)` — don't expect linear time on adversarial inputs.
- **Confusing `partial_sort` with `nth_element`+sort.** `std::partial_sort` is `O(N log k)` (it heap-orders the top `k` over a full scan); `std::nth_element` then `std::sort` on the `k` is `O(N + k log k)`. They are different costs for different jobs.
- **Comparing cosine and L2 results without normalizing.** They only coincide when vectors are unit-length (`||q-x||^2 = 2 - 2 q.x`), and dot product equals cosine similarity only then too. Forget to normalize and your "exact" baseline is exact for a different metric than your ANN index — your recall numbers become meaningless.
- **Ragged / array-of-pointers vector storage.** Storing each vector as a separately-allocated buffer destroys sequential prefetch and SIMD. Brute force is only fast on a *flat, row-major, contiguous* `N x d` block.
- **Forgetting ties and degenerate `k`.** When `k >= N`, return everything; when scores tie at the `k`-th boundary, results can be nondeterministic — fix an index tiebreak if your recall test compares against brute force, or the oracle itself becomes ambiguous.


> **🎯 Key takeaways**
> - Brute-force k-NN scores every one of N vectors at O(N*d) and selects the top-k; for N=1e6, d=768 that is 768M MACs per query, scaling linearly in both N and d with no logarithm to hide behind.
> - Brute force is the recall=1.0 ground-truth oracle: you cannot compute recall@k for any ANN method without it, so build it first and keep it forever as the test harness.
> - Selection should never fully sort N. A bounded size-k min-heap (worst-on-top) is O(N log k) and streaming-friendly with a cheap O(1) reject test; std::nth_element+sort is O(N + k log k) (O(N) avg partition, introselect caps the O(N^2) worst case); std::partial_sort is O(N log k) — these are distinct costs, not interchangeable.
> - Brute force is memory-bandwidth-bound, not compute-bound: ~0.5 flop/byte arithmetic intensity means the core waits on DRAM. A flat, row-major, contiguous layout enables prefetch and SIMD (8 floats per AVX2 instruction, 16 per AVX-512); shrinking bytes per vector (float16 ~1.5 GB, int8 ~0.75 GB) buys near-free speed.
> - L2 and dot product coincide only for L2-normalized vectors (||q-x||^2 = 2 - 2 q.x), and dot product equals cosine similarity only then as well; compare an exact baseline against ANN under the same metric or recall numbers are meaningless.
> - Brute force is worse at exactly one thing — query latency at scale (ANN is sublinear in practice: HNSW ~O(log N) at fixed ef, IVF ~O(sqrt(N)*d), PQ shrinks the per-distance constant) — and better at everything else, so it remains the right choice for small N, mandatory exactness, high churn, GPU batched GEMM search, and ground-truth labeling.


---


## 5. ANN Idea #1 — Navigating a Graph: HNSW Deep Dive

In the previous section we hit the wall: exact nearest-neighbor search means scoring `q` against all `N` vectors, an `O(N*d)` brute-force scan that costs hundreds of milliseconds per query at `N = 1,000,000`, `d = 768`. We accepted a deal: give up a sliver of correctness (return the *approximate* top-`k`, missing a neighbor now and then) in exchange for orders of magnitude more speed. **HNSW — Hierarchical Navigable Small World graphs — is the algorithm that cashes that deal.** It is the default index in FAISS, Qdrant, Weaviate, Milvus, pgvector, and most modern vector databases, and for good reason. This is the centerpiece of nanoRAG, so we build it from the dirt up.

The whole idea rests on one shift in perspective. Brute force treats the database as an unordered *bag* of vectors. HNSW treats it as a *map* — a road network where each vector knows a handful of its neighbors, and search means **walking the roads toward the query** instead of teleporting to every point. If the roads are laid out well, you reach the destination after a few dozen hops, never touching the other 999,000+ points.

### Part A — Navigable small-world graphs: search as a walk

#### The analogy: finding a house in a city with no map, only neighbors

Imagine you're dropped at a random street corner in a sprawling city and told to find a specific house. You have no map and no GPS. But every person you meet knows the addresses of the ~10 houses nearest to *their* house. Your strategy: ask the current person "which of your neighbors is closest to my target?", walk to that neighbor, ask again, repeat. Each step lands you strictly closer. You stop when nobody nearby is closer than where you stand — you've arrived (or near enough).

That is **greedy best-first search on a proximity graph**, and it is the beating heart of HNSW.

#### Building the graph

Construct a graph `G = (V, E)` where each vertex is a database vector `x_i`. Draw an edge between two vectors if they are near each other (we'll make "near" precise later). The result is a *proximity graph*: edges connect things that are close in the embedding space.

```
A proximity graph over 2D points (think of these as projected 768-dim vectors)

        x2 ---- x3
       /  \    /  \
     x1    \  /    x4
      |     x5      |
     x6 ---- x7 --- x8         q = query (NOT in the graph)
        \    |     /
         x9--x10--x11                    * q
```

Each `x_i` stores a short list of edges — its **friend list**. The degree (number of friends) is kept small and roughly constant, say `M ≈ 16`. So total storage for the graph is about `M * N` edges, independent of how the points are scattered.

#### Greedy search, step by step

To find the neighbor of `q`, pick any entry point `e` and walk downhill in distance:

```
GREEDY-SEARCH(graph, q, entry_point e):
    current = e
    loop:
        # look at all friends of `current`
        best_friend = argmin over f in neighbors(current) of dist(q, f)
        if dist(q, best_friend) < dist(q, current):
            current = best_friend          # hop closer
        else:
            return current                  # local minimum — stop
```

Keep this loop in mind — the beam search we build in Part B is *exactly* this loop generalized to track `ef` candidates at once instead of one. Setting `ef = 1` recovers this code verbatim.

Here `dist(q, x)` is whatever metric your embeddings live in. For unit-normalized embeddings (both the query *and* the database vectors normalized — the usual case in RAG, see **Section: Distance Metrics & Why Cosine**) we have `||q - x||^2 = 2 - 2*cos(q, x)`, so minimizing squared L2 is exactly maximizing cosine — identical ranking. We minimize squared L2:

```
dist(q, x) = ||q - x||^2 = ||q||^2 - 2*(q.x) + ||x||^2
```

Here `q.x` denotes the dot product `sum_i q_i * x_i`. The expansion matters for a practical reason: `||q||^2` is the same for every candidate (constant per query), and `||x||^2` can be cached per vector, so ranking by L2 reduces to ranking by `-(q.x)` — the dot product is the only per-pair work. That is *why*, for unit-normalized vectors, cosine and L2 give identical orderings.

Worked micro-example. Say (in a toy 2D world) `q = (0.9, 0.1)`, and we're standing at `x6 = (0.1, 0.6)` whose friends are `{x1, x7, x9}`:

```
x1 = (0.2, 0.8) -> dist^2 = (0.9-0.2)^2 + (0.1-0.8)^2 = 0.49 + 0.49 = 0.98
x7 = (0.5, 0.4) -> dist^2 = 0.16 + 0.09 = 0.25     <- closest friend
x9 = (0.1, 0.3) -> dist^2 = 0.64 + 0.04 = 0.68
current x6      -> dist^2 = 0.64 + 0.25 = 0.89
```

`x7` (0.25) beats current `x6` (0.89), so we hop to `x7` and repeat. We keep descending until no friend improves on where we stand.

#### Why "small-world" — the magic of a few long edges

A pure "connect-to-nearest" graph is a problem: it's all *local* roads. To cross the city you'd take thousands of tiny steps. The fix comes from the famous **"six degrees of separation"** observation: real social networks connect any two people in ~6 hops because, on top of dense local friendships, a few people have *distant* acquaintances — a friend in another country. Those rare long-range edges collapse the diameter of the graph from `O(N)` to `O(log N)`.

A graph with (i) dense local clustering plus (ii) a sprinkle of long-range edges is a **navigable small-world (NSW) graph**. Greedy search on it takes the long edges first to get into the right region fast, then short edges to home in.

#### The two failure modes of flat greedy search

Pure greedy on a single flat graph has two real weaknesses:

1. **Local minima.** Greedy only ever moves to a *strictly closer* friend. If you land in a pocket where every friend is farther from `q` than you are — but the *true* nearest neighbor sits across a small gap with no edge bridging it — you halt early at the wrong answer. (Picture standing in a cul-de-sac: every neighbor is "uphill," yet the target is one block over with no connecting road.)

2. **Slow long-range navigation.** If the random long edges are scarce or poorly placed, getting from a far-away entry point into the target's region takes many hops.

Both problems have the *same* cure, and it's a beautiful one: **build the long-range structure deliberately, in layers.**

### Part B — Add hierarchy like a skip list

#### The analogy: airline hub-and-spoke

You want to fly from a tiny regional airport in rural Japan to a tiny regional airport in rural Brazil. You do **not** island-hop in 50 short legs. You take:

```
  local feeder flight  ->  regional airport
  regional             ->  continental hub (e.g. Tokyo Haneda)
  intercontinental     ->  another mega-hub (e.g. São Paulo Guarulhos)
  regional             ->  the small Brazilian airport
  feeder               ->  your destination
```

A handful of hops, because the network is **layered**: a sparse top layer of mega-hubs with very long "express" links, denser regional layers below, and at the bottom every tiny airport. You descend the hierarchy: cross continents at the top, then refine locally at the bottom.

HNSW is *exactly* this, applied to a proximity graph. It is also the graph cousin of a data structure you may know: the **skip list**.

#### Skip-list refresher (the 1D version of the same trick)

A skip list is a sorted linked list with express lanes. The bottom level links every element. Level 1 links roughly every 2nd element; level 2 roughly every 4th; and so on. To search, you ride the top express lane until the next hop would overshoot, drop down a level, repeat. Each level halves the remaining distance, so search is `O(log N)`.

```
Level 2:  1 --------------------------------> 16 -------------> 32
Level 1:  1 --------> 8 --------> 16 -------> 24 ----> 32
Level 0:  1->2->...->8->...->16->...->24->...->32      (every element)
```

HNSW generalizes skip-list "levels" into graph "layers," and "the next element" into "the nearest neighbor in this layer."

#### The HNSW layered structure

```
                         HNSW: layers of proximity graphs
                         ================================

  Layer 2 (sparse,         (e) entry point
  long "express" links)      x4
                              |
                              x9 ............... x20
                              :                   :
  ---------------------------:-------------------:------------------
  Layer 1 (denser)      x4   :   x9    x12   x17 :   x20    x25
                         \   :  /  \   /        \ :  /  \
                          x4-x9   x12--x17       x20   x25
                          :        :    :         :     :
  ---------------------------:-----:----:---------:-----:-----------
  Layer 0 (ALL N points,  x1-x2-x3-x4-x5-...-x12-...-x20-...-x30
  densest, full graph)    every vector lives here, richly connected
```

Key invariants:

- **Every point lives in Layer 0.** Higher layers contain progressively *fewer* points (a random subset of the layer below).
- A point present at layer `l` is also present at all layers below it (`l-1, l-2, ..., 0`).
- Each layer is its own proximity graph over the points it contains. Higher = sparser points = edges that span longer distances = "express links."
- There is one **entry point**: the current top-layer node. It is not fixed — it can change as taller nodes are inserted (a new node that draws a higher top layer than any existing node becomes the new entry point; see INSERT below).

#### Search: descend the layers

Search starts at the single entry point in the top layer and zooms in:

```
HNSW search descent for query q  (entry at top, refine toward bottom)
====================================================================
  Legend: arrows = direction of the greedy walk;
          the rightmost node of each layer drops to become the
          next layer's entry point.

  Layer 2:   (e)x4 -------------> x20      (big jumps; best -> drop down)
                                    |
  Layer 1:                        x20 -> x17 -> x12   (medium; best -> drop)
                                                 |
  Layer 0:                                      x12 -> x11 -> x10
                                                       (small steps;
                                                        collect ef best
                                                        candidates here -> top-k)

  q sits "below" the x10/x11 region; final hops refine to true neighbors.
```

The crucial mechanism: the best node found at layer `l` becomes the **entry point** for layer `l-1`. Upper layers do *coarse* navigation (cheap, few nodes, long edges → get into the right neighborhood fast). The bottom layer does *fine* refinement against the full point set. This gives the airline itinerary: continents first, then the local taxi.

To make the descent concrete, give the bottom-layer nodes coordinates near our query `q = (0.9, 0.1)`:

```
x12 = (0.4, 0.4) -> dist^2 = 0.25 + 0.09 = 0.34
x11 = (0.7, 0.2) -> dist^2 = 0.04 + 0.01 = 0.05     <- nearest so far
x10 = (0.6, 0.3) -> dist^2 = 0.09 + 0.04 = 0.13
```

The greedy walk `x12 -> x11` descends in distance (0.34 -> 0.05), and the `ef`-beam keeps both `x11` and `x10` as the top candidates — so the search terminates on verifiably-nearest nodes, not asserted ones.

#### The precise bottom-layer search: beam width `ef`

At upper layers HNSW uses plain greedy (find the single best, drop down). At the **bottom layer** (and during construction) it runs a more careful **beam search** that keeps a *set* of candidates instead of a single current node. This is where the all-important `ef` parameter lives.

We need **two heaps of opposite polarity** because each step asks two questions: *what is the most promising node still to explore?* (a min-heap on `candidates`, so the nearest unexplored frontier node is on top) and *what is the worst result I am currently keeping?* (a max-heap on `found`, so the `ef`-th best — the one to evict — is on top).

```
SEARCH-LAYER(q, entry_points, ef, layer):
    visited     = set(entry_points)
    candidates  = min-heap of entry_points keyed by dist(q, .)   # frontier to explore
    found       = max-heap of entry_points keyed by dist(q, .)   # best ef so far

    while candidates not empty:
        c = candidates.pop_nearest()                # most promising frontier node
        f = found.peek_farthest()                   # current ef-th best (re-read each step)
        if dist(q, c) > dist(q, f):
            break                                   # frontier can't beat our results -> stop

        for e in neighbors(c) in this layer:
            if e not in visited:
                visited.add(e)
                f = found.peek_farthest()
                # the `or found.size < ef` clause lets the beam fill up before
                # pruning starts, so the first ef nodes are always admitted
                if dist(q, e) < dist(q, f) or found.size < ef:
                    candidates.push(e)
                    found.push(e)
                    if found.size > ef:
                        found.pop_farthest()        # keep only ef best
    return found                                    # ef nearest; take top-k from these
```

(`f = found.peek_farthest()` is re-read inside the loop because `found` changes as we push/pop — it is not redundant; each read sees the *current* worst kept result.)

In words: maintain a **dynamic candidate list of size `ef`** (the "beam"). Always expand the most promising unexplored node, adding its friends if they improve the beam. Stop when even the best unexplored frontier node is farther than your worst kept result — no point digging further. Finally return the top-`k` of the `ef` survivors.

A one-iteration trace on the toy bottom layer (using the coordinates above, `ef = 2`). Suppose we enter with `found = {x10 (0.13), x11 (0.05)}` and pop the nearest unexpanded candidate `x12` (0.34) — wait, `x12` is farther than our worst kept node `x10` (0.13), so the `dist(q, c) > dist(q, f)` test fires and we **break**: the frontier can no longer beat the beam, and `{x11, x10}` is returned. Now suppose instead we had popped a candidate whose friend `x11` (0.05) was newly discovered while `found = {x10 (0.13), x12 (0.34)}`: since `0.05 < 0.34` (the worst kept), `x11` is pushed and `x12` is evicted by `pop_farthest()`, leaving the strictly better beam `{x11, x10}`. That eviction-on-improvement is the whole mechanic.

`ef` (called `efSearch` at query time) is the **single most important recall/speed knob**:

- `ef = 1` collapses to plain greedy — fast, but easily stuck in a local minimum (one wrong pocket and you're done). Low recall.
- Larger `ef` keeps more backup candidates in the frontier, so when one path dead-ends the search can back up and expand the next-best *retained* candidate — escaping a local minimum that single-node greedy could not. (It is one best-first frontier with backups, not several independent walks.) Higher recall, but you visit and distance-compute more nodes. Slower.
- `ef` must satisfy `ef >= k` (you can't return 10 neighbors from a beam of 5).

```
Typical recall vs efSearch at N = 1,000,000, M = 16  (illustrative)
-------------------------------------------------------------------
 efSearch | dist comps/query (approx) | recall@10 | latency
 ---------|---------------------------|-----------|---------
    10    |        ~600               |   ~0.85   | fastest
    40    |       ~1,500              |   ~0.95   | fast
   100    |       ~3,000              |   ~0.98   | medium
   200    |       ~5,500              |   ~0.99   | slower
   400    |      ~10,000             |   ~0.995  | slowest

 Contrast: brute force = 1,000,000 dist comps/query for recall 1.000
```

Even `ef = 200` touches ~5,500 of a million points — a ~180x reduction in distance computations for 99% recall. *That* is the deal paying off.

### Part C — Insertion: building the index

Search is elegant, but it only works if the layers were built well. Insertion is where the cleverness — the geometric level distribution and the neighbor-selection heuristic — actually lives.

#### Step 1 — Assign the new node a maximum layer (the geometric coin-flip)

When inserting node `x`, draw its top layer `l` from an exponentially decaying distribution. The standard formula:

```
l = floor( -ln(uniform(0,1)) * mL )      where  mL = 1 / ln(M)
```

This is the continuous analog of flipping a biased coin: with probability ~`1/M` a node "promotes" to the next layer up. Concretely, the fraction of nodes reaching layer `l` is roughly `(1/M)^l`:

```
With M = 16  (so ~1/16 promotion probability per layer):

 Layer 0:  N         nodes  = 1,000,000   (everyone)
 Layer 1:  ~N/16            ≈ 62,500
 Layer 2:  ~N/256           ≈ 3,906
 Layer 3:  ~N/4096          ≈ 244
 Layer 4:  ~N/65536         ≈ 15
 Layer 5:  ~N/1,048,576     ≈ 1            <- the lone entry point at top
```

So the number of layers is `~log_M(N)` — about 5 for a million points with `M = 16`. Almost everyone lives only at the bottom; a vanishing few become hubs. This is precisely what makes upper-layer search cheap (few nodes) and the descent `O(log N)`. The hub-and-spoke airport network *emerges* from this random promotion rather than being hand-designed.

#### Step 2 — Find neighbors layer by layer, top to bottom

```
INSERT(x):
    l = sample_level()                         # geometric draw above
    ep = entry_point                           # a single node
    # Phase 1: from the top down to layer l+1, plain greedy (ef = 1) to relocate ep
    for layer from top_layer down to l+1:
        ep = greedy_search_one(x, ep, layer)   # ride express lanes to x's region (one node)
    ep_set = {ep}                              # wrap the single greedy result as a set
    # Phase 2: from layer l down to 0, beam search + connect
    for layer from min(l, top_layer) down to 0:
        candidates = SEARCH-LAYER(x, ep_set, efConstruction, layer)  # takes a SET of eps
        neighbors  = SELECT-NEIGHBORS(x, candidates, M)   # the heuristic, below
        add bidirectional edges between x and each neighbor
        for each neighbor n:                   # prune n if it now exceeds degree cap
            if degree(n) > M_max:              # M_max = M*2 at layer 0, M elsewhere
                n.edges = SELECT-NEIGHBORS(n, n.edges, M_max)
        ep_set = candidates                    # seed next layer's beam with the whole
                                               # found-set (all exist one layer down),
                                               # widening the beam during construction
    if l > top_layer: entry_point = x          # new node became the tallest -> new entry
```

Note the `ep` type. In Phase 1, `ep` is a **single node** (`greedy_search_one` returns one node, riding the express lanes). Before Phase 2 we wrap it as a one-element set `ep_set`, because `SEARCH-LAYER` accepts a *set* of entry points. After each layer we set `ep_set = candidates` — the **whole** found-set returned by `SEARCH-LAYER` (taken *before* `SELECT-NEIGHBORS` prunes it). By the nesting invariant all of those nodes also exist one layer down, so we hand them all down as the next layer's entry points — this widens the beam during construction and yields better edges than carrying only the single best node.

When `l` exceeds the current `top_layer` (the new node is the tallest yet), Phase 1's range `top_layer down to l+1` is empty, Phase 2 starts at `min(l, top_layer) = top_layer`, and the new node simply becomes the entry point. The extra top layers between the old top and `l` contain only this node (no neighbors to select there) until later insertions populate them.

`efConstruction` is the beam width *during building* — the analog of `efSearch` but for insertion. Bigger `efConstruction` examines more candidates per layer, producing a higher-quality graph (better edges) at the cost of slower builds.

#### Step 3 — The neighbor-selection heuristic (the part everyone gets wrong)

Naively you'd connect `x` to its `M` *closest* candidates. **Don't.** If `x` sits at the edge of a tight cluster, its `M` nearest points are all *inside* that cluster — bunched in one direction. You'd waste all `M` edges pointing into one corner and have **zero edges escaping the cluster**, recreating the local-minimum trap: searches that need to leave the cluster get stuck.

The HNSW heuristic instead picks a **diverse, navigable** set. Process candidates from nearest to farthest; **keep a candidate `c` only if it is closer to `x` than to every already-selected neighbor.** Intuitively: only add `c` if it opens a *new direction* not already covered by an existing edge.

```
SELECT-NEIGHBORS-HEURISTIC(x, candidates, M):
    result = []
    for c in candidates sorted by dist(x, c) ascending:
        if for all r in result: dist(x, c) < dist(c, r):
            result.append(c)            # c is in a "new direction", keep it
        if len(result) == M: break
    return result
```

Why does "closer to `x` than to any already-chosen neighbor" mean "a new direction"? If `c` is closer to some already-chosen `r` than to `x`, then `r` is already a good stepping-stone toward `c` — an `x -> c` edge would be redundant because greedy search can reach `c`'s region via `r`. We keep `c` only when `x` is its best gateway, i.e. when `c` opens territory no current neighbor covers.

```
  Naive "M nearest"  (x at cluster edge)      HNSW heuristic (diverse)
  -----------------------------------         ------------------------
        . . . cluster . . .                        . . . cluster . . .
       .  o o o o o o  .                          .  o   o   o   .
      .  o  o\|/o  o    .                         .  o   |\   o   .
          o-- x  <-all M edges                        --x  \--------> escape edge
              |\  point INTO                            |   reaches a far point
              | \ the cluster                           |   in a new direction
          (no way out)                              (navigable both ways)

  Rule firing: a candidate deep inside the cluster is REJECTED because it
  is closer to an already-chosen in-cluster neighbor than to x; the far
  "escape" candidate is KEPT because x is its closest selected node.
```

The diverse edge set keeps the graph **navigable**: from any node there's an edge pointing roughly toward any region, so greedy/beam search rarely gets cornered. This single heuristic is the difference between ~85% and ~98% recall at the same `ef`.

### Complexity, memory, and the parameter trade-offs

**Search complexity.** Descent visits `~log_M(N)` layers; upper layers each cost `O(M)`-ish (plain greedy over a node's `M` friends, single best, drop down), and only the **single bottom layer** runs the `ef`-beam (`~O(ef*M)` distance comps — it runs *once*, not once per layer). So the work is *additive*, not multiplicative:

```
  per query ≈ O(M*log N  +  ef*M)  =  O((log N + ef) * M)
              \_________/    \____/
              descent (cheap) bottom-layer beam (dominant for typical ef)
```

each comparison being an `O(d)` dot product. The `ef*M` term dominates for typical `ef`. This is a *loose upper bound*: in practice the visited-set dedup and the early-stop `break` prune it heavily, which is why the measured ~5,500 dist comps at `ef = 200` is far below the naive `ef*M*log N ≈ 200*16*20 = 64,000` — the bottom-layer beam does not expand `M` fresh neighbors for all `ef` nodes, and revisits are skipped. For our numbers: a few thousand `768`-dim dot products instead of a million. Empirically `O(log N)`-ish scaling in `N`.

**Build complexity.** Each of `N` insertions runs a search (`efConstruction`-beam) plus edge wiring: `~O(N * efConstruction * M * log N)`. Builds are the expensive part — minutes for a million vectors. See the trade-off table.

**Memory footprint.** Two pieces:

```
 Vectors:   N * d * 4 bytes (fp32)
            = 1,000,000 * 768 * 4   = ~3.07 GB   (~3 KB per vector)

 Graph:     ~ N * M_avg * 4 bytes (neighbor IDs as int32)
            layer-0 cap is 2*M, upper layers add a little:
            ≈ N * (2M) * 4 = 1,000,000 * 32 * 4   = ~128 MB

 Total      ≈ 3.07 GB + 0.13 GB ≈ 3.2 GB
```

The graph overhead (~128 MB) is small next to the raw vectors (~3 GB). The vectors dominate — which is the entire motivation for **Section: Quantization & Compression**, where we shrink that 3 GB. (Whether to *store* full vectors at all, or only quantized ones, is the key memory lever; HNSW itself is cheap.)

#### Master trade-off table

| Parameter | Controls | ↑ raises | ↑ costs | Typical |
|---|---|---|---|---|
| `M` (degree) | edges per node | recall, robustness | memory (`~M*N`), build time | 12–48 (16 common) |
| `efConstruction` | build-time beam | graph quality → recall ceiling | build time (linear-ish) | 100–500 |
| `efSearch` | query-time beam | recall@k | query latency (linear-ish) | 40–400, tune to target recall |

The clean separation: **`M` and `efConstruction` are baked in at build time** (fixed once you build), while **`efSearch` is tunable per query** — you can dial recall vs latency at runtime without rebuilding. Tune `efSearch` first; only raise `M`/`efConstruction` if you hit a recall ceiling.

| | Brute force (flat) | HNSW |
|---|---|---|
| Query distance comps | `N` (1,000,000) | `~M*log N + ef*M` (~thousands) |
| Recall@10 | 1.000 (exact) | 0.95–0.99 (tunable) |
| Query latency @1M | ~100s of ms | ~sub-ms to few ms |
| Extra memory | 0 | `~M*N` links (~128 MB) |
| Build time | 0 | minutes (the price) |
| Updates | trivial append | insert = mini-search + rewire |

### Why HNSW usually wins over the alternatives

**KD-trees / ball-trees (tree partitioning) — collapse in high dimensions.** These recursively split space with axis-aligned (KD) or spherical (ball) cuts so search can prune whole branches. In 2D/3D this is brilliant. In `d = 768` it dies, victim of the **curse of dimensionality**. Intuition: a tree prunes a branch only when the query's distance to the splitting boundary exceeds its current best — but in high dimensions *almost all pairwise distances become nearly equal* (points concentrate on a thin shell; the ratio of nearest to farthest distance approaches 1). So almost no branch can be safely pruned, and the tree degenerates to scanning nearly all points — *slower* than brute force, because of the tree overhead. A vivid way to see it: a hypercube's volume rushes into its corners as `d` grows, so "nearby in one coordinate" tells you almost nothing about overall closeness. Trees split coordinate by coordinate; HNSW never partitions space — it just follows learned proximity edges, sidestepping the curse.

**LSH (locality-sensitive hashing) — needs many tables.** LSH hashes vectors so near points collide, then searches only colliding buckets. To get high recall you need *many* independent hash tables (often dozens to hundreds), each a full copy of the index — memory blows up, and you still scan large buckets. HNSW reaches the same recall with one graph and fewer distance computations.

**IVF (inverted file / clustering) — the strong contender.** IVF clusters vectors into `nlist` cells (via k-means) and at query time scans only the `nprobe` nearest cells. It's leaner in memory and pairs beautifully with quantization for billion-scale, disk-resident indexes. HNSW typically gives **better recall-per-latency at moderate scale (up to ~10–100M) and is simpler to tune**, while IVF wins on raw memory and huge scale. They're complementary, not enemies — and the heavyweight production indexes (IVF-PQ, and even **HNSW used as IVF's coarse quantizer**) combine both. We hand IVF its full treatment in **Section: ANN Idea #2 — Clustering & Inverted Files (IVF)**.

The short version of why HNSW is the default: it makes essentially no assumptions about the geometry of your space (no axis splits, no hash families, no cluster shapes), it degrades gracefully as `d` grows, and it exposes one clean runtime knob (`efSearch`) to trade recall for speed. For RAG at the scales most people actually run, that combination is hard to beat.

### Common pitfalls & misconceptions

- **"`efSearch` must be large for good recall, so set it huge."** Recall saturates: going from `ef=200` to `ef=2000` may add <0.5% recall while multiplying latency 10x. Tune `efSearch` empirically against a labeled query set to your *target* recall, then stop.
- **"Connect each node to its M nearest neighbors."** This is the #1 implementation bug. Skipping the diversity heuristic creates clustered, redundant edges with no escape routes, tanking recall and trapping search in local minima. The heuristic (`keep c only if closer to x than to any chosen neighbor`) is mandatory, not optional.
- **"Bigger M is always better."** `M` has diminishing recall returns but linear memory and build-time cost; past ~48 you usually pay a lot for little. The bottom-layer degree cap is `2*M`, not `M` — forgetting this starves layer-0 connectivity.
- **"HNSW supports cheap deletes."** It does not, natively. Removing a node leaves dangling edges and degrades navigability; most implementations only *tombstone* (mark deleted, skip at query time) and require a periodic rebuild to truly reclaim space. Plan for rebuilds in nanoRAG.
- **"The graph is the memory cost."** Backwards. At `d=768`/fp32 the raw vectors are ~3 GB while the graph is ~128 MB. The lever for memory is compressing the vectors (see Quantization), not shrinking `M`.
- **"The entry point is fixed."** It is not. It migrates to any newly inserted node that draws a top layer above the current maximum (`if l > top_layer: entry_point = x`), so the index's entry node changes over its lifetime.
- **"Greedy can't get stuck because the graph is connected."** Connectivity guarantees a path *exists*, not that *greedy* finds it. Greedy halts at any local minimum; only the `ef`-beam (keeping multiple backup candidates) and the diversity heuristic (providing escape edges) make it reliably find the global neighbor.


> **🎯 Key takeaways**
> - HNSW search cost is additive, not multiplicative: O(M*log N + ef*M) distance comparisons — the cheap greedy descent through ~log_M(N) layers plus a SINGLE ef-beam run at the bottom layer (which dominates for typical ef). The ef*M*log N form is wrong; it implies the expensive beam repeats at every layer.
> - The entry point is the current top-layer node and is NOT fixed: it migrates to any newly inserted node that draws a top layer above the existing maximum (if l > top_layer: entry_point = x).
> - The ef-beam needs two heaps of opposite polarity — a min-heap on the candidate frontier (nearest-to-explore on top) and a max-heap on the found set (worst-kept/ef-th-best on top for cheap eviction). The 'or found.size < ef' clause lets the beam fill before pruning starts.
> - Larger ef escapes local minima by retaining backup candidates in one best-first frontier that can be re-expanded when a path dead-ends — it is NOT several parallel independent walks.
> - The neighbor-selection heuristic (keep c only if dist(x,c) < dist(c,r) for all chosen r) is mandatory: if c is closer to an existing neighbor r than to x, r already covers that direction and the x->c edge is redundant; keeping only diverse 'new-direction' edges is the difference between ~85% and ~98% recall.
> - Ranking equivalence between cosine and squared-L2 requires BOTH query and database vectors unit-normalized (then ||q-x||^2 = 2 - 2*cos); ranking reduces to the dot product q.x because ||q||^2 is constant per query and ||x||^2 is cacheable.
> - During INSERT, ep is a single node in Phase 1 (greedy descent) but the whole pre-prune found-set is carried down as the entry-point SET in Phase 2 (all those nodes exist one layer down), widening the construction beam; M_max is 2*M at layer 0 and M above.
> - Memory is dominated by raw vectors (~3.07 GB at N=1M, d=768, fp32), not the graph (~128 MB) — so quantization, not shrinking M, is the memory lever.


---


## 6. ANN Idea #2 — Cheaper Comparisons: Quantization, PQ, and IVF

In the sibling section **ANN Idea #1 — Fewer Comparisons (Graphs & HNSW)** we attacked the cost of brute-force search by *not looking at most vectors*. This section attacks the other half of the bill: when we *do* look at a vector, make that look **cheaper**, and while we are at it, make the vector **smaller** so more of them fit in fast memory. These two ideas are orthogonal and they compose — the production workhorse **IVF-PQ** uses both at once.

Let's anchor the problem with numbers we'll reuse all section. A typical embedding model emits `d = 768` `float32` values per vector. That is `768 * 4 = 3072` bytes — call it `~3 KB` per vector. For `N = 1,000,000` vectors:

```
raw size = N * d * 4 bytes
         = 1,000,000 * 768 * 4
         = 3,072,000,000 bytes
         ~= 2.86 GiB
```

A single exact L2 or dot-product comparison touches all 768 floats: 768 multiply-adds streamed from RAM. At one million vectors per query, you are streaming ~2.86 GiB *per query* through the CPU. The bottleneck is almost never the arithmetic — it's **memory bandwidth**. So the whole game in this section is: *shrink the bytes, and replace float arithmetic with table lookups that stay in cache.*

### The core insight: comparisons are a memory problem, not a math problem

A modern CPU core can do tens of billions of multiply-adds per second, but it can only pull maybe ~20-50 GB/s from DRAM, and an L1 cache hit (~1 ns) is roughly 100x faster than a DRAM miss (~100 ns). When you scan 2.86 GiB per query, you are bandwidth-bound — the ALU sits idle waiting for bytes. Every technique below is really a trick to move fewer bytes and to keep the bytes you reuse inside the cache.

```
Memory hierarchy (rough, modern desktop CPU):

  registers   ~0.3 ns   |  ~1-2 KB     (<1 KB GP regs; up to ~2 KB w/ AVX-512 vector regs)
  L1 cache    ~1   ns   |  ~32-48 KB   <-- we want our hot tables to live HERE
  L2 cache    ~4   ns   |  ~256 KB-2 MB
  L3 cache    ~15  ns   |  ~8-64 MB
  DRAM        ~100 ns   |  GBs         <-- brute force streams the whole index from here
```

### Step 1: Scalar quantization (float32 -> int8)

**Analogy.** You have a thermometer that reports `21.4837 C`, but for deciding whether to grab a jacket, "21" is plenty. Scalar quantization throws away the digits you can't feel.

Each coordinate of a vector is a `float32` (4 bytes, ~7 decimal digits of precision). Embeddings rarely need that. **Scalar quantization (SQ)** maps each float coordinate independently onto a small integer range, typically `int8` (256 levels, 1 byte). That's an immediate **4x** size cut.

The simplest scheme is uniform affine quantization. Pick a per-dimension (or global) min/max, then:

```
Given coordinate value v in [v_min, v_max], encode to 8-bit code c:

  scale = (v_max - v_min) / 255
  c     = round( (v - v_min) / scale )      # c in {0, 1, ..., 255}

Decode back to an approximate float:

  v_hat = v_min + c * scale
```

**Worked micro-example.** Say one dimension ranges `v_min = -2.0`, `v_max = +2.0`, so `scale = 4.0 / 255 ~= 0.01569`. A true value `v = 0.731` encodes to `c = round((0.731 + 2.0) / 0.01569) = round(174.1) = 174`, which decodes (using the full-precision `scale = 0.0156863`) to `v_hat = -2.0 + 174 * 0.0156863 ~= 0.7294`. The quantization error here is `~0.0016`, and the worst case for any value is bounded by half a step, `scale / 2 ~= 0.008` — well below the noise floor of the embedding itself.

For `d = 768`: `768 * 1 = 768` bytes/vector, and the million-vector index drops from ~2.86 GiB to ~0.73 GiB. You can compute distances directly on the `int8` codes or decode on the fly. Distances on the codes preserve *ranking* — squared-L2 on codes equals `scale^2 *` (true distance) up to quantization error, a monotonic surrogate for the real distance — but accumulate into `int32`, not `int16`: 768 squared `int8` differences can each reach `255^2 ~= 65,025` and their sum easily overflows 16 bits. SQ is the *easy win*: trivial to implement, robust, and recall typically stays within a fraction of a percent of `float32`. It is a great default and a sane first milestone in nanoRAG before reaching for the heavier machinery below.

### Step 2: Product Quantization (PQ) — the big compression

SQ shaves 4x. **Product Quantization (PQ)** routinely gets **16x-64x**, by being far cleverer about *what* it stores.

**Analogy: paint-by-numbers.** A photo has millions of distinct colors. A paint-by-numbers kit ships, say, 24 numbered paint pots. The picture becomes a grid of *numbers* — each cell says "fill me with paint #7." You reconstruct an approximation of the original by looking up what color #7 actually is. PQ does exactly this, except: (a) instead of one palette for the whole image, it splits the vector into chunks and gives *each chunk its own palette*, and (b) the palette is *learned from your data* so the 256 chosen "colors" land where your vectors actually cluster. It's the same family of idea as JPEG: lossy compression that discards detail humans (or here, the ranking) won't miss.

#### How PQ builds the codebooks (offline)

Take each `d`-dimensional vector and **split it into `m` contiguous sub-vectors**, each of dimension `d* = d / m`. For `d = 768, m = 96`, each sub-vector has `d* = 8` dimensions.

```
One 768-d vector, split into m = 96 sub-vectors of 8 dims each:

  [================== 768 floats ==================]
   |--8--|--8--|--8--| ........ |--8--|--8--|--8--|
    sub 0  sub 1 sub 2           sub93 sub94 sub95
```

The split is contiguous purely by convention — dimension order is arbitrary in an embedding, so there's nothing special about grouping dims 0-7 together. That arbitrariness is exactly why **OPQ** (a pitfall below) learns a rotation to make the split land better. For now, plain contiguous slicing is the simplest thing that works.

Now treat **subspace 0** as its own little dataset: take the first 8 dims of *all N vectors* and run **k-means** clustering on them with `k = 256` clusters. The 256 cluster centers (each an 8-dim vector) form the **codebook** for subspace 0. Repeat *independently* for each of the 96 subspaces. You end up with `m = 96` codebooks, each holding `256` centroids of dimension `d* = 8`.

Why `k = 256`? Because a cluster id then fits in **exactly one byte** (`log2(256) = 8 bits`). That is the whole reason for the magic number — it's a packing convenience, not a statistical law.

To **encode** a vector: for each subspace, find which of that subspace's 256 centroids is nearest to the vector's sub-vector, and store that centroid's **id (1 byte)**. The vector becomes `m` bytes.

```
Encoding one vector with PQ (m = 96, k = 256):

  sub 0  -> nearest centroid in codebook 0 -> id  42  (1 byte)
  sub 1  -> nearest centroid in codebook 1 -> id 201  (1 byte)
  sub 2  -> nearest centroid in codebook 2 -> id   7  (1 byte)
   ...                                              ...
  sub 95 -> nearest centroid in codebook 95-> id 130  (1 byte)

  PQ code = [42, 201, 7, ..., 130]   <-- 96 bytes total
```

#### The compression, in numbers

```
Original  : d * 4 bytes            = 768 * 4 = 3072 bytes
PQ code   : m * 1 byte             = 96  * 1 =   96 bytes
Compression ratio                   = 3072 / 96 = 32x
```

For `N = 1,000,000`: the index shrinks from ~2.86 GiB to **~92 MB** — small enough to sit trivially in RAM, with the code array streaming at high cache reuse during a scan. (Don't mistake this for "the index fits in cache": 92 MB exceeds even large L3 caches (`~8-64 MB` above), so the codes still come from RAM. The object that stays cache-resident is the tiny ADC lookup table introduced below, not the 92 MB code array.) The codebooks themselves cost `m * k * d* * 4 = 96 * 256 * 8 * 4 ~= 786 KB`, negligible and shared by all vectors.

How many *distinct* vectors can PQ represent? Each subspace independently picks one of 256 codes, so the total number of representable points is `256^m = 256^96 = 2^768`. That astronomically large *implicit* codebook is the "product" in Product Quantization — you get an enormous expressive vocabulary from `m` tiny codebooks via their Cartesian product, while only ever storing `m * 256` centroids.

#### ADC: making the comparison nearly free

Here is the part that makes PQ *fast* and not just *small*. We define it carefully because it's the crux.

> **Asymmetric Distance Computation (ADC).** "Asymmetric" means the query stays a **full-precision** vector while the database vectors are **quantized codes**. We never decode the database vectors back to floats. Instead, at query time we precompute, *once per query*, a small lookup table of partial distances, and every database vector's approximate distance becomes a sum of table lookups.

**Analogy: the multiplication table.** As a kid you didn't recompute `7 * 8` from repeated addition every time — you memorized a 10x10 grid once and *looked it up*. ADC builds a fresh "multiplication table" at the start of each query and then reuses it across all million vectors.

Concretely, for squared-L2 distance, the approximate distance between query `q` and a PQ-coded vector decomposes per subspace because the subspaces are disjoint:

```
Split q the same way:  q = [q^(0), q^(1), ..., q^(m-1)]
A database vector's code:  code = [c_0, c_1, ..., c_{m-1}]
Let centroid(j, c) = the c-th centroid in codebook j.

  d_approx(q, code)^2  =  sum over j of  || q^(j) - centroid(j, c_j) ||^2
```

The trick: for subspace `j`, the term `|| q^(j) - centroid(j, c) ||^2` depends only on `q^(j)` and the centroid id `c` — **not on which database vector we're looking at**. So precompute it for all 256 possible ids:

```
Query-time precompute (ADC table), done ONCE per query:

  for j in 0..m-1:
      for c in 0..255:
          LUT[j][c] = || q^(j) - centroid(j, c) ||^2

  LUT is an m x 256 table of floats.
  Cost: m * k * d* multiply-adds = 96 * 256 * 8 ~= 196,608 ops.  (Trivial.)
  Size: m * k * 4 = 96 * 256 * 4 = 98,304 bytes ~= 96 KB.
```

Yes, the LUT build does ~196k multiply-adds — more than one exact 768-FMA comparison. But this float-multiply cost is paid **once** and amortized over all `N` scored vectors (~196k ops / 1M vectors `<< 1` op per vector), which is exactly why the per-vector hot loop below has *zero* multiplies:

```
Per database vector (the hot loop, run N times):

  dist = LUT[0][code[0]] + LUT[1][code[1]] + ... + LUT[m-1][code[m-1]]

  -> m = 96 lookups + 96 adds per vector.
  -> reads 96 bytes of code + indexes a ~96 KB table that stays HOT in cache.
```

Compare the work per database vector:

```
 Exact float32 L2:   d   = 768 multiply-adds + stream 3072 bytes from DRAM
 PQ + ADC:           m   = 96  add + lookups + stream   96 bytes, table in cache
```

We replaced 768 fused-multiply-adds and a 3 KB DRAM read with 96 adds and a 96-byte read against a table that lives in L1/L2. That is a double win — fewer bytes moved *and* the arithmetic is gone. (A 4-bit variant, `k = 16`, packs even tighter and lets the LUT live entirely in L1, which SIMD-friendly libraries like FAISS's "fast-scan" exploit; that's a natural later optimization for nanoRAG.)

#### Accuracy vs compression: the `m` knob

PQ is lossy — each sub-vector is rounded to the nearest of 256 centroids, so `d_approx` only approximates the true distance. The dial is `m`:

- **Larger `m`** -> smaller subspaces (`d* = d/m` shrinks) -> each subspace is easier to cluster well with 256 centroids -> **more accurate**, but **less compression** (code is `m` bytes) and a bigger LUT/longer inner loop.
- **Smaller `m`** -> fatter subspaces -> 256 centroids must cover a higher-dimensional chunk (the curse of dimensionality bites) -> **more compression**, **lower recall**.

```
For d = 768:

  m=192  -> d*=4   -> 192 B/vec -> 16x  -> highest recall
  m= 96  -> d*=8   ->  96 B/vec -> 32x  -> common sweet spot   <-- our worked example
  m= 48  -> d*=16  ->  48 B/vec -> 64x  -> aggressive, recall drops
  m= 24  -> d*=32  ->  24 B/vec ->128x  -> lossy, usually re-ranked
```

In practice PQ is run with **re-ranking**: PQ gives you a cheap shortlist of, say, the top 1000 candidates, then you fetch the *original* `float32` vectors for just those 1000 and rank them exactly. You pay one small, exact pass to recover most of the lost recall. (See **Reranking & the Two-Stage Retrieval Pipeline**.)

### Step 3: IVF — searching fewer cells

PQ made each comparison cheap, but ADC still scans **all N** codes. The **Inverted File index (IVF)** cuts the *number* of candidates, just like the graph in **ANN Idea #1** did — only via partitioning instead of a navigable graph.

**Analogy: a library by section.** To find a book you don't read every spine in the building. You walk to the right section (Science Fiction), and maybe a neighboring one, and only scan those shelves. IVF assigns each vector to a "section" and at query time scans only the nearest few sections.

**The build.** Run a *coarse* k-means with `nlist` clusters (the **coarse quantizer**) over the full vectors. A common rule of thumb is `nlist ~= sqrt(N)`; for `N = 1M`, `nlist ~= 1000`-`4096`. Each centroid owns a **Voronoi cell** — the region of space closer to it than to any other centroid. Every database vector is filed under its nearest coarse centroid in an **inverted list** (the "inverted file": centroid id -> list of vectors that belong to it).

```
2-D sketch of a Voronoi partition (nlist = 7 cells).
Boundaries are equidistant between centroids -- note they are NOT a regular grid.
'+' = coarse centroid,  '.' = database vectors,  'q' = query.

         .  +C0  .          .   +C2 .
       .         \         /         .
      .  .        \   .   /    .  .  .
   ....+C1..........\.q./...............
       .   .         \ /   +C4  .  .
        .       . . . q . .       .       q lands in cell C1.
         \   .       / \      . . /        nearest centroid -> probe C1.
          \_________/   \________/         nprobe=3 -> also probe C1's two
          .  +C3  .      .  +C5  .          closest neighbor cells: C4, C2.
            .   .          .   .            We scan ONLY C1, C4, C2 --
              \    +C6    /                 skipping C0, C3, C5, C6.
               \___.___.__/
```

**The search.** Compare `q` to the `nlist` coarse centroids (cheap: only ~1000-4096 comparisons), pick the **`nprobe`** nearest cells, and scan only the vectors in those cells. If vectors are spread evenly, scanning `nprobe` of `nlist` cells touches roughly `(nprobe / nlist) * N` candidates instead of `N`:

```
nlist = 1024, nprobe = 8, N = 1,000,000

  candidates scanned ~= (8 / 1024) * 1,000,000 ~= 7,812
  speedup over full scan ~= 1024 / 8 = 128x  (from IVF alone)
```

**`nprobe` is the recall/speed dial.** `nprobe = 1` is fastest but misses neighbors that sit just across a cell boundary (the classic IVF failure: the true nearest neighbor is in an adjacent cell you didn't probe). Raising `nprobe` widens the net toward brute force. `nprobe = nlist` *is* brute force.

### IVF-PQ: the FAISS workhorse

Now compose them. **IVF-PQ** uses the coarse quantizer to *route* (scan few cells) and PQ codes to make each in-cell comparison *cheap* (ADC). A refinement most implementations use: instead of PQ-coding the raw vector, they PQ-code the **residual** `r = x - centroid(cell)` — the leftover after subtracting the cell's coarse centroid. Residuals are small and centered near zero, so the same 256 centroids per subspace fit them far more tightly, recovering accuracy lost to coarse partitioning. One consequence: because the residual query `q - centroid(cell)` differs for each probed cell, the ADC LUT is rebuilt **once per probed cell (`nprobe` times)**, not once per query as in plain PQ — still cheap, since `nprobe` is small and each build is the ~196k-op trivial cost above.

```
IVF-PQ query pipeline:

  q (float32, 768-d)
     |
     v
  [coarse quantizer]  compare q to nlist coarse centroids
     |  pick nprobe nearest cells
     v
  [per chosen cell] subtract cell centroid -> residual query
     |  build ADC LUT for this cell's residual subspace (nprobe builds total)
     v
  [scan inverted lists]  for each PQ code: dist = sum of m LUT lookups
     |  keep a top-(say 1000) shortlist
     v
  [optional re-rank]  fetch float32 for shortlist, score exactly -> top-k
```

This is why FAISS's `IndexIVFPQ` is the default at scale: a billion vectors become a few dozen GB instead of terabytes, each query touches a sliver of cells, and each touched vector costs a handful of cached lookups. HNSW (from **ANN Idea #1**) gives better recall-at-low-latency for medium `N` that fits in RAM; IVF-PQ wins on **memory footprint** and **billion-scale** datasets. Many systems even combine them: **HNSW as the coarse quantizer** to route into IVF cells faster than linear scan over `nlist` centroids.

### The trade-off table

| Approach | Bytes / vec (d=768) | Index size @ 1M | Work per compared vec | Recall | Build cost | Complexity |
|---|---|---|---|---|---|---|
| **float32 (exact)** | 3072 B | ~2.86 GiB | 768 FMA + 3 KB DRAM read | 100% (baseline) | none | trivial |
| **Scalar quant (int8)** | 768 B | ~0.73 GiB | 768 int ops + 768 B read | ~99.x% | none (just min/max) | low |
| **PQ + ADC (m=96)** | 96 B | ~92 MB | m=96 lookups+adds, table in cache | ~85-95% (better w/ re-rank) | k-means per subspace | medium |
| **IVF-PQ (nlist=1024, nprobe=8)** | 96 B + lists | ~92 MB + overhead | route nlist centroids, then ADC on ~(nprobe/nlist)*N | tunable via nprobe (re-rank to recover) | coarse + m k-means | high |

Reading the table: SQ is the cheap, safe 4x. PQ buys ~32x and turns float math into cache lookups. IVF adds the "search few cells" cut on top. The recall column is exactly what re-ranking (next pipeline section) is designed to claw back.

### Common pitfalls & misconceptions

- **"PQ distances are real distances."** They are *approximations*; `d_approx` can reorder near-ties. Never report PQ distances as exact scores — always re-rank the shortlist with `float32` if you need a trustworthy top-k ordering.
- **Confusing ADC with SDC.** ADC keeps the query in full precision (asymmetric) and is the right default. *Symmetric* DC (SDC) quantizes the query too and compares code-to-code via precomputed `256x256` centroid-distance tables — **one per subspace, `m` of them** (centroids from different subspaces aren't comparable). It has a slightly cheaper table build but *lower accuracy* because you've now quantized both sides. Use ADC unless you have a specific reason not to.
- **Picking `m` that doesn't divide `d`.** Subspaces are contiguous slices of size `d/m`; if `d % m != 0` you must pad or pick an `m` that divides `d`. With `d=768`, valid `m` include 96, 128, 192, 256, 384.
- **Forgetting to normalize / OPQ.** Vanilla PQ assumes each subspace carries comparable, decorrelated information. If your embeddings have wildly uneven variance across dimensions, recall suffers. **OPQ** (Optimized PQ) learns a rotation `R` applied before splitting so variance is balanced across subspaces — a near-free recall boost, just a `d x d` matmul at encode/query time.
- **Setting `nprobe = 1` and blaming PQ for low recall.** The most common IVF mistake: a query's true neighbor sits in an adjacent unprobed cell (boundary effect). Recall problems are often the coarse quantizer, not PQ. Sweep `nprobe` before touching `m`.
- **Treating the ADC LUT as cold memory.** The whole speedup assumes the `~96 KB` LUT stays in L1/L2 across the inner loop. Iterate database codes in a tight contiguous scan so the table stays hot; random access patterns that evict the LUT erase the win and you're back to bandwidth-bound.


> **🎯 Key takeaways**
> - Quantization attacks the *cost per comparison* (and the bytes moved), which is orthogonal to and composes with the *fewer comparisons* idea from HNSW — IVF-PQ uses both.
> - Brute-force search is memory-bandwidth-bound, not compute-bound: a 1M x 768-d float32 index streams ~2.86 GiB per query. The whole game is moving fewer bytes and keeping reused bytes in cache.
> - Scalar quantization (float32 -> int8) is the easy 4x win with near-baseline recall; distances on int8 codes preserve ranking but must accumulate into int32 to avoid overflow.
> - Product Quantization splits a vector into m sub-vectors, learns a 256-centroid codebook per subspace (k=256 so each id is 1 byte), and stores m bytes/vector — ~32x at m=96, with an implicit 256^96 = 2^768 representable points.
> - ADC builds an m x 256 partial-distance LUT once per query (amortized over all N vectors), turning each per-vector comparison into m cached lookups + adds with zero float multiplies and a 96-byte read.
> - The 92 MB PQ index does NOT fit in L3 cache (it still streams from RAM) — the cache-resident object is the ~96 KB ADC LUT, which must be kept hot via a tight contiguous scan.
> - IVF partitions space into nlist Voronoi cells and probes only the nprobe nearest, cutting candidates to ~(nprobe/nlist)*N; nprobe is the recall/speed dial and nprobe=1 boundary misses are the most common IVF recall bug.
> - IVF-PQ codes residuals (x - cell centroid) for tighter fit, which means the ADC LUT is rebuilt once per probed cell (nprobe times), not once per query.
> - PQ distances are approximations — always re-rank the shortlist with exact float32 for a trustworthy top-k; tune nprobe before m, and use OPQ when per-dimension variance is uneven.


---


## 7. ANN Idea #3 — Using the Hardware: SIMD, Cache, and Memory Bandwidth

You have now seen two ways to make search faster by being *clever*: avoid touching most vectors (the graph idea behind **HNSW**, ANN Idea #1, Sec 5) and make each vector smaller (the **quantization** idea, ANN Idea #2, Sec 6). This section is the third pillar, and it is the one that surprises people: **using the silicon you already paid for, fully**. No new algorithm. Same brute-force scan over `N` vectors. Yet the constant factor in front of that scan can swing by up to ~6x (with an 8x arithmetic ceiling) depending on whether you respect how a modern CPU actually moves and crunches numbers.

The punchline, which we will earn carefully: **the most important property of your dataset is not its size in vectors — it is whether it fits in cache.** The exact same hand-written SIMD kernel gives ~6x speedup on a small dataset and only ~2.8x on a big one. That gap is the entire reason the rest of nanoRAG exists.

### The master analogy: the kitchen

You are a chef doing one operation a million times: dicing carrots.

- **Scalar code** = chopping one carrot per knife stroke.
- **SIMD** = a wide chef's knife that chops **8 carrots per stroke** (or 16, on a fancier knife). Same arm motion, 8x the carrots.
- **The fridge (RAM)** is across the room. Carrots have to be *carried* from the fridge to your station before you can chop them.
- **The countertop (cache)** is the small space right next to your cutting board. Whatever is on the counter, you can grab instantly.

Here is the whole lesson in one sentence: **a faster knife is useless if your runner can't carry carrots from the fridge fast enough.** If all your carrots already fit on the countertop, the 8-wide knife gives you the full 8x. If you're processing a truckload that lives in the fridge, you spend your day standing around waiting for the runner, and the fancy knife barely helps. That waiting-for-the-runner state is called **memory-bound**. Chopping flat-out with carrots always on hand is **compute-bound**.

Everything below is just making this precise.

### What SIMD actually is

SIMD = **Single Instruction, Multiple Data**. One instruction operates on a whole vector of values packed side-by-side in a wide register.

```
A normal (scalar) float register holds ONE float32 (4 bytes):
  [ f0 ]                                            32 bits

A SIMD register holds SEVERAL, in parallel "lanes":
  SSE    (128-bit):  [ f0 | f1 | f2 | f3 ]                       4 lanes
  AVX2   (256-bit):  [ f0 | f1 | f2 | f3 | f4 | f5 | f6 | f7 ]   8 lanes
  AVX-512(512-bit):  [ f0 | ... 16 floats ...            | f15 ] 16 lanes
```

nanoRAG targets AVX2/8-lane because AVX-512 is absent on many consumer CPUs and historically triggered frequency downclocking that ate its own gains — so 8 lanes, not 16, is our working ceiling.

One `_mm256_add_ps` instruction adds two AVX2 registers lane-by-lane: 8 additions in (roughly) the time of one. nanoRAG's hot loop is the **dot product** `q.x = sum_j q_j * x_j`, which is multiply-then-accumulate. The CPU has a dedicated instruction for exactly that:

**FMA — Fused Multiply-Add.** It computes `a*b + c` in a *single* instruction, with a single rounding step. Two arithmetic operations, one instruction, and slightly better numerical accuracy than doing them separately. The AVX2 form is `_mm256_fmadd_ps(a, b, c)` = `a*b + c` across all 8 lanes at once. That's **16 floating-point operations** (8 mults + 8 adds) per instruction.

#### Scalar dot product (1 float per step)

```c
// q, x are float arrays of length d. One multiply-add per iteration.
float dot_scalar(const float* q, const float* x, int d) {
    float acc = 0.0f;
    for (int j = 0; j < d; ++j)
        acc += q[j] * x[j];      // 1 mul + 1 add, one lane
    return acc;
}
```

For `d = 768` that's 768 iterations, each touching one float.

#### AVX2 dot product (8 floats per step, with FMA)

```c
#include <immintrin.h>   // all the _mm256_* intrinsics live here

float dot_avx2(const float* q, const float* x, int d) {
    __m256 acc = _mm256_setzero_ps();          // 8 running sums, all 0
    int j = 0;
    for (; j + 8 <= d; j += 8) {
        __m256 vq = _mm256_loadu_ps(q + j);    // load 8 floats of q
        __m256 vx = _mm256_loadu_ps(x + j);    // load 8 floats of x
        acc = _mm256_fmadd_ps(vq, vx, acc);    // acc += vq*vx, 8 lanes
    }
    // 'acc' now holds 8 PARTIAL sums that must be combined ("horizontal sum"):
    //   final = acc[0]+acc[1]+...+acc[7]
    __m128 lo = _mm256_castps256_ps128(acc);   // lanes 0..3
    __m128 hi = _mm256_extractf128_ps(acc, 1); // lanes 4..7
    __m128 s  = _mm_add_ps(lo, hi);            // 4 sums: [0+4,1+5,2+6,3+7]
    s = _mm_hadd_ps(s, s);                     // pairwise add
    s = _mm_hadd_ps(s, s);                     // again -> sum in lane 0
    float result = _mm_cvtss_f32(s);
    for (; j < d; ++j) result += q[j] * x[j];  // tail (d not multiple of 8)
    return result;
}
```

What the horizontal sum actually does to the lanes (label the 8 partial sums `l0..l7`):

```
acc (8 lanes):      [ l0 l1 l2 l3 | l4 l5 l6 l7 ]
add_ps(lo,hi):      [ a  b  c  d  ]      a=l0+l4, b=l1+l5, c=l2+l6, d=l3+l7
1st hadd(s,s):      [ a+b  c+d  a+b  c+d ]      adjacent pairs added
2nd hadd(s,s):      [ a+b+c+d  ...  ...  ... ]  total now in lane 0
cvtss_f32:          reads lane 0  -> l0+l1+...+l7   (the full dot product)
```

Two subtleties that bite every beginner:

1. **The horizontal sum at the end.** Inside the loop you never add lanes to each other — that would serialize everything. Instead you keep **8 independent accumulators** and only at the very end fold them into one scalar. The fold (`_mm256_extractf128_ps` + a couple of `hadd`) costs a handful of instructions *once per vector*, negligible against 768/8 = 96 loop iterations. Beginners who add across lanes inside the loop destroy the parallelism and wonder why SIMD "did nothing." For peak throughput, also unroll with 2-4 separate accumulator registers — the single `acc` above forms a loop-carried dependency limited by FMA *latency* (~4-5 cycles), not *throughput* (2 FMAs/cycle); multiple independent accumulators keep both FMA ports busy and are a big part of why a one-accumulator kernel lands at ~6x rather than nearer the 8x ceiling.
2. **The scalar tail.** If `d` isn't a multiple of 8, the leftover elements get a plain loop. For `d = 768` (= 96 * 8) there's no tail; for `d = 770` two elements trail. Embedding dims are usually multiples of 8 or 16 precisely so this stays clean — see *Data layout* below.

So per AVX2 iteration we do 16 FLOPs instead of 2. Theoretical ceiling: 8x. **You almost never get 8x. The reason is the rest of this section.**

### The memory hierarchy: why the knife isn't the bottleneck

A CPU core can issue dot-product math astonishingly fast. The problem is *feeding* it. Memory is not one thing; it's a pyramid, fast-and-tiny at the top, slow-and-huge at the bottom.

```
                         MEMORY HIERARCHY (rough, per core, modern desktop)
                        ┌──────────────┐
        FAST, TINY      │  REGISTERS   │   ~16 x 256-bit   ~0 cycles (instant)
            ▲           ├──────────────┤
            │           │   L1 cache   │   ~32-48 KB       ~4 cycles    ~200-400 GB/s
            │           ├──────────────┤
            │           │   L2 cache   │   ~256KB-2 MB     ~12 cycles   ~hundreds GB/s
            │           ├──────────────┤
            │           │   L3 cache   │   ~8-64 MB        ~40 cycles   ~hundreds GB/s
            │           ├──────────────┤
        SLOW, HUGE      │   DRAM (RAM) │   ~8-128 GB    ~200-300 cycles ~tens GB/s
                        └──────────────┘
                                  the "fridge across the room"
```

(L1 at ~200-400 GB/s is the AVX2 single-core *load* rate — two 32-byte loads/cycle at a few GHz. The ~1 TB/s figure you sometimes see is AVX-512 or counts aggregate load+store, not the AVX2 load path this section centers on.)

Read the latency column again. An L1 hit is ~4 cycles; a DRAM access is ~200-300 cycles. **A trip to RAM costs ~50-75x more than a trip to L1.** In that ~200-cycle window, an AVX2 core could have retired *hundreds* of FMA instructions — but it's stalled, doing nothing, waiting for carrots.

Two more facts you must internalize:

- **Cache lines are 64 bytes.** Memory moves in 64-byte chunks, never single floats. Touch one float, you drag its 15 float neighbors (the rest of the 64-byte line) along for free. That's 16 contiguous float32s per line. **Layout that exploits this is free speed; layout that fights it is a tax you pay forever.**
- **Bandwidth is finite and shared.** DRAM might deliver ~20-40 GB/s of usable bandwidth to one core. That sounds huge until you divide.

#### The worked example that explains the whole section

nanoRAG corpus: `N = 1,000,000` vectors, `d = 768`, float32.

```
bytes/vector = 768 * 4 = 3072 bytes  ≈ 3 KB
total        = 1,000,000 * 3 KB      ≈ 3.07 GB
```

One brute-force query reads **all 3 GB** to score every vector. Now compare to where data can live:

- L3 cache on a good desktop: ~32 MB. **3 GB does NOT fit.** Not even close — it's ~100x too big. Every vector must be fetched from DRAM, used once for one dot product, and evicted. The query is a 3 GB streaming read from RAM.
- A *small* dataset, say `N = 8,000` vectors: `8000 * 3 KB ≈ 24 MB`. **That fits in L3.** After the first query warms the cache, subsequent queries read vectors at L3/L2 speed.

Now do the bandwidth math for the big case. Pick a concrete usable single-core figure, say ~25 GB/s — the low-middle of that 20-40 GB/s range, since one core rarely saturates the shared bus on its own:

```
time_to_read_data = 3.07 GB / 25 GB/s ≈ 123 ms   (just to MOVE the bytes)
```

That ~123 ms is a **floor set by memory, not by arithmetic.** Whether you do the math with a slow scalar loop or a blazing AVX2+FMA kernel, you cannot finish faster than the bytes can arrive. The math is "free" — it hides under the wait for memory.

### Why ~2.8x on 3 GB but ~6x in cache — the same code

This is the empirical result from the project notes (measured at ~2.8x out of cache; quote it as ~2.5-2.8x to allow for run-to-run variance), and now you can derive *why* it must happen.

```
  SCENARIO A: data lives in DRAM (3 GB corpus)  ── MEMORY-BOUND
  ────────────────────────────────────────────────────────────
  scalar : [load][load]......wait on RAM......[mul][add]   ← stalled
  AVX2   : [load][load]......wait on RAM......[fmadd x8]    ← STILL stalled

  The arithmetic got 8x faster but it was never the bottleneck.
  Both versions spend most of their time staring at the fridge.
  -> measured speedup ≈ 2.8x. Crucially, the win is NOT mainly the
     cheaper arithmetic — it is memory-level parallelism: the wide
     SIMD loop issues loads faster and keeps MORE cache-line requests
     outstanding at once, so it extracts more of the available DRAM
     bandwidth. That, more than fewer ALU ops or loop control, is
     where the residual ~2.8x comes from.

  SCENARIO B: data fits in L2/L3 (small corpus)  ── COMPUTE-BOUND
  ────────────────────────────────────────────────────────────
  scalar : [load][mul][add][load][mul][add]...   ← ALU is the limit
  AVX2   : [load][fmadd x8][load][fmadd x8]...    ← 8x fewer ALU ops

  Carrots are already on the counter. The knife width now decides
  throughput, and the wide knife genuinely chops ~6-8x faster.
  -> measured speedup ≈ 6x
```

The lesson, stated bluntly: **SIMD speeds up arithmetic. It does nothing for the DRAM round-trip.** When your working set spills out of cache, you become memory-bandwidth-bound, the DRAM round-trip dominates, and the speedup collapses from the ~8x ceiling toward ~2.8x. The *only* thing that changed between the 6x run and the 2.8x run was whether the data fit in cache. Same kernel. Same compiler flags. Same machine.

#### And THIS is why Sec 5 and Sec 6 exist

You cannot make DRAM faster. So the winning move is to **reduce memory traffic**, attacking the bottleneck directly:

- **Quantization (ANN Idea #2, Sec 6) shrinks each vector.** Replace float32 (4 bytes) with int8 (1 byte) and 3 KB/vector becomes ~768 bytes/vector; the 3 GB corpus becomes ~0.77 GB. Less bandwidth needed, more of it fits in cache. You moved Scenario A toward Scenario B by making the carrots smaller.
- **HNSW (ANN Idea #1, Sec 5) touches far fewer vectors.** Instead of streaming all 1,000,000 vectors per query, the graph walk reads maybe a few thousand. You moved toward Scenario B by *not carrying most of the carrots at all*.

SIMD, quantization, and graphs are not three competing tricks — they are three coordinated attacks on the same enemy: **memory traffic.** A great RAG engine uses all three. (ANN Idea #1 and #2 are the algorithmic side; this section, ANN Idea #3, is the physical-machine side.)

### Data layout: the part you control for free

A correct SIMD kernel on a bad memory layout is a Ferrari in a traffic jam. Two layout decisions dominate.

#### 1. Flat contiguous array vs vector-of-vectors

```
GOOD: ONE flat buffer, all vectors back-to-back. Sequential, prefetchable.
  float* db;  // size N*d
  db: [ x0_0 x0_1 ... x0_767 | x1_0 x1_1 ... x1_767 | x2_0 ... ]  -> RAM
      \__________ vector 0 ___________/\_________ vector 1 ______/
  The CPU's hardware prefetcher sees the straight-line walk and
  fetches the next cache line BEFORE you ask for it. Free latency hiding.

BAD: std::vector<std::vector<float>>  ("pointer chasing")
  outer:  [ ptr0 ][ ptr1 ][ ptr2 ] ...      <- array of pointers
            │        │        │
            ▼        ▼        ▼
          [x0..]   [x1..]   [x2..]   scattered ANYWHERE in the heap
  To read vector i you first load ptr_i (a cache miss), THEN chase it
  to a random address (ANOTHER cache miss), then read the data.
  The prefetcher can't guess random addresses. Every vector ~ 2 misses.
```

A `std::vector<std::vector<float>>` of 1,000,000 entries is a million little heap allocations scattered across DRAM with a million pointers to chase. You pay an extra cache miss *per vector* and you forfeit the hardware prefetcher entirely. nanoRAG stores the corpus as **one flat `float*` of size `N*d`** and indexes vector `i` at offset `i*d`. Non-negotiable.

#### 2. Alignment (32 / 64 bytes)

SIMD has "aligned" loads (`_mm256_load_ps`, requires the address be a multiple of 32) and "unaligned" loads (`_mm256_loadu_ps`, any address). On old CPUs aligned was much faster; on modern ones the gap is small *if* the data doesn't straddle a 64-byte cache line. Aligning each vector to 32 or 64 bytes guarantees clean, line-friendly loads. Use `posix_memalign` / `aligned_alloc` (or `_mm_malloc`). When `d` is a multiple of 16 (e.g. 768), consecutive vectors stay naturally aligned in one flat 64-byte-aligned buffer — another reason embedding dims are nice round numbers.

#### 3. SoA vs AoS (Structure-of-Arrays vs Array-of-Structures)

```
AoS — store records, each with id + vector interleaved:
  [ id0 | vec0........ ][ id1 | vec1........ ][ id2 | vec2........ ]
  When you scan ONLY vectors, the ids sit between them, polluting cache
  lines with bytes you don't use during scoring.

SoA — keep the hot field (vectors) in its own dense array, ids separate:
  vectors: [ vec0........ ][ vec1........ ][ vec2........ ]  <- pure, dense
  ids:     [ id0 ][ id1 ][ id2 ] ...                        <- separate
  Every byte the scan pulls into cache is a byte it uses. No waste.
```

For the brute-force scan, **SoA wins**: keep the float vectors in one dense, hot array and the metadata (ids, doc text pointers) in parallel arrays touched only for the final top-`k`. Cache lines stay 100% useful payload.

### Build flags

The compiler will not emit AVX2/FMA unless you tell it the target supports them.

```
g++ -O3 -march=native -funroll-loops main.cpp -o nanorag
```

- `-O3` — aggressive optimization; also enables auto-vectorization of simple loops.
- `-march=native` — "compile for THIS exact CPU," unlocking AVX2/AVX-512/FMA codegen and tuning. (Caveat: the binary may then crash with *illegal instruction* on an older CPU — pin a specific `-march=x86-64-v3` for portable AVX2 builds you ship.)
- `-funroll-loops` — replicates the loop body so there are fewer branch checks per element and more independent work for the CPU to overlap; helps the SIMD loop in particular (and pairs naturally with the multi-accumulator trick above).
- `<immintrin.h>` — the header for all `_mm`/`_mm256`/`_mm512` intrinsics.

Auto-vectorization with `-O3` can sometimes match a hand-written kernel for a clean dot-product loop — but for the messier kernels (quantized int8 dot products, masked tails) hand-written intrinsics still win, which is why nanoRAG writes them explicitly.

### Naive scalar vs hand-tuned SIMD — the trade-off

The scalar baseline below is built at `-O3 -fno-tree-vectorize` (same optimization level, just no vectorization) — *not* `-O0`. Comparing optimized SIMD against an unoptimized `-O0` scalar build is a classic benchmarking error: `-O0` cripples register allocation and inflates the apparent speedup. Note that `-O3` auto-vectorization can already capture much of the 6x for a simple dot product, which is exactly the caveat in *Build flags* above; the hand-written kernel's real edge shows up on the messier int8/masked kernels.

| Axis | Scalar `-O3 -fno-tree-vectorize` | AVX2 + FMA, flat layout, aligned |
|---|---|---|
| Speed (data in cache) | 1x baseline | ~6x (compute-bound, near 8x ceiling) |
| Speed (3 GB, data in RAM) | 1x baseline | ~2.8x (memory-bound, ceiling capped by DRAM) |
| FLOPs per instruction | 2 (1 mul + 1 add) | 16 (8-lane FMA) |
| Memory bandwidth needed | same bytes | **same bytes** (SIMD does NOT reduce traffic) |
| Build cost / complexity | trivial, portable | intrinsics, alignment, tail + horizontal-sum handling, multi-accumulator unroll, CPU-feature checks |
| Portability | runs anywhere | needs AVX2 CPU; `-march` mismatch -> illegal instruction |
| Where the win comes from | — | fewer instructions on the *math* + more outstanding loads; **nothing** on the per-byte *memory wait* |

Read the bolded row twice. SIMD attacks compute. It is the right tool *only after* you have shrunk the data (Sec 6) and reduced how much you touch (Sec 5) so that compute is actually the bottleneck again.

### Common pitfalls & misconceptions

- **"SIMD gives 8x, so my whole query gets 8x faster."** No. 8x is the *arithmetic* ceiling. End-to-end speedup is capped by whatever the real bottleneck is. On a cache-resident set you'll see ~6x; on a 3 GB RAM-resident set ~2.8x, because the DRAM round-trip — which SIMD does nothing about — dominates.
- **Benchmarking against an `-O0` scalar baseline.** Comparing your tuned AVX2 kernel to an unoptimized scalar loop fabricates a speedup out of thin air: `-O0` disables register allocation and basic optimizations the scalar code would normally get. Build the scalar reference at the *same* optimization level (`-O3 -fno-tree-vectorize`) so you're measuring SIMD vs scalar, not optimized vs un-optimized.
- **Blaming the algorithm when the layout is the culprit.** A correct AVX2 kernel over `std::vector<std::vector<float>>` can be *slower* than scalar over a flat array. Pointer chasing inflicts ~2 cache misses per vector and kills the prefetcher. Fix the layout (flat `N*d` buffer) before touching intrinsics.
- **Adding lanes together inside the hot loop.** Keep 8 independent accumulators and do the horizontal sum *once* at the end. Folding lanes every iteration serializes the dependency chain and throws away the parallelism you came for.
- **Using a single accumulator and expecting peak throughput.** Even with the horizontal sum done correctly, one `__m256 acc` chains every `fmadd` to the previous one — you're bound by FMA latency, not throughput. Unroll with 2-4 independent accumulators to keep both FMA ports fed; this is much of the gap between ~6x and the 8x ceiling.
- **Forgetting the scalar tail / mishandling `d`.** If `d` isn't a multiple of the lane count, the leftover elements need a scalar cleanup loop. Skip it and you silently compute wrong dot products. Choosing `d` as a multiple of 8/16 avoids the tail and keeps vectors aligned.
- **Thinking more cores or faster math fixes a memory-bound scan.** When you're bandwidth-bound, extra cores just contend for the *same* DRAM bus and faster ALUs idle longer. The only real fix is **less traffic**: quantize (Sec 6) and prune (Sec 5).
- **Shipping `-march=native` binaries to other machines.** It bakes in your build CPU's instructions; an older target hits an unsupported opcode and dies with *illegal instruction*. Use a versioned baseline like `-march=x86-64-v3` for distributables, or do runtime CPU-feature dispatch.


> **🎯 Key takeaways**
> - The brute-force scan over an out-of-cache corpus is memory-bandwidth-bound, not compute-bound: SIMD only speeds up the arithmetic, so the realized speedup collapses from the ~8x ceiling toward ~2.8x out of cache vs ~6x when the data fits in L2/L3.
> - The decisive property of a dataset is whether it fits in cache, not how many vectors it has. The same AVX2+FMA kernel, compiler flags, and machine give ~6x (cache-resident) or ~2.8x (3 GB in DRAM) purely on that basis.
> - Because you cannot make DRAM faster, the winning move is to reduce memory traffic: quantization (ANN Idea #2/Sec 6) shrinks each vector and HNSW (ANN Idea #1/Sec 5) touches far fewer vectors. SIMD, quantization, and graphs are three coordinated attacks on one enemy — memory traffic.
> - A correct SIMD kernel on a bad layout is wasted: use one flat N*d buffer (not vector-of-vectors, which costs ~2 cache misses per vector and defeats the prefetcher), align vectors to 32/64 bytes, and keep vectors dense in SoA with metadata separate.
> - Two SIMD kernel correctness/throughput traps: keep independent per-lane accumulators and fold them with a horizontal sum once at the end, and unroll with 2-4 separate accumulator registers to beat FMA latency — a single accumulator is latency-bound and lands near ~6x instead of the 8x ceiling.
> - Benchmark fairly: compare hand-written SIMD against a scalar baseline at the same optimization level (-O3 -fno-tree-vectorize), never against -O0; and remember -O3 auto-vectorization may already capture much of the win for a clean dot-product loop.


---


## 8. Putting It Together: How Real Systems Stack the Three Ideas

You've now met the three weapons separately:

- **Skip work** (Sec. *Skipping Work: Pruning the Search Space*) — don't compare `q` against all `N` vectors; visit only a promising subset (cells, graph neighbors).
- **Cheaper comparisons** (Sec. *Cheaper Comparisons: Quantization & Compression*) — make each `q.x_i` faster/smaller via quantization (PQ, scalar) so distance is a table lookup or low-bit arithmetic.
- **Hardware** (Sec. *Hardware Sympathy: SIMD, Cache & Memory Layout*) — squeeze the comparisons you do keep through SIMD lanes and cache-friendly layouts.

> **A note on notation.** We write "the distance" as a dot product `q.x_i` or as squared L2 `|q - x_i|^2` interchangeably; for unit-normalized vectors they rank candidates identically (max dot = min L2), and the SIMD/kernel story is the same for both. The one place the choice bites is PQ: the lookup tables are metric-specific — for L2 each table stores per-subspace *squared distances*, for inner product it stores per-subspace *dot products*. Same pipeline, different table contents.

A production ANN index is never just one of these. It is a *stack* — a layered pipeline where each idea handles a different order of magnitude of the problem. This section is the architecture lesson: how the layers compose, why each real system (FAISS IVF-PQ, HNSW, DiskANN) chose its particular stack, how to pick one, and exactly which path nanoRAG takes and why.

### The intuition: a logistics company, not a single courier

Imagine you run a global parcel network and someone hands you an address (the query `q`). A naive courier drives to every house in the world and checks (`O(N)` brute force). Nobody does that. Instead:

```
  q (destination address)
       |
       v
  [1] ROUTING      pick the right region/depot        <- "skip work"
       |               (ignore 99.9% of the planet)
       v
  [2] SORTING      within the depot, narrow to a       <- "skip work" again
       |               handful of likely streets
       v
  [3] CHEAP CHECK  scan compressed manifests, not      <- "cheaper comparisons"
       |               full packages, to rank candidates
       v
  [4] FAST SCAN    the actual comparison work runs on  <- "hardware"
       |               a conveyor belt 8/16 at a time (SIMD)
       v
  [5] VERIFY       open the top few real packages       <- "rerank" (exact)
       |               to confirm the true best
       v
   k nearest
```

Every serious ANN system is some arrangement of these five stages. The art is choosing **how aggressive each stage is**, because they trade against each other: route too coarsely and you skip the true answer (recall drops); compress too hard and your cheap ranking lies; skip the verify step and you return approximate winners as if exact. The rest of this section is about reading and balancing that pipeline.

### The design space: three axes, one cube

The three ideas are (mostly) orthogonal — you can dial each independently — so the design space is a cube:

```
                cheaper comparisons (quantization)
                  ^
                  |    IVF-PQ            DiskANN
                  |   (cells + PQ)     (graph + PQ on SSD)
        full      |  /                  /
        precision | /                  /
                  +-----------------------------> skip work
                 /| brute force      HNSW          (pruning structure)
                / |  (none)         (graph)
               /  |
              v
   hardware (SIMD / layout)  -- applied to whichever comparisons survive
```

- **Axis 1 — skip work:** none (brute force) -> partition into cells (IVF) -> navigable graph (HNSW/Vamana).
- **Axis 2 — cheaper comparisons:** full `float32` -> scalar quantize (int8) -> product quantize (PQ codes + lookup tables).
- **Axis 3 — hardware:** is the surviving inner loop SIMD-vectorized and cache-blocked? This axis multiplies the other two but doesn't change *which* points you touch.

A "method" is just a named corner (or edge) of this cube. Let's walk the three corners that matter in production, reading each as a literal pipeline.

### Stack 1 — IVF-PQ (the FAISS workhorse): cells + codes + kernels

IVF-PQ is the canonical billion-scale-under-a-RAM-budget design. It stacks **all three** ideas.

**Build time.** Run k-means on a sample of the data to learn `nlist` centroids (the "coarse quantizer"). Each centroid owns an *inverted list* (a cell) holding the IDs of vectors closest to it. Then, for the *residual* of each vector (`x_i - centroid`), compute its **PQ code**: split `d` into `m` sub-vectors (`m` must divide `d`; here `d/m = 768/96 = 8` dimensions per sub-vector), quantize each against a tiny per-subspace codebook of `2^nbits` entries (typically `nbits = 8`, so 256 entries, trained by k-means *within* that 8-D subspace). Each PQ code is an index in `[0, 255]` — i.e. exactly one byte — so `m` subspaces yield an `m`-byte code (with `nbits = 8`; lower `nbits` packs tighter, e.g. 4-bit codes give `m/2` bytes). Store only the `m`-byte code, not the float vector:

```
   x_i - centroid  =  [ ...... d = 768 floats ...... ]
                       split into m = 96 chunks of 8 dims each:
                       [8][8][8] ............... [8]   (96 chunks)
                        |  |  |                   |
                        v  v  v                   v
   PQ code (1 byte/chunk): [c1][c2][c3] ........ [c96]   -> 96 bytes total
```

**Query time** — read it as the five-stage pipeline. Note the ordering: the PQ distance table is built **once per query**, then reused across *all* candidates — that amortization is the entire point of PQ.

```
q  --[1] compare q to nlist centroids -> pick nprobe closest cells     (skip work)

   --[2] build the PQ distance table ONCE per query, from the RESIDUAL
          (q - cell centroid): for each of m subspaces, precompute
          distance from the residual's sub-vector to all 256 codebook
          entries. (IVF-PQ encodes residuals, so the table depends on
          the probed cell's centroid -- FAISS's by_residual = true.)     (cheaper)

   --[3] for each candidate in each chosen cell, approx distance =
          sum of m table lookups (reused across all ~480,000 candidates) (cheaper)

   --[4] run that scan SIMD-vectorized: modern FAISS uses 4-bit codes
          (PQ4 / FastScan) so each per-subspace table fits in a SIMD
          register and lookups become in-register pshufb shuffles,
          16/32 codes per instruction                                    (hardware)

   --[5] keep top candidates, rerank with full vectors                   (verify)
   --> k nearest (approx)
```

(The classic 8-bit ADC variant instead sums `m` float32 table lookups indexed by code bytes; that path is gather-bound rather than cleanly 8/16-lane SIMD, which is exactly why FastScan's 4-bit in-register shuffle exists.)

**Worked numbers.** `N = 1,000,000,000`, `d = 768`, full vectors = `768 * 4 B ≈ 3 KB` each -> **3 TB**, impossible to hold in RAM. Choose `nlist = 65,536` cells (so ~15,000 vectors/cell), `nprobe = 32`. Stage 1 compares `q` to 65,536 centroids; stages 2–3 visit `32 * 15,000 ≈ 480,000` candidates instead of 1e9 — a **~2000x** skip. PQ with `m = 96, nbits = 8` compresses each 3 KB vector to **96 bytes** (a `32x` shrink), so the whole index is `~96 GB` — RAM-feasible. (`m = 96` here is a modest `32x`; production billion-scale setups often push `m` smaller, e.g. `16`–`64`, for `48x`–`192x` compression at some recall cost.) Stage 4's per-candidate distance is `96` byte-indexed table lookups summed in SIMD, not a 768-wide float dot product.

The key insight: **IVF does the coarse skipping, PQ does the cheap comparing, SIMD does the fast scanning** — three ideas, three layers, each attacking a different cost.

```
distance(q, x_i)  ~=  sum_{s=1..m}  LUT_s[ code_i[s] ]
                       \_________________________________/
                        m lookups + adds; the LUTs (here ~96 KB)
                        live hot in L1/L2 cache, the accumulator
                        stays in registers, and PQ streams 1-byte
                        codes per candidate
   vs naive:  sum_{j=1..768} (q[j]-x_i[j])^2   (768 sub-square-add; the
                        full 3 KB vector must be streamed from cache)
```

(The LUTs do *not* fit in registers: at `m = 96` x 256 float32 entries they are ~96 KB, while the entire x86 vector register file is ~2 KB. The win is that the table is cache-resident and each candidate touches only 1-byte codes.)

### Stack 2 — HNSW (+ optional PQ): the in-memory high-recall champion

HNSW (Hierarchical Navigable Small World, detailed in *Graph Indexes: HNSW from First Principles*) attacks the **skip-work** axis with a graph instead of a partition. It builds a multi-layer proximity graph; search does a **greedy `ef = 1` descent** through the upper layers (single best neighbor, no beam) to find a good entry point, then a **beam search of width `ef`** (the `efSearch` parameter) at layer 0 to do the final refinement.

```
 Layer 2:   o---------------o            (long hops, coarse; greedy ef=1)
            |               |
 Layer 1:   o----o-----o----o            (medium hops; greedy ef=1)
            |    |     |    |
 Layer 0:   o-o-o-o-o-o-o-o-o-o   (dense, all nodes; beam width = ef)
                 ^
              greedy descent toward q, then beam search at the base layer
```

By itself HNSW stores **full `float32` vectors** and computes **exact** distances on the few hundred nodes it visits. That's why it gets the best recall-vs-latency curve in memory — but also why it is **memory-hungry**: full vectors *plus* the graph's neighbor pointers per node (with up to `2*M` neighbors at the dense base layer).

**Memory accounting** for `N = 1,000,000`, `d = 768`, `M = 16`, neighbor IDs stored as 4-byte ints:
```
  vectors:  1e6 * 768 * 4 B                = 3.07 GB
  graph:    1e6 * (2*M = 32) * 4 B (IDs)   = 0.13 GB
            (layer 0 uses ~2*M neighbors and dominates;
             upper layers add little. 4 B = one 32-bit
             neighbor ID per link; some libs use 8-byte
             pointers, ~2x this.)
  -----------------------------------------------
  total ~ 3.2 GB   (dominated by the raw vectors)
```

The two-layer extension: store **PQ-compressed** vectors instead of float, so HNSW also rides the cheaper-comparisons axis (the graph navigates on approximate distances, then a small final rerank uses exact vectors). This is exactly the move that turns "great in-memory index" into "great index that also fits a tighter RAM budget" — and it is the bridge to DiskANN.

Hardware enters HNSW through stage 4: the inner loop is "compute `q.x` for each neighbor of the current node," which is a textbook SIMD dot-product kernel over contiguous `float32` (or a PQ-table scan if compressed). nanoRAG's whole performance thesis lives in this kernel.

### Stack 3 — DiskANN (Vamana on SSD): bigger-than-RAM at billion scale

DiskANN's question: what if even the *compressed* index is bigger than RAM, or you want full-precision-ish recall at a billion vectors on one machine? Its stack splits storage across the memory hierarchy (the deep version of *Hardware Sympathy*'s memory-pyramid lesson):

```
   RAM  (small, fast)             SSD (large, slow, ~100 us/random read)
  +----------------------+       +-----------------------------------+
  | PQ codes for ALL N   |       | full float vectors  +  graph      |
  | (e.g. 96 B * 1e9      |       | adjacency lists, laid out so each |
  |   = 96 GB)           |       | node's neighbors are one read     |
  +----------------------+       +-----------------------------------+
        ^  navigate the graph using cheap in-RAM PQ distances,
        |  only fetching a full vector from SSD when you must
```

Search uses **PQ distances in RAM** to *guide* the greedy graph walk (skip work + cheaper comparisons), and issues **a bounded, beam-width-limited number of SSD reads** for the most promising nodes to get exact vectors for reranking. In practice that's on the order of tens to a few hundred random reads per query (lower when caches hit). The Vamana graph is built with longer-range **"diversifying" edges**: rather than only linking each node to its nearest neighbors, Vamana deliberately keeps some edges to far-but-spread-out nodes (pruning redundant near-duplicate links), like express vs local subway stops, so the walk reaches the neighborhood of `q` in few hops — which directly minimizes the number of (expensive) random SSD reads.

The latency arithmetic falls right out: e.g. ~40 random reads x ~100 us ≈ 4 ms, which is why DiskANN query latency is milliseconds rather than the sub-ms of in-RAM HNSW. DiskANN is thus the stack where **all three ideas plus the storage hierarchy** are co-designed: PQ exists *specifically* to keep the navigator in RAM so the SSD only gets hit a bounded number of times per query.

### Decision guide: which stack do I reach for?

```
                         START: pick an ANN method
                                    |
                 Is N small (< ~100K) OR need a recall oracle?
                          |yes                       |no
                          v                          v
                  +---------------+      Does the index (vectors + graph,
                  | BRUTE FORCE   |      maybe PQ-compressed) FIT IN RAM?
                  | (SIMD scan)   |               |yes          |no
                  +---------------+               v             v
                                        Need top recall &   +--------------------+
                                        in-memory speed?    | DiskANN            |
                                          |yes     |no      | (graph on SSD +    |
                                          v        v        |  PQ codes in RAM)  |
                                   +----------+  +--------+  +--------------------+
                                   | HNSW     |  | IVF-PQ |
                                   | (+PQ if  |  | billion-scale under
                                   |  tight   |  | a RAM budget; tunable
                                   |  RAM)    |  | nprobe recall knob
                                   +----------+  +--------+
                                          |
                              High insert/update rate?
                                   |yes          |no
                                   v             v
                          HNSW supports        either is fine; HNSW often
                          incremental inserts  preferred for low latency
                          (no full rebuild);
                          IVF needs periodic
                          retrain of centroids
```

Read the leaves as rules of thumb:

- **N in the low thousands, or you need ground truth:** brute force. It's not a fallback — it's the *oracle* you measure everything else against (see nanoRAG's path below).
- **Millions, fits in RAM, want the best recall/latency knee, frequent inserts:** HNSW. Add PQ only when RAM gets tight.
- **Hundreds of millions to billions, must live under a fixed RAM budget, batch-ish updates OK:** IVF-PQ, with `nprobe` as your recall dial.
- **Billions, index exceeds RAM, single box, can pay SSD latency:** DiskANN.

### The master trade-off matrix

Axes that actually drive the decision, scored relative to each other (★ = poor, ★★★★★ = excellent). Numbers assume `N` around 1M–1B, `d = 768`.

| Method        | Recall (achievable) | Query latency        | Memory                          | Build time        | Update support                    | Scale ceiling (1 box) |
|---------------|---------------------|----------------------|---------------------------------|-------------------|-----------------------------------|-----------------------|
| **Brute force** | ★★★★★ (exact, 1.0)  | ★ (`O(N*d)`, slow)   | ★★★ (just the raw vectors)      | ★★★★★ (none)      | ★★★★★ (append a row)              | ★ (~1–10M practical)  |
| **HNSW**        | ★★★★★ (0.95–0.99+)  | ★★★★★ (sub-ms in RAM)| ★★ (vectors **+** `~2*M` links) | ★★ (slow, graph)  | ★★★★ (incremental insert; delete is awkward) | ★★★ (RAM-bound, ~10–100M) |
| **IVF-PQ**      | ★★★★ (0.85–0.95, tunable via `nprobe`) | ★★★★ (table-lookup scan) | ★★★★★ (PQ codes, ~32x smaller)  | ★★★ (k-means train) | ★★ (insert easy, centroids drift -> periodic retrain) | ★★★★★ (billions) |
| **DiskANN**     | ★★★★ (0.90–0.97, with rerank) | ★★★ (SSD reads dominate, ~ms) | ★★★★★ (only PQ codes in RAM)   | ★ (very slow, Vamana on disk) | ★★ (batch-oriented; updatable variants exist) | ★★★★★ (billions, > RAM) |

How to read it: there is **no free lunch**, only knobs. HNSW buys latency and recall by spending memory and build time. IVF-PQ buys scale and memory by spending some recall (recoverable with higher `nprobe` and a rerank). DiskANN buys bigger-than-RAM scale by spending query latency on SSD round-trips (those ~tens-to-hundreds of ~100 us reads add up to milliseconds). Brute force buys perfect recall and zero build cost by spending everything on query time. Every production system is just a chosen point on this surface — and the three ideas are the coordinates.

A note on IVF's "centroids drift" cell: as you insert vectors whose distribution differs from the original k-means sample, cells become unbalanced and some true neighbors land in cells you never probe, so recall sags until you re-run k-means. HNSW doesn't have this failure mode because an inserted node wires itself into the graph immediately, with no global model to go stale.

### nanoRAG's chosen path (and why)

nanoRAG is explicitly a *learning-by-building* engine, so the path is sequenced for pedagogy first, performance second — but the end state is genuinely fast:

1. **Brute force = the recall oracle (built first, kept forever).** A SIMD `float32` dot-product scan over all `N`. It's `O(N*d)` and we *embrace* that: it gives exact ground-truth `k`-NN for any query, which is the denominator in every recall number we report. You cannot honestly tune HNSW's `ef` or PQ's `m` without an oracle, so brute force is a permanent fixture, not a throwaway. (This is the "small N / need ground truth" leaf of the flowchart.)

2. **In-memory HNSW = the primary index.** We target the millions-of-vectors, fits-in-RAM, want-the-best-recall-knee regime — the HNSW leaf. Full `float32` vectors, exact distances during the graph walk, `M` and `ef` as the tuning dials. This gives sub-millisecond, high-recall search and supports incremental inserts, matching nanoRAG's interactive use case.

3. **Hand-tuned SIMD distance kernels = the hardware layer, applied to both.** The inner loop of *both* brute force and HNSW is "compute distance(`q`, `x_i`)." nanoRAG owns that kernel: AVX2/AVX-512 (or NEON) dot-product/L2 over contiguous, aligned, cache-blocked `float32`. This is where the "fastest RAG from scratch" claim is earned — the algorithm picks *which* comparisons to do; the kernel decides how fast each one runs.

4. **PQ = a later optimization, not the foundation.** Once the HNSW + brute-force + kernel baseline is correct and measured, PQ codes get layered onto the stored vectors to shrink memory and speed the graph's distance evaluations — the "HNSW + PQ if RAM is tight" branch. It is deliberately deferred so we never debug graph correctness and quantization error at the same time.

```
  nanoRAG stack, bottom to top:

   [4] PQ codes (LATER)        cheaper comparisons, memory shrink
   [3] HNSW graph (PRIMARY)    skip work: visit hundreds, not N
   [2] SIMD distance kernel    hardware: every distance, vectorized
   [1] Brute-force oracle      ground truth for recall, always on
```

What we are explicitly **not** building (yet): IVF coarse quantizers and DiskANN's SSD graph. Those win at the billion-scale and bigger-than-RAM regimes, which are out of scope for an in-memory, single-machine teaching engine. Knowing *why* we skip them — they trade latency/recall for a scale ceiling we don't need — is itself the payoff of this section.

### Common pitfalls & misconceptions

- **"Pick one method."** Real systems *stack* the three ideas; a "method" is a named combination, not a single trick. IVF-PQ is literally skip-work *and* cheaper-comparisons *and* SIMD glued together. Think in layers, not labels.
- **"PQ is an HNSW vs IVF thing."** PQ is orthogonal — it compresses *vectors* and can sit under HNSW, IVF, *or* DiskANN. Conflating "uses PQ" with "is IVF" misreads the design cube.
- **"The PQ table is built per cell / per candidate."** It's built **once per query** (from the residual `q - centroid` for each probed cell) and then reused across all ~480,000 candidates. The whole speed argument is that one table build amortizes over hundreds of thousands of cheap lookups — pay it per candidate and you've thrown the win away.
- **"PQ lookups happen in registers."** They don't: the LUTs (~96 KB in our example) live in L1/L2 cache; only the accumulator sits in a register. The 4-bit FastScan variant is what actually keeps the per-subspace table small enough to ride a SIMD register via `pshufb`.
- **"Approximate distances are good enough; skip the rerank."** PQ/IVF distances are *guides*, not verdicts. Production stacks almost always keep a small exact-distance rerank stage (stage 5) over the top candidates; dropping it silently costs several points of recall.
- **"HNSW is always best because it has the best recall/latency curve."** Only true while the full vectors fit in RAM. Cross the RAM boundary and HNSW's full-float storage becomes the bottleneck — that's the exact regime where IVF-PQ and DiskANN exist.
- **"Higher `nprobe` / bigger `ef` = strictly better."** They raise recall with *diminishing* returns and linearly rising latency. The whole point of the trade-off matrix is that you tune to a target recall, not to the maximum.
- **"Brute force is useless once you have an index."** Without it you have no ground truth, so every recall number you quote is unfalsifiable. It is the measuring stick that makes all the other optimizations trustworthy — which is exactly why nanoRAG keeps it forever.


> **🎯 Key takeaways**
> - A 'method' is a named corner of one design cube with three orthogonal axes — skip work (none -> IVF cells -> HNSW/Vamana graph), cheaper comparisons (float32 -> scalar int8 -> PQ codes + lookup tables), and hardware (SIMD/cache layout) — and real systems stack all three, never just one.
> - Every production ANN index is the same five-stage pipeline (route -> narrow -> cheap-rank -> fast-scan -> exact-rerank); tuning is choosing how aggressive each stage is, and dropping the exact rerank (stage 5) silently costs recall.
> - IVF-PQ correctness detail: it encodes RESIDUALS (x_i - centroid), so the asymmetric distance table is built from q's residual (q - cell centroid) per probed cell — but still ONCE per query and reused across all ~480,000 candidates, which is the entire amortization argument for PQ.
> - PQ speed is cache-and-shuffle, not registers: the LUTs (~96 KB at m=96) live in L1/L2 cache with only the accumulator in registers; modern FAISS gets clean SIMD via 4-bit PQ4/FastScan (in-register pshufb, 16/32 codes per instruction), whereas 8-bit ADC is gather-bound.
> - HNSW search is greedy ef=1 descent through upper layers to find an entry point, then a width-ef beam search only at layer 0; its memory is dominated by full float32 vectors plus ~2*M neighbor IDs at the dense base layer (~3.2 GB for 1M x 768d).
> - Pick by scale and RAM: brute force as the permanent recall oracle for small N / ground truth; HNSW for in-RAM millions and best recall-latency knee; IVF-PQ for billions under a RAM budget (nprobe = recall dial, centroids drift so retrain); DiskANN when the index exceeds RAM (PQ in RAM guides the walk, beam-bounded SSD reads -> ~40 x 100us ~= ms latency).
> - nanoRAG's deliberate stack, bottom to top: brute-force oracle -> hand-tuned SIMD distance kernel -> HNSW primary index -> PQ as a deferred optimization; IVF and DiskANN are intentionally skipped because their wins (billion-scale, bigger-than-RAM) are out of scope for an in-memory single-machine teaching engine.


---


## 9. Measuring "Fast": Benchmarking Methodology

"Fast" is not a property of your code. It is a *measurement* — and like any measurement, it is meaningless until you say exactly what you measured, on what data, under what conditions, against what baseline. A claim like "my index is 10x faster than FAISS" is, by itself, pure vibe. Faster at what recall? On warm or cold cache? One thread or sixteen? Counting I/O or not? Build time or query time? Each of those questions can flip the answer by an order of magnitude. This section gives you the vocabulary and the discipline to make claims that survive scrutiny — and the tooling to generate the one artifact that actually settles arguments: the **recall-vs-latency Pareto curve**.

We build on the brute-force ground truth from the **Brute-Force Search & Ground Truth** section: every recall number in this guide is measured against the exact top-k that brute force produces. We will also lean on ideas from **HNSW: Navigable Small-World Graphs** and **IVF: Inverted File Index** (the `ef` and `nprobe` knobs), and the cache/memory-layout reasoning from **SIMD & Memory Layout**.

### The two questions every benchmark must answer

There are exactly two things we care about, and they pull in opposite directions:

1. **How good are the answers?** — accuracy, measured as `recall@k`.
2. **How fast / how much?** — latency (per query) and throughput (queries per second, QPS).

An exact brute-force search has perfect recall but terrible latency. An ANN (approximate nearest neighbor) index gives up a little recall to win a lot of speed. The whole game is the *exchange rate* between the two. So we must measure both, together, never one in isolation.

### Latency is a distribution, not a number

Here is the single most important mental shift in performance work.

> **Analogy.** Imagine a coffee shop. The barista's *average* service time is 30 seconds. Sounds great. But one customer in twenty orders a 12-drink catering tray and ties up the counter for 4 minutes. If you report only the average, the queue looks fine. If you are the 20th customer in line, you are living in the *tail* — your wait is dominated by those rare slow orders, not the average one.

Latency behaves exactly like that. A single query's latency depends on cache state, branch prediction, where in the graph the search walks, OS scheduling jitter, and more. So a fixed query, run 100,000 times, produces a *distribution*. We summarize it with **percentiles**:

- **p50 (median):** half of requests are faster than this. The "typical" experience.
- **p95:** 95% are faster; 1 in 20 is slower. Where the tail starts to bite.
- **p99:** 1 in 100 is slower. The standard "this had better be fast" SLA line.
- **p99.9:** 1 in 1000. Matters enormously at scale (see below).

Why not the mean? Because latency distributions are **right-skewed with a long tail** — a few very slow requests drag the mean upward and hide the shape. The mean can sit *above* p50 and *below* p99 simultaneously, describing no real request well. Percentiles describe the actual experience of actual requests.

```
Latency histogram (1 request, 100k trials, ANN query)

count
  |
  |          ####
  |         ######
  |        ########                          p50 = 0.45 ms
  |        ########                          p95 = 0.92 ms
  |       ##########                         p99 = 1.7  ms
  |       ##########                         p99.9 = 6.1 ms   <-- the tail
  |      ############
  |      #############  #
  |     ###############  ##   #
  |    #################  ###  ##  #     #            #          #
  +----|----|----|----|----|----|----|----|----|----|----|----|------> latency (ms)
      0.3  0.5  0.7  0.9  1.1  1.3 ...           1.7        6.1
       ^p50      ^p95         ^p99                          ^p99.9
       |<-- bulk of mass -->|<------ long thin tail ------------>|
```

That thin tail way out at 6.1 ms looks negligible — 1 request in 1000. The next subsection shows why, under fan-out, it stops being negligible.

#### Why the tail matters: the tail-at-scale effect

This is the killer reason percentiles are not academic. In a real RAG system, one user request often **fans out** into many internal lookups: you might query several shards, or retrieve for multiple sub-questions, or rerank with several passes. Suppose a single user request triggers `f = 100` parallel index queries and must wait for **all** of them. The user's perceived latency is the *maximum* of those 100, not the average.

If each individual query independently has a 1% chance of exceeding p99, then the probability that *at least one* of 100 exceeds it is:

```
P(at least one slow) = 1 - (1 - 0.01)^100
                     = 1 - 0.99^100
                     = 1 - 0.366
                     = 0.634   (about 63%)
```

So **63% of user requests** touch the per-query p99 tail. Your "1-in-100 rare slowness" becomes the *common case* for users. This is Dean & Barroso's "tail at scale."

More precisely: because the user waits for the **max** of `f` independent component queries, the *median* user request lands at the per-component percentile `q` satisfying `q^f = 0.5`, i.e. `q = 0.5^(1/f)`.

```
fan-out f   percentile the MEDIAN user request experiences  (q = 0.5^(1/f))
   1        p50      (you just feel one query's median)
  10        ~p93.3
 100        ~p99.3
```

And the fraction of user requests that exceed *any* per-component percentile `p_q` (where the component has probability `1-q` of exceeding it) is `1 - q^f`. For the p99.99 component tail (`q = 0.9999`) at `f = 100`: `1 - 0.9999^100 ≈ 0.0099`, so your p99.99 per-query behavior shows up in ~1% of *user* requests. As fan-out grows, the typical user increasingly lives in what used to be the rare tail. That is why we measure p99.9 and beyond, and why optimizing the median while ignoring the tail can make a system that feels *slower* to users even as its average improves.

### Throughput vs latency, and the batching trade

**Latency** = time for one query, start to finish. **Throughput (QPS)** = queries served per second across the whole system. They are related but not the same, and you can trade one for the other.

The lever is **batching**. Process queries one at a time and each finishes as fast as possible (low latency), but you pay per-query fixed overhead (function calls, cache warm-up, kernel launch if on GPU) over and over. Batch 64 queries together and you amortize that overhead and reuse loaded data across the batch — throughput soars — but the first query in the batch now waits for the batch to fill and for all 64 to compute, so its latency rises.

> **Analogy.** A bus vs a taxi. A taxi (batch size 1) leaves immediately — lowest latency for you. A bus (batch size 64) waits to fill up and stops for everyone — higher latency per passenger, but vastly more passengers moved per hour (throughput). Neither is "better"; it depends on whether you are optimizing the rider's wait or the city's people-moved-per-hour.

```
   Latency vs Throughput as batch size grows
   (single machine, fixed hardware)
   Each point on the curve is a different batch size;
   moving up-and-right = bigger batches (more QPS, more latency per query).

QPS
  ^
  |                       o (bus: large batch)  throughput saturates (memory BW bound)
  |                    __/
  |               ___/
  |           __/
  |        _/
  |     _/
  |   _/
  |  o (taxi: batch=1 -> low QPS, low per-query latency)
  +--------------------------------------------------> per-query latency
     small batch                       large batch
```

A fair benchmark **states the batch size** and ideally reports the latency-vs-throughput curve, because "fastest" at batch 1 and "fastest" at batch 256 can be different implementations.

### Recall@k, defined precisely

Accuracy for top-k retrieval is **recall@k**: of the `k` true nearest neighbors, how many did the approximate search actually return?

```
recall@k = |approx_topk  ∩  true_topk| / k
```

where `true_topk` is the exact top-k from brute force (the **Brute-Force Search & Ground Truth** section), and `approx_topk` is what your ANN index returned for the same query. Both are sets of the `k` document ids. (Note: for a single query the denominator is `k`; some papers normalize by the number of true neighbors, but with brute-force ground truth there are always exactly `k`, so it is the same thing. To report a dataset number, average recall@k over all queries in your test set.)

#### Worked recall@10 example

Query `q`. Brute force gives the exact top-10 ids (the truth):

```
true_top10   = { 7, 42, 13, 99, 4, 88, 21, 56, 3, 70 }
```

Your ANN index, with some `ef`, returns:

```
approx_top10 = { 7, 42, 13, 99, 4, 88, 21, 56, 3, 1000 }
                                                      ^^^^
                            wrong: 1000 is a near-miss, true id 70 was missed
```

Intersection = the 9 ids they share `{7,42,13,99,4,88,21,56,3}`, so:

```
recall@10 = 9 / 10 = 0.90
```

90% recall. The index found 9 of the 10 true neighbors and substituted one wrong (but probably nearby) document. Whether 0.90 is "good enough" is a product decision — for RAG, the missed neighbor might or might not have contained the answer. We do not pick a magic threshold; we **plot the whole trade-off** and let the operating requirement choose the point.

### The central truth: there is no single "fastest"

Every ANN index has a knob that trades recall for speed:

- **HNSW:** `ef` (and `efSearch`) — the beam/candidate-list size during search. Bigger `ef` = explore more of the graph = higher recall, higher latency.
- **IVF:** `nprobe` — how many inverted lists (clusters) to scan. Bigger `nprobe` = more candidates checked = higher recall, higher latency.

Sweep that knob and you get a **curve**, not a point: the **recall-vs-latency Pareto frontier**. Each setting is one `(recall, latency)` point. The frontier is the set of points where you cannot improve recall without paying latency, and vice versa. *That curve is the index's true performance characterization.* A single number is a lie of omission.

```
   Recall-vs-Latency Pareto frontier
   (up and to the LEFT = better: more recall for less time)

recall@10
 1.00 |                                          o-----o  nanoRAG (sweep ef)
      |                                    o----/
 0.98 |                              o---/
      |                        o---/        x---------x  FAISS (sweep ef)
 0.96 |                   o--/         x---/
      |              o--/        x----/
 0.94 |          o-/       x----/
      |       o-/    x----/
 0.92 |    o-/  x---/
      |  o/ x--/
 0.90 | ox-/
      +----|----|----|----|----|----|----|----|----|----> latency (ms, log scale)
          0.2  0.3  0.5  0.7  1.0  1.5  2.0  3.0  5.0

   o = nanoRAG    x = FAISS
   "Better" = up and to the LEFT (more recall for less time).
```

**Reading the curve:** at any *vertical* slice (fixed latency) the higher curve wins; at any *horizontal* slice (fixed recall) the leftmost curve wins. In the sketch above, nanoRAG sits up-and-left of FAISS, so at, say, recall 0.96 it answers faster, and at a 1 ms budget it returns more of the true neighbors. *That* is a defensible "faster" claim — because it is anchored to a recall operating point.

#### Fairness = same recall operating point

The cardinal sin of ANN benchmarking is comparing two methods at **different recall**. Method A at recall 0.85 will trivially beat Method B at recall 0.99 on latency — because A is doing less work and answering a different (easier) question. To compare fairly:

1. Sweep each method's knob to produce its full curve.
2. Pick the recall the *application* requires (e.g., 0.95).
3. Compare latency **at that same recall** (interpolate between the two nearest swept points if needed).
4. Better still, **show both whole curves** so the reader sees behavior across the range, not just one cherry-picked point.

### Naive benchmark vs rigorous benchmark

| Axis | Naive ("vibe") benchmark | Rigorous benchmark |
|---|---|---|
| Latency reported | mean of a few runs | full distribution: p50 / p95 / p99 / p99.9 |
| Accuracy | "seems accurate" / ignored | recall@k vs brute-force ground truth |
| Comparison basis | "10x faster!" (any recall) | latency **at the same recall point**; full Pareto curve |
| Cache state | whatever happened to be loaded | explicit warm vs cold, stated |
| Warmup | first runs included | warmup runs **discarded** |
| Trials | 1-10 | 10k-1M, enough to estimate p99.9 |
| Threads | unstated | stated; single- and multi-thread reported separately |
| Build vs query time | conflated into one number | reported separately |
| I/O | accidentally included or excluded | explicitly stated and consistent |
| Clock | `time.h` / wall clock with overhead | `steady_clock`, measured around the hot region only |

### Benchmarking pitfalls (the things that silently lie to you)

- **Warm vs cold cache.** First query loads vectors from RAM into L2/L3; subsequent queries hit cache and run faster — often several-fold (commonly ~5-10x when "cold" means an L3/DRAM miss, and far more, 10x to 100x+, when "cold" means page faults or disk). Treat that range as illustrative, not a constant: the real gap depends on `N`, `d`, and whether the working set fits in L3. Reporting warm numbers as if they were typical inflates your result; production often hits cold paths. Decide which you are measuring and *say so*. (See **SIMD & Memory Layout** for why cache residency dominates.)
- **Skipping warmup.** The very first iterations pay for page faults, JIT/branch-predictor cold start, and frequency ramp-up (CPUs boost clocks under sustained load). Run a few thousand throwaway iterations, **discard them**, then measure.
- **Conflating build time with query time.** Building an HNSW graph over N=1,000,000 vectors can take minutes; a query takes microseconds. Lumping them lets a slow-to-build index masquerade as slow-to-query (or hides an absurd build cost behind fast queries). Report **build time** and **query latency** as separate line items.
- **Single- vs multi-thread.** One method may scale to 16 cores linearly while another contends on a shared structure. A single-thread win can become a multi-thread loss. Report both, and pin threads / disable turbo if you want reproducibility.
- **Dataset distribution effects.** Recall and latency depend heavily on the data: dimension `d`, `N`, intrinsic dimensionality, clustering, and whether queries are drawn from the same distribution as the database. A method tuned on uniform random vectors may collapse on real, clustered embeddings. Benchmark on data that looks like production (e.g., 768-dim sentence embeddings, ~3 KB/vector, N≈10^6).
- **Including/excluding I/O inconsistently.** If one run reads vectors from disk and the comparison run has them memory-mapped and resident, you are timing the disk, not the algorithm. Pick a policy and apply it to every contender.
- **Too few trials for tail estimates.** You cannot estimate p99.9 from 1,000 runs — that is one sample in the tail. p99.9 needs on the order of 10^5-10^6 trials to be stable.
- **Measuring the wrong region.** Wrap the timer around *only* the query, not setup, allocation, result printing, or the loop bookkeeping. Allocations inside the timed region are a classic accidental inclusion.

### How to time it in C++

Use `std::chrono::steady_clock` — it is monotonic (never jumps backward due to NTP adjustments, unlike `system_clock`) and on mainstream platforms (libstdc++, libc++, MSVC) ticks at nanosecond resolution, typically the same backing clock as `high_resolution_clock`. Collect **every** sample, sort, and read off percentiles; do not accumulate only a running mean. (We alias it as `SteadyClock` rather than `clock_t` because the C library already defines that name in `<ctime>`.)

```cpp
#include <chrono>
#include <vector>
#include <algorithm>

using SteadyClock = std::chrono::steady_clock;

// Force the compiler to treat `x` as observably used, so it cannot
// delete the work that produced it. (google/benchmark ships a portable
// benchmark::DoNotOptimize; this is a minimal stand-in.)
template <class T>
inline void do_not_optimize_away(T&& x) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "g"(x) : "memory");   // GCC/Clang
#else
    volatile auto sink = x;                    // MSVC fallback
    (void) sink;
#endif
}

std::vector<double> latencies_us;       // one entry per measured query
latencies_us.reserve(num_trials);

// --- warmup: run, but DO NOT record ---
for (int i = 0; i < warmup_iters; ++i)
    (void) index.search(queries[i % nq], k, ef);

// --- measured runs ---
for (int i = 0; i < num_trials; ++i) {
    const auto& q = queries[i % nq];
    auto t0 = SteadyClock::now();
    auto result = index.search(q, k, ef);     // <-- only this is timed
    auto t1 = SteadyClock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    latencies_us.push_back(us);
    do_not_optimize_away(result);             // keep the compiler honest
}

// --- percentiles: sort once, index in ---
std::sort(latencies_us.begin(), latencies_us.end());
auto pct = [&](double p) {
    // nearest-rank (lower-neighbor) convention: the static_cast floors,
    // so for non-integer ranks (e.g. p99.9 when n is not a multiple of 1000)
    // this picks the sample just BELOW the true percentile. Tools that
    // interpolate (e.g. numpy's default) may differ by one sample at the
    // tail -- fix the same convention on both sides of any comparison.
    size_t idx = static_cast<size_t>(p / 100.0 * (latencies_us.size() - 1));
    return latencies_us[idx];
};
// report pct(50), pct(95), pct(99), pct(99.9)  -- NOT the mean alone
```

Two correctness notes that bite everyone:

- **Dead-code elimination.** If you never use `result`, an optimizing compiler may delete the search entirely and you will time an empty loop. Consume the result — that is exactly what the `do_not_optimize_away` helper above is for (it is *your* helper, not a standard-library function; google/benchmark's `benchmark::DoNotOptimize` is the portable version).
- **Clock granularity vs per-call cost.** If one query is faster than your clock's resolution, time a *block* of `B` queries and divide by `B` — but be aware that block timing measures throughput-style behavior and hides per-query tail. For percentiles, prefer timing individual queries on operations that comfortably exceed clock granularity (ANN searches at µs-ms scale are fine with `steady_clock`).

### Benchmarking fairly against FAISS

FAISS is the standard baseline, so "faster than FAISS" must be earned honestly:

1. **Same data.** Identical database vectors, identical query set, identical `d`, `N`, and dtype. Build both indexes from the same file.
2. **Same ground truth.** Compute `true_topk` once with brute force; score both indexes' recall against it.
3. **Same recall point.** Sweep `ef` (HNSW) or `nprobe` (IVF) on both; compare latency where recall matches (e.g., 0.95), and publish both full curves.
4. **Same conditions.** Same thread count, same warm/cold policy, same I/O policy, same machine, turbo/throttle handled the same way. State all of it.
5. **Separate build and query** numbers for each.
6. **Same percentile.** Compare p50 to p50 and p99 to p99 — never your p50 against their mean.

If, under those rules, nanoRAG's curve sits up-and-left of FAISS's at the recall your application needs — *then* you have built something fast, and you can prove it.

### Common pitfalls & misconceptions

A one-line cheat-sheet recap (the detailed "things that silently lie to you" list above has the full version; here are the traps that bite hardest, plus the framing issue that subsumes most of them):

- **"My index is faster than FAISS."** Meaningless without a recall point. Speed at unknown (probably lower) recall is just a different, *easier* problem — you are not winning the same race. Always quote latency *at* a stated recall, or show the whole curve.
- **Reporting the mean latency.** Hides the tail and describes no real request; under fan-out the tail often *is* the user experience. Report p50/p95/p99/p99.9.
- **Trusting warm-cache numbers as typical, and estimating tails from too few trials.** Cold paths can be many-fold slower, and a thousand runs is one sample deep at p99.9 — pure noise. State warm vs cold; collect 10^5-10^6 trials for tail estimates.
- **Conflating build time and query time.** Report them separately — a fast query on a ten-minute-to-build index is a different trade-off.
- **Letting the compiler delete your benchmark.** Force a use of the result, and sanity-check that timed numbers are physically plausible (a 0.0 ns query is a bug, not a win).


> **🎯 Key takeaways**
> - "Fast" is a measurement, not a property: a speed claim is meaningless until you fix the recall operating point, cache state, thread count, I/O policy, and whether you mean build or query time.
> - Latency is a right-skewed distribution, not a number. Report p50/p95/p99/p99.9, not the mean — the mean hides the long tail and describes no real request.
> - Tail-at-scale: when one user request fans out to f component queries and waits for all of them, the MEDIAN user lands at per-component percentile q = 0.5^(1/f) (~p93 at f=10, ~p99.3 at f=100). The rare per-query tail becomes the common user experience, which is why p99.9+ matters.
> - recall@k = |approx_topk ∩ true_topk| / k, scored against brute-force ground truth and averaged over the query set. There is no single "fastest": sweep the knob (ef / nprobe) to get the recall-vs-latency Pareto curve, and compare methods only at the SAME recall.
> - Benchmark hygiene in C++: time only the hot region with std::chrono::steady_clock (monotonic), discard warmup runs, collect every sample and sort for percentiles, and force a use of the result so the optimizer cannot delete the work you are measuring.


---


## 10. The Landscape: Existing Systems and What Each Optimizes

Before you write a single line of nanoRAG, you need a map of the territory — not because you'll copy these systems, but because every design decision you make is implicitly a bet *against* the way one of them does it. The vector-search world is not a single ladder where one system is "best." It's a high-dimensional trade-off space, and each famous system is a person standing at one extreme corner of that space, yelling "over here!" Your job in this section is to learn where each one stands, *which axis it pushes to the limit*, and — crucially — to get an honest read on what "fastest RAG on earth" actually means before you put it on a résumé.

> *A note on cross-references:* throughout this section I point you at sibling sections by title (e.g. *Brute-Force Search and the SIMD Floor*). These are **companion sections of this same guide**, not external links — and some may not be written yet. When you see one, read it as "we go deep on this mechanic elsewhere in the guide," not as a missing file.

### The intuition: every system picks a corner of a 5-axis room

Picture a control panel with **five independent dials**. Each dial, turned up, gives you more of one good thing — but the panel is wired so that cranking one dial drains the budget you'd need to turn the others. The five dials are:

```
                         RECALL
                    (find the true neighbors?)
                            *
                           / \
                          /   \
          BUILD COST  *--------------*  QUERY SPEED
        (time/$ to build)  \   center  / (latency, throughput)
                            \   |     /
                             \  |    /
                              \ |   /
                               \|  /
                    MEMORY *----+----* SIMPLICITY
                 (RAM+disk      |     (how hard to
                  per vector)         run in prod)

   Each system = one SHAPE on this 5-spoke radar.
   These are 5 INDEPENDENT dials, NOT opposite ends of axes:
   e.g. recall and memory are separate spokes — you can have
   high recall AND low memory (ScaNN tries), or lose both.
```

The key warning the picture can't fully convey: **do not read trade-offs off the geometry as if two spokes pointing opposite ways were one axis.** Recall is not "the opposite of" memory; query speed is not "the opposite of" build cost. They are five separate knobs. The tension is in the *shared budget*, not in the layout.

A pure brute-force scan (compare `q` to every `x_i`) maxes out the recall and build-cost dials (perfect recall, zero build cost) and keeps memory low — at the price of hopelessly low query speed at scale. Every clever system gives back some recall, some memory, or some build time to buy query speed. There is **no free lunch**: this is the central truth of Approximate Nearest Neighbor (ANN) search. (See the sibling sections *Brute-Force Search and the SIMD Floor* and *The Recall-Latency-Memory Trade-off Triangle* for the mechanics; here we just place the players on the board.)

A concrete frame to keep in your head for the whole tour: **N = 1,000,000 documents, d = 768 dimensions, float32**. That's `768 * 4 = 3072` bytes ≈ **3 KB per vector**, so the raw matrix is ~**3 GB**. Brute force means `1,000,000 * 768 ≈ 7.7e8` multiply-adds *per query*. Back-of-envelope: at ~2–5 GFLOP/s of naive *scalar, single-threaded* throughput that's roughly **150–400 ms** of work — a few hundred milliseconds. But that's the naive floor: an AVX2/FMA SIMD scan over the same 7.7e8 multiply-adds runs closer to **10–30 ms** (and far less multi-threaded), which is exactly the gap the sibling section *Brute-Force Search and the SIMD Floor* exists to explore. Everyone below is trying to make that number disappear without lying too much about the answer.

### The two halves of a RAG system

RAG = **R**etrieval + **A**ugmented **G**eneration. Almost every system below optimizes the **retrieval** half (find the right `x_i` for query `q`). Only one famous system on this tour, **vLLM**, optimizes the **generation** half (turn the retrieved text + `q` into an answer with an LLM). nanoRAG lives in the retrieval half — but you must understand both, because in a real deployment the LLM's prefill dominates wall-clock time, and a 2 ms vs 0.5 ms retrieval win is invisible next to a 400 ms generation. Keep that humility; we return to it in the reality check.

```
   user query ─┐
               │   ┌──────────── RETRIEVAL ───────────┐   ┌─── GENERATION ───┐
               ├─> │ embed q -> ANN search over {x_i}  │-> │ stuff context +   │-> answer
               │   │  (FAISS, HNSWlib, ScaNN, DiskANN, │   │ q into LLM (vLLM) │
   docs {x_i} ─┘   │   Qdrant, Milvus, pgvector, ...)  │   └───────────────────┘
                   └───────────────────────────────────┘
                   ^^^^^^^^^^^^ nanoRAG plays HERE ^^^^^^^^^^^^
```

### The retrieval libraries and engines, one by one

I'll group them so the *why* of each is clear: first the **algorithm libraries** (you link them into your own program), then the **production engines** (servers you operate), then the **embedded/database** options, then the lone **generation** system.

#### Algorithm libraries — the raw engines

**FAISS (Meta / Facebook AI Research — C++ with Python bindings).**
Core idea: a *toolbox*, not a single algorithm. FAISS gives you composable index types: flat (brute force), **IVF** (*inverted file*), **PQ** (*product quantization*), and a high-quality **HNSW** graph.

*IVF* borrows its name from text search, where an "inverted file" maps each term to the list of documents containing it; here the same idea maps each cluster to the list of vectors that fell into it. The mechanic: run k-means to carve the space into `nlist` **Voronoi cells** — a Voronoi cell is just the territory of points closest to one k-means center, exactly like postal zones around post offices, where every address belongs to its nearest office. At query time you don't scan all cells; you scan only the few whose centers are nearest `q`. The knob that controls "how many cells" is **`nprobe`** — more cells probed = higher recall, slower query:

```
   2D sketch of IVF: 4 Voronoi cells (centers = *), query q
   ┌───────────┬───────────┐
   │  .  .   * │   .    *   │   nprobe=2: q probes its own cell
   │    . .    │  .   .     │   AND the next-nearest center's cell,
   ├──────────[q]───────────┤   scanning only those vectors, not all N
   │   *   .   │    .  *  . │
   │ .    .    │  .    .    │
   └───────────┴───────────┘
```

*PQ* shrinks each vector: chop the `d`-dim vector into `m` sub-vectors and replace each sub-vector with a one-byte **codebook id**. The codebook is a small table of 256 centroids learned by running k-means *within that sub-space*; each sub-vector is replaced by the id (0–255, exactly one byte) of its nearest centroid. So `m` sub-vectors → `m` bytes, shrinking 3 KB → ~`m` bytes:

```
   768-d vector, m=32 sub-quantizers:
   [ 24 dims | 24 dims | ... | 24 dims ]   (32 chunks of 24 dims)
       v          v               v
   [  id   |   id   | ... |   id  ]         (32 bytes; each id picks
      1B       1B            1B              1 of 256 sub-codebook centroids)
```

You mix these pieces: `IVF65536,PQ32` is a real, named FAISS factory recipe (`65536` = `nlist`, the number of IVF Voronoi cells; `32` = `m`, the number of PQ sub-quantizers, i.e. 32 bytes/vector). What it pushes: **the Pareto frontier itself.** FAISS is the gold standard precisely because it doesn't pick one corner — it lets *you* dial recall vs memory vs speed, with battle-tested, SIMD-and-GPU-tuned kernels underneath. When people say "we beat FAISS," they almost always mean "we beat one specific FAISS config on one workload." Beating *all* of FAISS is a research career.

> *Worked PQ number:* with `m = 32` sub-quantizers at 8 bits each, a 768-d vector becomes 32 bytes — a **96x** memory cut (3072 → 32 bytes), so your 3 GB dataset fits in ~32 MB plus codebooks. (Pick a coarser `m = 64` and you get 64 bytes/vec, a 48x cut to ~64 MB, with somewhat better recall — `m` is a knob.) Either way the price is paid in recall: you now compare *approximate* distances. We use `m = 32` consistently here to match the `IVF65536,PQ32` recipe above. See the sibling section *Product Quantization: Compressing Vectors Without Losing the Plot*.

**HNSWlib (Yury Malkov et al. — C++ header-only, the reference HNSW implementation).**
Core idea: one algorithm done extremely well — **Hierarchical Navigable Small World** graphs. Build a multi-layer proximity graph; search by **greedy single-best hops through the sparse upper layers to find a good entry point, then a beam search of width `ef` at the dense bottom layer** (layer 0). Parameters you'll memorize: `M` (target neighbors per node, ~16–48; the base layer allows up to ~`2M`, so ~32–96 edges there) and `ef` (beam width at layer 0; bigger = higher recall, slower). What it pushes: **query latency at high recall, in-RAM.** It is the thing to beat for *single-machine, in-memory, low-latency* search, and it's the most likely direct yardstick for nanoRAG. It is small, readable C++ — read its source. (Mechanics in the sibling section *HNSW: Navigating the Small World*.)

**ScaNN (Google — C++/Python).**
Core idea: **anisotropic vector quantization** — *anisotropic* just means *direction-dependent*. The insight: when you compress `x_i`, not all quantization error hurts equally. Because the dot product `q.x` is the **projection of `x` onto the direction of `q`**, only the part of the error that lies *along* `q` shifts that projection; error *perpendicular* to `q` barely moves it:

```
            x_true
              \
        err_∥  \  <- error ALONG q: directly shifts the projection
        (hurts) \    of x onto q, i.e. changes the dot product q.x
                 \
   q ────────────●─────────────>   (q direction = the ruler we measure on)
                /│
         err_⊥ / │  <- error PERPENDICULAR to q: x moves sideways but
       (cheap)/  │     its shadow on q (the dot product) barely changes
            x_quantized
```

ScaNN's loss function weights error anisotropically so the codebook spends its bits preserving the along-`q` component — the part that actually moves the inner-product ranking. What it pushes: **recall-per-byte at a given speed for maximum-inner-product search (MIPS)** — it squeezes more accuracy out of the same compression budget than plain PQ. It's the clever-math champion.

#### Billion-scale, disk-resident — when RAM runs out

At N = 1,000,000 you fit in RAM. At N = **1,000,000,000** the float32 matrix is ~3 **TB**; even at 32 bytes/vector (PQ) that's ~32 GB. Now memory *is* the binding constraint, and a new corner of the room lights up.

**DiskANN (Microsoft — C++).**
Core idea: keep a compressed copy of all vectors in RAM (for fast approximate ranking) but the *full-precision* vectors and the graph adjacency on **SSD**, structured so a single search touches only a few hundred random 4 KB reads. Its graph algorithm, **Vamana**, is a *single-layer* graph (unlike HNSW's layered hierarchy) deliberately built with long-range shortcut edges so greedy search reaches any target in few hops — and few hops means few SSD round-trips. What it pushes: **billion-scale on one box, minimizing RAM, accepting SSD-latency in the loop.**

**SPANN (Microsoft — C++).**
Core idea: a clustering/partition approach (a descendant of the IVF idea) tuned for SSD — keep the small set of cluster *centroids* in RAM, store each cluster's posting list on disk, and read only the few relevant lists. What it pushes: **billion-scale with very low memory and high recall**, by being smart about which on-disk partitions to fetch.

**LEANN (storage-minimal, recent research — typically C++/Python around an HNSW-style core).**
Core idea: the most radical trade on the **storage** axis. Most systems store the embedding vectors *and* an index. LEANN observes that storing all the `x_i` is the dominant cost, so it **prunes the graph heavily and recomputes embeddings on the fly** at query time — trading compute for a near-total elimination of stored vectors (reported single-digit-percent of the usual footprint). Be clear about what "recompute embeddings on the fly" costs: re-embedding a candidate means a **full forward pass through the embedding model** — microseconds-to-milliseconds of neural-net inference per candidate, *vastly* more than the nanoseconds of a single dot product. So LEANN only makes sense when storage, not query latency, is the hard constraint. What it pushes: **minimum storage, period**, by paying with extra computation per query. This is the corner where you'd put a vector index on a laptop or a phone.

#### Production engines — servers you operate

These wrap the algorithms above (often HNSW and/or IVF-PQ internally) and add the unglamorous-but-essential parts: persistence, filtering by metadata, sharding, replication, CRUD on live data, an API. The axis they push is **operability at scale**, not raw single-query speed.

**Qdrant (Rust).** Core idea: a focused, fast, single-purpose vector engine with first-class **payload filtering** (combine `q`-similarity with `WHERE category = 'x'` predicates) and quantization built in. Pushes: **production-grade speed + filtering in a memory-safe, easy-to-run package.** Rust gives it C-class performance without C-class footguns.

**Milvus (Go/C++, with a Knowhere core that wraps FAISS and other ANN libraries).** Core idea: a **distributed, cloud-native** vector database — separate compute/storage tiers, multiple index types, horizontal scale to tens of billions. Its vector-search execution engine (Knowhere) wraps FAISS, HNSWlib, and others rather than being pure FAISS. Pushes: **scale-out and operational elasticity** across a cluster.

**Weaviate (Go).** Core idea: a vector database with a **schema, GraphQL/REST API, and hybrid (vector + keyword) search** plus built-in module integrations for embedding models. Pushes: **developer ergonomics and hybrid retrieval** as a managed-feeling product.

**Vespa (C++ core, Java orchestration — Yahoo lineage).** Core idea: not "just" a vector store but a full **retrieval + ranking + serving** engine — it does ANN, traditional inverted-index text search, structured filtering, *and* runs ML ranking models over the candidates, all in one query. Pushes: **end-to-end serving of complex ranking pipelines at scale.** It's the heavyweight that does the whole funnel.

**txtai (Python).** Core idea: an all-in-one, embeddings-first toolkit that bundles indexing, retrieval, and LLM workflows for quick assembly. Pushes: **time-to-prototype and integration breadth**, not nanosecond performance.

#### The "vectors live inside my existing database" option

**pgvector (C extension for PostgreSQL).** Core idea: add a `vector` column type and ANN indexes (IVFFlat and HNSW) *inside Postgres*, so similarity search is just SQL alongside your transactional data — no separate service, joins and `WHERE` filters for free, one backup story. Pushes: **operational simplicity and consistency** — you trade peak ANN performance for not running another system. For a huge fraction of real apps this is the *right* engineering answer, which is a useful reality check on the value of raw speed.

#### The generation side

**vLLM (C++/CUDA + Python — UC Berkeley).** Core idea: **PagedAttention** — manage the LLM's attention KV-cache like an OS manages virtual memory, in fixed-size pages, so you stop wasting GPU RAM on fragmentation and reserved-but-unused slots. The result is dramatically higher batch sizes and **throughput**. Pushes: **generation throughput** (tokens/sec across many concurrent requests), the king of serving the *G* in RAG. nanoRAG won't reimplement this, but you should know that in production it's vLLM (or similar) sitting downstream of your retriever, and *its* latency usually dwarfs yours.

### The whole board on one table

| System | Language | Core technique | Optimizes-for (the axis it pushes) |
|---|---|---|---|
| **FAISS** | C++ (Py) | Toolbox: Flat / IVF / PQ / HNSW, GPU | The whole Pareto frontier — tunable recall/mem/speed; the gold standard |
| **HNSWlib** | C++ (header-only) | Reference HNSW graph | In-RAM query latency at high recall |
| **ScaNN** | C++/Py | Anisotropic (direction-dependent) quantization | Recall-per-byte for inner-product (MIPS) |
| **DiskANN** | C++ | Vamana single-layer graph + SSD-resident vectors | Billion-scale on one box, minimal RAM |
| **SPANN** | C++ | RAM centroids + on-disk posting lists | Billion-scale, low memory, high recall |
| **LEANN** | C++/Py | Prune index, recompute embeddings live | Minimum storage (compute-for-storage trade) |
| **Qdrant** | Rust | HNSW + payload filtering + quantization | Production speed + filtering, memory-safe |
| **Milvus** | Go/C++ | Distributed; Knowhere core (FAISS + others) | Cloud-scale, horizontal scale-out |
| **Weaviate** | Go | Vector DB + hybrid + schema/GraphQL | Developer ergonomics, hybrid search |
| **Vespa** | C++/Java | ANN + text + ML ranking + serving | End-to-end ranking pipelines at scale |
| **txtai** | Python | All-in-one embeddings/LLM workflows | Time-to-prototype, integration breadth |
| **pgvector** | C (Postgres) | `vector` type + IVFFlat/HNSW in SQL | Operational simplicity (no extra service) |
| **vLLM** | C++/CUDA (Py) | PagedAttention KV-cache mgmt | **Generation** throughput (tokens/sec) |

Read the table by columns and a pattern jumps out: **the heavy-performance cores are C/C++/Rust; the ergonomics/scale layers are Go/Java/Python wrapping a native core.** That's not an accident — it's exactly the boundary nanoRAG is built to live on the *fast* side of.

### Naive baseline vs the optimized landscape — the trade-off you're entering

To anchor where nanoRAG starts, here's the most honest contrast in the whole field: the brute-force scan you could write tonight vs. the production-grade ANN stack these systems represent.

| Axis | Naive brute-force (Flat) | Optimized ANN stack (FAISS/HNSW/IVF-PQ) |
|---|---|---|
| Query speed (N=1e6, d=768) | ~100–300 ms/query (naive scalar full scan; ~10–30 ms with SIMD) | ~0.1–2 ms/query (10²–10³× faster) |
| Recall@10 | 100% (exact) | ~90–99% (approximate; tunable via `ef`/`nprobe`) |
| Memory | ~3 GB raw (3 KB/vec) | ~32 MB–3 GB (PQ32 shrinks to ~32 B/vec) |
| Build cost | Zero (just store the matrix) | Minutes–hours (k-means, graph construction) |
| Complexity | Trivial (a `for` loop + dot product) | High (graph layers, quantizers, params to tune) |
| Updates (CRUD) | Trivial (append/delete a row) | Hard (graphs/clusters degrade; need rebuilds) |

nanoRAG begins at the left column and earns its way rightward — but *understanding every nanosecond*, which is the whole point.

### Honest reality check: where nanoRAG actually fits

Let me be the teacher who tells you the truth instead of the hype.

- **Beating FAISS on raw ANN, in general, is a multi-year research effort.** FAISS is a decade of PhDs, hand-tuned SIMD/GPU kernels, and every published trick. Its kernels are not "C++ you can casually out-code"; they are the reason the field has a gold standard. Treat it as the benchmark you *measure against*, not a thing you'll dethrone in a side project.

- **The realistic, valuable goal is to MATCH or approach the leaders on a *focused* workload** — say, in-memory, single-node, fixed `d`, read-heavy — *while understanding every nanosecond of why your numbers are what they are.* That mastery is the deliverable. Being able to say "on this workload I'm within 1.2× of HNSWlib's latency at equal recall, and here's the cache-miss profile that explains the gap" is a genuinely strong portfolio and interview piece. It signals you understand SIMD, memory hierarchy, ANN algorithms, and honest benchmarking — rare and hireable.

- **Pitching "literally the fastest RAG on earth" invites easy, instant takedowns.** Anyone can point a benchmark at a config you didn't optimize, a scale you didn't test, or a recall point you didn't hit, and the claim collapses. Worse, it signals you don't know how big the field is — the opposite of the impression you want. Claim *understanding* and *focused parity*, and let the measurements speak. (The sibling section *Benchmarking Honestly: Recall, Latency, and Lies* is where we make this rigorous.)

So nanoRAG's seat in the room: the **in-RAM, single-node, high-recall, low-latency** corner — HNSWlib's neighborhood — chasing it with from-scratch SIMD and a microscope on every cache line, not a press release.

### Common pitfalls & misconceptions

- **"There's one best vector system."** No — each one wins a *different* corner of the recall/latency/memory/build-cost/operability space. The right question is always "best *for which workload?*"
- **"A vector database and a vector search library are the same thing."** They're different layers. FAISS/HNSWlib are *algorithm engines* you link into code; Qdrant/Milvus/Weaviate/pgvector are *operated services* that wrap such engines and add persistence, filtering, sharding, and CRUD. nanoRAG is the former, not the latter.
- **"Faster retrieval makes my RAG app faster."** Usually not the bottleneck. In end-to-end RAG, the LLM's prefill/generation (vLLM's domain) typically dominates wall-clock time; shaving retrieval from 2 ms to 0.5 ms is invisible to the user. Optimize retrieval for *understanding and cost*, not because it's the user-facing latency.
- **"PQ/quantization is free compression."** It trades **recall** for **memory**: approximate distances change the ranking. A 96× memory cut that drops recall@10 from 99% to 80% may be a bad deal — measure both axes together, never one alone.
- **"Recall and memory are two ends of one axis."** They're independent dials. A system can spend cleverness (ScaNN's anisotropic quantization, for instance) to get *both* high recall *and* low memory; a bad design can lose both. Don't read the 5-axis picture as a set of see-saws.
- **"I'll beat FAISS."** You'll *match it on a narrow, well-defined workload while understanding why* — that's the achievable, impressive goal. Confusing benchmark parity on one config with "fastest on earth" is the classic rookie overclaim.
- **"Picking a system once is a permanent decision."** Indexes degrade as data churns (graphs and k-means clusters drift under heavy inserts/deletes), and the optimal choice shifts with N. The trade-off is dynamic, not a one-time pick.


> **🎯 Key takeaways**
> - Vector search is a 5-dial trade-off space (recall, query speed, build cost, memory, simplicity), and these are independent knobs sharing a budget — not opposite ends of axes. Each famous system maxes one or two dials: FAISS = the whole tunable Pareto frontier, HNSWlib = in-RAM low-latency at high recall, ScaNN = recall-per-byte for MIPS, DiskANN/SPANN = billion-scale on disk, LEANN = minimum storage by re-embedding live.
> - Anchor every estimate to one concrete frame: N=1M, d=768, float32 = 3 KB/vector = ~3 GB. Brute force is ~7.7e8 multiply-adds/query: ~150-400 ms naive scalar, but only ~10-30 ms once SIMD-vectorized — the SIMD floor is the real baseline, not the naive number.
> - Know the core mechanics by their knobs: IVF partitions into nlist Voronoi cells and probes nprobe of them; PQ chops a vector into m sub-vectors and stores each as a 1-byte codebook id (PQ32 = 32 bytes/vec = 96x cut); HNSW does greedy hops through upper layers then an ef-width beam search at layer 0 (M neighbors/node, ~2M at the base layer).
> - Libraries (FAISS, HNSWlib, ScaNN) are algorithm engines you link into code; engines (Qdrant, Milvus, Weaviate, Vespa, pgvector) are operated services wrapping those algorithms with persistence, filtering, sharding, and CRUD. Performance cores are C/C++/Rust; ergonomics/scale layers are Go/Java/Python over a native core — nanoRAG lives on the fast side of that boundary.
> - PQ/quantization is never free: it trades recall for memory by comparing approximate distances — always measure both axes together. ScaNN's anisotropic (direction-dependent) quantization preserves error along q because the dot product is x's projection onto q; only the along-q error shifts the ranking.
> - The honest goal for nanoRAG is NOT to beat FAISS (a multi-year research effort) but to MATCH or approach HNSWlib on a focused in-RAM single-node read-heavy workload while understanding every nanosecond — and in real RAG, LLM generation (vLLM's PagedAttention domain) dominates wall-clock time, so retrieval wins are often invisible to the user.


---


## 11. End-to-End: Hiding LLM Latency

You spent twelve sections making retrieval fast. HNSW gets your nearest neighbors in single-digit milliseconds; the product quantizer shrank a million vectors into L3/last-level cache; the mmap'd store hands you a document with zero copies. And then the user waits two seconds anyway, because the language model is still typing.

This is the section where we zoom all the way out and ask the only question that matters for *felt* speed: **where does the wall-clock time actually go, and how do we hide the part we can't shrink?** The honest answer reframes everything. In a typical RAG request, retrieval is a rounding error and generation is the whole bill. So the end-to-end game is not "make retrieval faster" — you already did that. It's "make the user *experience* less waiting than the clock says they're doing." Some of these techniques shrink real latency; others shrink only *perceived* latency; and one of them (the semantic cache) can make a request feel instant — at the cost of occasionally serving a stale or subtly wrong answer. We'll be precise about which is which, and what each one can quietly break.

### The master frame: Amdahl's Law

Before any trick, internalize one inequality. Amdahl's Law says the speedup you get from optimizing a part of a system is capped by how much of the total that part was in the first place.

Formally, if a fraction `p` of the total time is the part you're improving, and you speed *that part* up by a factor `s`, the new total time as a fraction of the old is:

```
T_new / T_old = (1 - p) + p / s
```

Plug in a real RAG request. Say total time is `T = 2010 ms`: `10 ms` retrieval, `2000 ms` generation. You're a hero and you make retrieval **10x faster** — `10 ms -> 1 ms`. Here `p = 10/2010 = 0.00498`, `s = 10`:

```
T_new / T_old = (1 - 0.00498) + 0.00498/10
              = 0.99502 + 0.000498
              = 0.99552

T_new = 0.99552 * 2010 ms = 2001 ms
```

You saved **9 ms out of 2010**. A 0.45% improvement. The user cannot perceive it; your benchmark barely can. The retrieval optimization was real and correct — and end-to-end, **invisible**, because it was hiding behind a bottleneck 200x its size.

Now flip it. Speed up *generation* by a modest 2x (`2000 -> 1000 ms`). Here `p = 2000/2010 = 0.995`, `s = 2`:

```
T_new = (0.005 + 0.995/2) * 2010 = (0.005 + 0.4975) * 2010 = 1010 ms
```

A 2x win on the *big* part nearly halves the whole request (`1010/2010 = 50.2%`) — and the unscaled `10 ms` of retrieval is exactly why it lands at 1010 and not 1005. **The lesson is permanent: always profile, find the term that dominates `T`, and aim there.** For RAG, that term is almost always the LLM. Cross-reference *Section 1: The Anatomy of a RAG Request* — that's where the 90%+ generation figure was first measured; this section is what you do about it.

```
Where the wall-clock goes (typical RAG request, ~2 seconds):

embed query  search (HNSW)  fetch docs        generate (LLM)
  [2ms]         [8ms]        [3ms]   ||==================================|| 2000ms
  └──────── 13ms total ───────┘                  ^
       (0.6% of the request)              this is the request

Optimizing the left side is Section 2-12. Optimizing/hiding the
right side is THIS section — and it's 99.4% of the clock.
```

### Streaming: attack perceived latency first (the cheapest win)

The single highest-leverage move costs almost nothing and shrinks zero real compute. **Stream the tokens.**

A non-streaming request makes the user stare at a spinner for the *entire* 2000 ms, then dumps 400 words at once. A streaming request shows the first word in ~200 ms (we'll see why **prefill** sets that number just below) and lets the rest flow in as the model produces them. Total generation time is *identical*. But the metric the user feels — **time-to-first-token (TTFT)** — drops 10x.

**Analogy.** Non-streaming is a waiter who takes your order, vanishes into the kitchen, and returns 20 minutes later with the whole meal. Streaming is a chef's counter: you watch each plate land the moment it's ready. The meal takes exactly as long; the *wait* feels like a tenth of it because the boredom is replaced with progress.

Two latency metrics now matter, and you must track them separately:

```
TTFT (time-to-first-token): request sent ──────▶ first token appears
TPOT (time-per-output-token): steady-state pace once tokens are flowing
total = TTFT + TPOT * (number_of_output_tokens - 1)
```

TTFT is dominated by **prefill** — the model reading your whole prompt (system instructions + retrieved chunks + query) before it can emit a single token. This is exactly why a fat retrieved context hurts twice: it costs retrieval bytes *and* it lengthens prefill, pushing TTFT up. Hold that thought — prefix caching attacks it directly.

In Claude's SDK, streaming is the default recommendation for any request with long input or output, precisely because it also dodges HTTP timeouts on large `max_tokens`. The Python shape:

```python
with client.messages.stream(
    model="claude-opus-4-8",
    max_tokens=1024,
    messages=[{"role": "user", "content": prompt}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)   # render each token the instant it arrives
    final = stream.get_final_message()     # full object after, for logging/usage
```

The `flush=True` matters — buffered output defeats the entire point. **Risk:** essentially none for UX, but your downstream consumers must handle partial output. If you post-process the answer (extract JSON, run a guardrail) you can't do it mid-stream — you either stream raw and validate at the end, or buffer and lose the TTFT win. Choose per use case.

### KV cache: the model's own short-term memory

To understand the next three optimizations, you need one mechanical fact about how transformers decode. When the model generates token N, its attention mechanism needs the **keys and values** (the `K` and `V` projections) of *every previous token* — all N-1 of them. Naively, generating a 400-token answer would recompute the K/V of the entire growing sequence on every step: step 1 recomputes 1 token, step 2 recomputes 2, ..., step N recomputes N — that's `1 + 2 + ... + N ≈ N²/2` token-computations. An O(N²) disaster.

The **KV cache** fixes this. After computing the K and V for a token, the model stores them. The next decode step reuses the stored K/V for all prior tokens and only computes K/V for the *one* new token — so each step does exactly 1 token of K/V work and the total drops to O(N).

**Analogy.** Imagine summarizing a book one sentence at a time, where each new sentence must account for everything before it. Without a KV cache, you re-read the entire book from page one before writing each sentence. With it, you keep running notes (the cached K/V) and only read the *newest* page. The notes are the cache.

```
Decode step t:  compute K_t, V_t for the new token only
                ┌──────────────── KV cache (frozen) ───────────────┐  new
   tokens:      [ t0  t1  t2  t3  ...  t_{N-1} ]                       [ t_N ]
   K/V:         [ K0  K1  K2  K3  ...  K_{N-1} ] + just-computed ───▶  [ K_N ]
                 └── reused, never recomputed ──┘
```

This is mostly a serving-side concern — when you call a hosted model you get the KV cache for free *within a single generation*. It matters to you for two reasons. First, it's why TPOT stays *nearly* flat (it still creeps up slowly as the cached context grows — each new token's attention still has to scan a longer K/V) instead of exploding — without the cache, late tokens would crawl. Second, it sets up the question: the KV cache is rebuilt from scratch on *every* request. Can we keep it across requests? That's prompt caching.

### Prefix / prompt caching: stop re-reading the same context

Here is the RAG-specific gold. In RAG your prompt is `[stable system prompt] + [retrieved context] + [user question]`. Across many requests, the system prompt is byte-identical, and often the *retrieved context repeats* (same hot documents, same FAQ chunk, same fixed instruction block). Prefill re-reads all of it every single time — that's TTFT and money burned re-processing tokens you already processed.

**Prefix caching** stores the result of prefilling a prompt prefix so a later request with the *same prefix* skips that work. The cache key is the exact bytes of the prompt up to a marked breakpoint.

**The one invariant that governs everything: caching is a prefix match. Any byte change anywhere in the prefix invalidates everything after it.** The render order is `tools -> system -> messages`, so stable content must physically come *first* and volatile content (the user's varying question, timestamps, request IDs) must come *last*.

**Analogy.** Prefix caching is a chef who preps a mother sauce once at the start of service and ladles from it all night. Every dish that starts from that sauce is faster. But if you change one ingredient at the *base* of the sauce, the whole batch is ruined and must be remade — that's why a stray `datetime.now()` at the top of your prompt silently destroys the cache.

The economics, with concrete Claude numbers: a cache **read** costs ~0.1x the base input price; a cache **write** costs ~1.25x (5-minute TTL) or ~2x (1-hour TTL). Break-even at the 5-minute TTL is just **two requests**: `1.25x` (write) `+ 0.1x` (one read) `= 1.35x` versus `2x` for two uncached reads. At the 1-hour TTL the write costs `2x`, so you need ~**three** requests to break even (`2x` write `+ 0.2x` for two reads `= 2.2x` versus `3x` uncached) — the longer TTL trades a higher write cost for surviving idle gaps. For a hot RAG context served thousands of times, you pay the 1.25x write once and read at 0.1x forever after — up to ~90% cheaper on the cached span, and far lower TTFT because prefill on that span is skipped.

```python
response = client.messages.create(
    model="claude-opus-4-8",
    max_tokens=1024,
    system=[
        {"type": "text", "text": STABLE_SYSTEM_PROMPT},
        {"type": "text", "text": retrieved_context,          # the hot chunk(s)
         "cache_control": {"type": "ephemeral"}},            # breakpoint HERE
    ],
    messages=[{"role": "user", "content": user_question}],   # volatile → after the breakpoint
)
# verify it worked:
print(response.usage.cache_read_input_tokens)   # >0 means a hit; 0 across repeats = a silent invalidator
```

**Risks and gotchas, in priority order:**
- **Silent invalidation.** A timestamp, a `uuid4()`, a `json.dumps()` without `sort_keys=True`, or per-user IDs anywhere in the prefix mean every request has a unique prefix and *nothing ever caches*. Symptom: `cache_read_input_tokens` is stuck at 0. Audit by diffing the rendered prompt bytes between two requests.
- **Minimum cacheable prefix.** Shorter than ~1024–4096 tokens (model-dependent; 4096 on Opus 4.8) and it silently won't cache — no error, just `cache_creation_input_tokens: 0`.
- **TTL gaps.** The default cache is 5 minutes. For bursty traffic with idle gaps, either pre-warm or use the 1-hour TTL (which needs ~3 reads to pay off its 2x write).
- **Pre-warming.** To eliminate the *first*-request cache-miss penalty, fire a `max_tokens: 0` request at startup — it runs prefill, writes the cache at your breakpoint, and returns immediately. Worth it only when first-request latency is user-visible and there's a quiet moment before traffic.

This is the optimization that connects retrieval to generation: if your reranker surfaces the *same* top chunks for similar queries, those chunks live in cache, and the TTFT bill nearly vanishes.

### Speculative decoding: two models, one verification pass

The fundamental speed limit of generation is that it's **sequential** — each token depends on the one before it, so a big model decodes strictly one token at a time. Speculative decoding cheats this with a clever bet.

First, the hardware fact that makes it work: when a big model generates one token, the GPU's time goes almost entirely into reading the model's weights out of memory — billions of numbers streamed from HBM once per token. The actual arithmetic is comparatively free. Decoding at batch size 1 is **memory-bandwidth-bound**, not compute-bound. So once you've paid to stream the weights, pushing 1 token or 4 tokens through them costs nearly the same wall-clock time. (Like driving to the warehouse: the trip dominates; whether you grab 1 box or 4 while you're there barely matters.)

That fact is the whole lever. A small, fast **draft model** proposes the next *k* tokens (say 4) cheaply. Then the big **target model** verifies all k in a *single* forward pass — and because the expensive part (loading those huge weights through memory) happens once for the whole batch, verifying k tokens in parallel costs the big model roughly the same as generating *one*. The target accepts the longest correct prefix of the draft and corrects the first token it would have produced differently. If the draft was right about 3 of 4, you produced ~3 tokens for the price of one big-model step.

**Analogy.** A junior writer drafts a paragraph fast; a senior editor reads the whole paragraph in one pass and accepts everything up to the first mistake. If the junior is usually right, the pair produces text far faster than the editor writing alone — and crucially, the *output is identical* to what the editor would have written, because the editor verifies every token.

```
draft model (cheap):   proposes  ["the", "cat", "sat", "on"]
                                     │     │     │     │
target model (1 pass): verifies   ✓     ✓     ✓     ✗  (resampled to "upon")
                                                       └─ accept "the cat sat",
                                                          replace token 4 with "upon"
result: 3 tokens accepted + 1 resampled = 4 tokens, ~1 big-model step
```

The ✓/✗ above is a simplification — the real acceptance test is probabilistic, not a hard correctness check, and that's exactly what makes the technique lossless. **The risk is subtle but important: speculative decoding does *not* change the output distribution.** Properly implemented, it uses a **rejection-sampling acceptance rule**: each drafted token is accepted with probability `min(1, p_target / p_draft)`, and on a rejection the token is resampled from a corrected distribution. The math works out so the final token stream is sampled from *exactly* the target model's distribution — as if the draft had never existed. It's a pure latency optimization, no quality cost. The *only* downside is wasted draft compute when acceptance is low (a poorly matched draft model can even be net-negative). Like KV caching, this is a serving-side lever — you rarely implement it yourself for a hosted API, but you should know it exists, know it's lossless, and know it's why some providers' TPOT is faster than the raw model size suggests.

### Semantic caching: the barista who knows your usual

Now the technique that can make RAG feel *instant* — and the one most able to hurt you. The master analogy: **a semantic cache is a barista who memorizes the regulars' usual orders.** A new customer asks for "a medium oat latte, extra hot"; the barista makes it and remembers. Tomorrow a *different* regular walks up and the barista, recognizing the pattern, starts the same drink before they finish speaking. Fast and delightful — *until* the barista mishears "decaf" as "regular" and hands a caffeinated drink to someone who can't have it. That mishearing is the entire risk model of semantic caching.

Mechanically: instead of keying the cache on the *exact* query string (an exact-match cache, which almost never hits for natural language), you key it on the query's **embedding**. On a new query `q`, you embed it, search the cache for the nearest cached query embedding `c_i`, and if the cosine similarity exceeds a threshold, you return the *stored final answer* — skipping retrieval **and** generation entirely.

```
        normal RAG path                    semantic-cache HIT path
  embed → search → fetch → GENERATE       embed → cache lookup → return stored answer
  [2]     [8]      [3]     [2000ms]        [2]     [3ms]          [instant]
  └────────── ~2013 ms ──────────┘        └────── ~5 ms ──────┘
```

This is where everything in this guide converges: the cache lookup is *itself* a vector search (cross-reference *Section 4: Similarity Metrics* for cosine, and *Section 7: HNSW* for the index). You're reusing your own nearest-neighbor machinery to short-circuit the LLM.

The decision rule:

```
cos(q, c_i) = (q . c_i) / (||q|| * ||c_i||)

if  max_i cos(q, c_i) >= tau:   return cached_answer[argmax_i]   # HIT
else:                           run full RAG, then store (q, answer)  # MISS
```

Cosine similarity runs from -1 (opposite direction) to 1 (identical direction); for normalized text embeddings you'll typically see related queries land around 0.7–1.0, so a threshold like `tau = 0.93` means "point in nearly the same direction."

**The threshold `tau` is the whole ballgame, and it's a brutal trade-off:**

```
  tau too LOW (e.g. 0.80)         tau too HIGH (e.g. 0.99)
  ──────────────────────         ───────────────────────
  many hits → fast & cheap       few hits → little benefit
  BUT: "What's our refund        BUT: "How do I reset my
  window?" matches "What's        password?" misses "How
  our return window?" —          can I reset my password?"
  WRONG answer served.           — a paraphrase you wanted
  This is the mishearing.        to catch slips through.
```

A near-miss is the dangerous case: `cos(q, c_i) = 0.93` between *"Does the Pro plan include SSO?"* and *"Does the Free plan include SSO?"* — semantically close, factually opposite. Serve the cached answer and you've confidently told a Free user they have SSO. **Embedding similarity is not semantic equivalence**, and the gap between them is exactly where stale or subtly-wrong answers live.

Mitigations you must build in:
- **Tune `tau` on labeled query pairs**, not by vibes. Measure hit rate against false-hit rate; pick the knee of that curve for your tolerance.
- **Eviction and TTL.** Cached answers go stale when the *underlying documents change*. If your refund policy updates, every cached "refund window" answer is now wrong. Use a TTL, and invalidate cache entries whose source documents were re-indexed. An LRU bound caps memory; a TTL caps staleness.
- **Scope the key.** Bake tenant/user/locale/permission context into the cache namespace — never serve user A's answer to user B if answers can be personalized or access-controlled.
- **Don't cache what mustn't be stale.** Prices, inventory, "current status" — exclude these query classes entirely.

Semantic caching is the most powerful end-to-end win (a hit collapses 2000 ms to ~5 ms) and the most dangerous. Treat it like a barista you trust with the regulars but double-check on anything that matters.

### The reranking trade-off: relevance now costs latency

A cross-encoder reranker (cross-reference *Section 11: Reranking*) reads each `(query, candidate)` pair *jointly* and scores relevance far more accurately than the bi-encoder embeddings that produced your candidates. The cost: it's another model in the critical path, adding tens to hundreds of milliseconds *before* generation can even start. By Amdahl's Law, against a 2000 ms generation that added latency is often negligible — but it competes for the *TTFT* budget, the one number the user feels most. The trade is usually worth it (better chunks → better answer → fewer follow-up turns → less total LLM time), but measure it; don't add a reranker reflexively to a latency-sensitive path.

### Shrinking the context: less prompt, lower TTFT, lower cost

Every token of retrieved context is a token the model must prefill before the first output token appears. Sending the top 20 chunks "to be safe" inflates TTFT, inflates cost, and can *degrade* answers (the model drowns in marginally-relevant text). Rerank, then **send only the chunks you need** — often the top 3–5. This is a rare optimization that improves latency, cost, *and* quality simultaneously. Pair it with prefix caching: stable, frequently-reused chunks sit in cache; the variable tail stays small.

### Retrieval-side end-to-end wins

Even though retrieval is a small slice, a few structural choices keep that slice from becoming an *accidental* bottleneck:

- **Overlap embed / search / fetch.** Don't run them as a strict serial chain when you can pipeline. Kick off document fetches as soon as IDs come back from the search rather than waiting for the whole result set, and overlap independent work.
- **Async I/O.** Network calls (embedding API, vector DB, document store) are I/O-bound. Issue them concurrently — an `async` client lets one request's I/O wait overlap another's compute. The Python SDK ships an async client and an aiohttp backend exactly for high-concurrency fan-out.
- **mmap'd document store for zero-copy fetch.** Memory-map the document store so fetching a chunk is a page-fault, not a `read()` + buffer copy. The OS page cache keeps hot documents resident; you hand the LLM-context builder a pointer into mapped memory with no serialization round-trip. This is the forward-reference to *Section 12: The Document Store* — where the mmap layout is built in full.

### Putting it together: a request timeline

```
WITHOUT streaming or semantic cache (cold):
 |embed|search|fetch|████████████ generate (prefill + decode) ████████████|
 0ms                                                                    2013ms
 user sees: spinner ............................................. ANSWER
 perceived wait: 2013 ms

WITH streaming + prefix cache (warm context, cache hit on prefill):
 |embed|search|fetch|prefill(cached, cheap)|first token|░decode streaming░|
 0ms                  ~180ms TTFT ──────────┘                          ~1400ms
 user sees: spinner..|token token token token token token...........ANSWER
 perceived wait: ~180 ms to first word, then continuous progress

WITH semantic cache HIT (the barista knew the order):
 |embed|cache lookup|return stored answer|
 0ms      ~5ms        ANSWER (instant)
 perceived wait: feels instant — no generation at all
```

### Trade-off table: latency-hiding techniques

| Technique | Latency it cuts | Real or perceived | Quality risk | Build cost | When it shines |
|---|---|---|---|---|---|
| **Streaming** | TTFT (felt wait) | Perceived only | None (must handle partials) | Trivial | Always; any interactive UI |
| **KV cache** | TPOT (intra-request) | Real | None (lossless) | Free (serving-side) | Every generation, automatically |
| **Prefix/prompt caching** | TTFT + prefill cost | Real | None if prefix is truly stable | Low (place breakpoint) | Repeated system prompt / hot context |
| **Speculative decoding** | TPOT | Real | None (lossless if done right) | High (serving-side) | High draft-acceptance workloads |
| **Semantic caching** | *Entire* request | Real (skips everything) | **High** — stale / near-miss answers | Medium (threshold + eviction) | Repetitive queries, tolerant domain |
| **Reranking** | *Adds* latency | — (net win via quality) | Improves quality | Medium | Relevance-critical, latency-tolerant |
| **Shrinking context** | TTFT + cost | Real | Improves quality | Low | Over-stuffed prompts |
| **Async/overlap/mmap** | Retrieval slice | Real | None | Medium | High-concurrency / large doc store |

### The closing discipline

Every technique here is an instance of the same Amdahl-shaped reasoning. Streaming and semantic caching attack the dominant term — generation — directly (one by hiding it, one by skipping it). KV cache, speculative decoding, and prefix caching shrink the real cost of generation. Reranking and context-shrinking trade against the TTFT budget for quality. Async/mmap keep the small retrieval slice from regressing. **Optimize the term that dominates `T`, measure TTFT and TPOT separately, and never let a beautiful 9 ms retrieval win blind you to the 2000 ms one sitting right next to it.**

### Common pitfalls & misconceptions

- **"We made retrieval 10x faster, so the app is faster."** Not if retrieval was 0.6% of the clock. Amdahl's Law caps your end-to-end gain at the size of the slice you optimized. Profile first; aim at generation.
- **Confusing real latency with perceived latency.** Streaming cuts *zero* compute — total generation time is unchanged. It moves the felt wait from 2000 ms to ~200 ms (TTFT) and is the cheapest win you'll ever ship. Track TTFT and TPOT as separate metrics; a single "latency" number hides the lever that matters.
- **Silent prefix-cache invalidation.** A `datetime.now()`, a UUID, an unsorted `json.dumps()`, or a per-user ID anywhere in the cached prefix means every request is unique and *nothing caches* — `cache_read_input_tokens` stays at 0 with no error. Stable bytes first, volatile bytes last, always.
- **Trusting the semantic cache threshold blindly.** Embedding similarity is *not* semantic equivalence. `cos = 0.93` can sit between "Pro plan" and "Free plan" — opposite facts, near-identical vectors. A near-miss serves a confidently wrong answer. Tune `tau` on labeled pairs and exclude query classes that must never be stale.
- **Forgetting cache eviction/invalidation.** A cached answer is only correct until its source documents change. Without a TTL and re-index-triggered invalidation, your semantic cache becomes a museum of yesterday's policies.
- **Assuming speculative decoding trades quality for speed.** Done with the correct rejection-sampling acceptance rule, it's mathematically identical to plain decoding — pure latency, no quality cost. Its only failure mode is wasted draft compute when acceptance is low, not wrong tokens.


> **🎯 Key takeaways**
> - Amdahl's Law is the spine: end-to-end speedup is capped by the size of the slice you optimize, and in RAG generation is ~99.4% of the clock while retrieval is ~0.6% — so a 10x retrieval win saves 9 ms of 2010 (invisible) while a mere 2x generation win nearly halves the request (2010 ms -> 1010 ms).
> - Separate real from perceived latency and track TTFT and TPOT independently. Streaming cuts zero compute but drops felt wait from ~2000 ms to ~200 ms (TTFT, set by prefill); KV cache and speculative decoding shrink real per-token cost; prefix caching cuts real prefill cost.
> - KV caching turns O(N²) decode (1+2+...+N token-recomputations) into O(N) by storing each token's K/V once; TPOT stays nearly flat, creeping up only slowly as attention scans a growing cache.
> - Speculative decoding is lossless because decode is memory-bandwidth-bound (loading weights dominates, so verifying k tokens costs ~one step) and the rejection-sampling rule (accept with prob min(1, p_target/p_draft), resample on reject) reproduces the target model's exact distribution.
> - Prefix caching is a strict prefix match (render order tools -> system -> messages): stable bytes first, volatile last. On Claude, reads ~0.1x, writes 1.25x (5-min, break-even ~2 requests) or 2x (1-hour, break-even ~3 requests); minimum cacheable prefix is 4096 tokens on Opus 4.8; verify with cache_read_input_tokens.
> - Semantic caching can collapse 2000 ms to ~5 ms by keying on the query embedding and returning a stored answer above a cosine threshold tau (cosine runs -1 to 1; related queries ~0.7-1.0) — but it's the most dangerous lever: a near-miss like 0.93 between 'Pro plan' and 'Free plan' serves a confidently wrong answer, so tune tau on labeled pairs, add TTL + re-index invalidation, scope the key, and exclude never-stale query classes.


---


## 12. The Build Plan: C++ Roadmap and Memory Layout

Every section before this one handed you a *theory*: how distances rank neighbors (Sec 4), why SIMD shreds a naive dot-product loop (Sec 7), how a navigable graph beats linear scan (Sec 5), how product quantization squeezes vectors to a fraction of their size (Sec 6). This section is the *engineering bridge*. We turn six theories into six `.cpp` files, decide what to write by hand versus what to scaffold, and — most importantly — lock down the **in-memory data layout** that makes the whole thing fast. Because here is the uncomfortable truth nobody tells beginners:

> Your algorithm is rarely the bottleneck. Your **memory layout** is.

A textbook-perfect HNSW search that pointer-chases through heap-allocated node objects will lose to a "dumber" brute-force scan over a tight, contiguous array. The CPU doesn't run your pseudocode; it runs cache lines. So before we write a single search loop, we design how bytes sit in RAM.

### The mental model: a kitchen, not a cookbook

Think of building nanoRAG like opening a restaurant kitchen.

- The **recipes** (algorithms) are the interesting intellectual work — that's the dot product, the HNSW greedy walk, the PQ codebook lookup. You write these *by hand*, because that's where speed and correctness live, and where you actually learn.
- The **kitchen layout** (data structures) decides whether a line cook takes two steps or twenty to plate a dish. Ingredients on one counter, in order, beats ingredients scattered across the building. This is your memory layout.
- The **fixtures** (build files, timers, CLI glue) you buy off the shelf. Nobody hand-forges a stovetop. That's CMake, `std::chrono`, argument parsing — scaffolding. Write it once, copy it forever.

A beginner spends 80% of their energy hand-crafting fixtures and 20% on recipes. We will do the opposite.

### The six files, each teaching exactly one idea

Each file is *runnable on its own* and isolates one concept. You can stop after any of them and have something that works. This staging is deliberate — it gives you a correctness oracle at step 1 that you reuse to validate every later, trickier file.

```
Step  File                Teaches                          Validates against
----  ------------------  -------------------------------  -----------------------
 1    brute_force.cpp     exact kNN = the ground truth     (it IS the oracle)
 2    simd_kernels.cpp    AVX2/AVX-512 dot product         brute_force result == SIMD result
 3    hnsw.cpp            approximate graph search         recall@k vs brute_force
 4    pq.cpp              vector compression               recall vs brute_force, size vs raw
 5    benchmark/          recall@k + latency p50/p95/p99   numbers vs FAISS
 6    rag_loop.cpp        embeddings in, generation out    end-to-end answer quality
```

Why this order? **Step 1 is the oracle.** Brute force is slow but *exact* — for a query `q`, it computes the true top-`k` by checking all `N` vectors. Every approximate method afterward (HNSW, PQ) is measured by how often its answer matches brute force's answer. That metric is `recall@k`: of the `k` true neighbors, how many did we find? You cannot debug an approximate index without an exact reference. Build the reference first.

Steps 2 onward each layer one optimization and re-prove correctness against step 1. By step 5 you have a benchmark harness comparing you to FAISS (the industry-standard library — see **Benchmarking: Recall, Latency, and Beating FAISS**). Step 6 bolts on real embeddings and an LLM to close the RAG loop (see **What RAG Is and Why Retrieval Is the Bottleneck** and **From Retrieved Chunks to Generated Answers**).

### The repo layout

```
nanoRAG/
├── CMakeLists.txt            # build orchestration (scaffolding)
├── README.md
├── data/
│   ├── vectors.fvecs         # N x d float vectors (dataset)
│   ├── queries.fvecs         # query set for benchmarking
│   ├── groundtruth.ivecs     # precomputed exact top-k (from brute_force)
│   └── docs.bin              # raw document text, length-prefixed records
├── include/
│   └── nanorag/
│       ├── vectorset.hpp     # the flat float array + id array (THE core layout)
│       ├── distance.hpp      # dot/L2 interfaces; scalar + SIMD dispatch
│       ├── hnsw.hpp          # CSR graph index declaration
│       ├── pq.hpp            # product quantizer declaration
│       └── docstore.hpp      # mmap'd document store
├── src/
│   ├── brute_force.cpp       # STEP 1 — exact baseline + oracle
│   ├── simd_kernels.cpp      # STEP 2 — AVX2 then AVX-512 kernels + microbench
│   ├── distance.cpp          # scalar + SIMD dispatch behind distance.hpp
│   ├── hnsw.cpp              # STEP 3 — graph build + search
│   ├── pq.cpp                # STEP 4 — codebook train + asymmetric distance
│   ├── docstore.cpp          # STEP 6 — mmap glue (scaffolding-ish)
│   └── rag_loop.cpp          # STEP 6 — embed → retrieve → generate
├── bench/
│   ├── harness.cpp           # STEP 5 — recall@k + latency percentiles
│   └── compare_faiss.py      # STEP 5 — same dataset through FAISS
└── tests/
    └── test_recall.cpp       # asserts recall floors so refactors can't silently rot
```

### The data structures (this is the section that matters most)

Three structures carry the whole engine. Get these right and the algorithms almost write themselves; get them wrong and no amount of `-O3` saves you.

#### 1. Vectors: one flat, aligned `float` array of `N*d`

The naive instinct is `std::vector<std::vector<float>>` — a vector of vectors, one per document. It's intuitive and *catastrophic for cache locality*. Each inner vector is a separate heap allocation living wherever `malloc` felt like putting it. Scanning `N` of them is `N` pointer dereferences into scattered memory — a cache miss per vector.

Instead: **one contiguous block**, vector `i` occupying bytes `[i*d, (i+1)*d)`. To read `x_i` you compute one offset and stream `d` floats that are already in cache lines you're about to need.

```
Flat layout, row-major, N vectors of dimension d:

         vector 0          vector 1          vector 2          ...
        ┌─────────────────┬─────────────────┬─────────────────┐
data[]  │ f f f ... f (d) │ f f f ... f (d) │ f f f ... f (d) │ ...
        └─────────────────┴─────────────────┴─────────────────┘
         ^                 ^
         data + 0*d        data + 1*d         ← address of x_i is data + i*d

ids[]   ┌────┬────┬────┐
        │ 42 │  7 │ 91 │ ...    ← parallel int32 array: row i -> original doc id
        └────┴────┴────┘
```

Why a **separate `int32` id array** instead of storing the id alongside each vector? Because the hot loop only touches floats. If you interleave an id into each row, you pollute every cache line with 4 non-arithmetic bytes and break the SIMD-friendly stride. Keep the numeric grid pure; keep the bookkeeping parallel. You index both arrays with the same `i`.

**Alignment.** SIMD loads are happiest (and on some instructions *required*) when the address is aligned. AVX2 works on 256-bit (32-byte) registers; AVX-512 on 512-bit (64-byte) registers. A `float` is 4 bytes, so AVX2's 256-bit register holds **8 floats** (its "lane count" is 8) and AVX-512's 512-bit register holds **16**. So allocate the block 64-byte aligned and pad `d` up to a multiple of **16 floats** — that covers both kernels, since 16 is also a multiple of 8, so the same padded array feeds either AVX2 or AVX-512 with no leftover scalar tail.

```cpp
// include/nanorag/vectorset.hpp  (the load-bearing struct)
struct VectorSet {
    float*   data;   // N * d_padded floats, 64-byte aligned
    int32_t* ids;    // N original document ids
    int64_t  N;
    int32_t  d;        // logical dimension (e.g. 768)
    int32_t  d_padded; // d rounded up to a multiple of 16 floats (one AVX-512 lane);
                       // 768 is already a multiple of 16
    const float* row(int64_t i) const { return data + i * d_padded; }
};
// allocate with: data = (float*)std::aligned_alloc(64, N * d_padded * sizeof(float));
// (MSVC: use _aligned_malloc / _aligned_free; std::aligned_alloc is POSIX/C11
//  and additionally requires the size to be a multiple of the alignment.)
```

> **Worked numbers.** Take `d = 768` (a common embedding size) and `N = 1,000,000`. Each raw vector is `768 * 4 bytes = 3072 bytes ≈ 3 KB`. The whole flat array is `768 * 4 * 1e6 ≈ 3.07 GB`. That fits in RAM on a laptop — and it's why PQ (step 4) matters: compress those 3 KB vectors to ~96 bytes (PQ splits the 768-dim vector into 96 sub-vectors and replaces each with a 1-byte codebook index — 96 bytes total; see **Product Quantization: Compressing Vectors**) and the index drops to ~96 MB. That comfortably fits in RAM (the raw array always did too), but the real win is the working set: a per-query candidate's 96-byte codes stream through L2/L3 far more cheerfully than 3 KB of raw floats per vector. (To be clear: the full 96 MB index does *not* fit in L3 — consumer/server L3 caches run ~8–64 MB — but the codes touched during any single scan are small enough to stay cache-resident.)

#### 2. The HNSW graph: flat CSR adjacency, not node objects

The textbook drawing of HNSW is a bunch of circles connected by arrows, and the textbook *implementation* mirrors it: `struct Node { std::vector<Node*> neighbors; };`. Each neighbor traversal is a pointer dereference to who-knows-where in the heap. During a search you hop node→node→node, and *every hop is a cache miss*. This is the single biggest reason naive HNSW implementations are slow.

The fix borrows from sparse-matrix land: **CSR (Compressed Sparse Row) adjacency**. Two flat arrays.

- `offsets[]`: for node `i`, its neighbor list lives in `neighbors[offsets[i] .. offsets[i+1])`. Length `N+1`.
- `neighbors[]`: all neighbor ids of all nodes, concatenated end to end.

Looking up node `i`'s neighbors is two array reads and a contiguous scan — no pointer chasing, and the neighbor ids stream through cache.

```
Graph (one layer):  node0 -> {1,2}   node1 -> {0,2,3}   node2 -> {0,1}   node3 -> {1}

offsets[]   ┌───┬───┬───┬───┬───┐
   index    │ 0 │ 2 │ 5 │ 7 │ 8 │      offsets[i]   = start of node i's list
            └───┴───┴───┴───┴───┘      offsets[i+1] = end (exclusive)
              n0  n1  n2  n3  end

neighbors[] ┌───┬───┬───┬───┬───┬───┬───┬───┐
            │ 1 │ 2 │ 0 │ 2 │ 3 │ 0 │ 1 │ 1 │
            └───┴───┴───┴───┴───┴───┴───┴───┘
             └n0─┘ └──n1───┘ └─n2─┘ └n3┘
            ^       ^         ^      ^
            off[0]  off[1]    off[2] off[3]

To visit node 1's neighbors:
   start = offsets[1] = 2,  end = offsets[2] = 5
   for j in neighbors[2..5): {0, 2, 3}   ← three sequential reads, cache-friendly
```

HNSW has multiple layers (a navigable small-world hierarchy — covered in **The HNSW Graph Index**). In practice you fix a max degree per node, which lets you use an even simpler **fixed-stride** layout: node `i`'s neighbors live at a fixed offset `i*stride`, with a separate `degree[]` array recording how many slots are actually used. No `offsets[]` indirection at all — pure index arithmetic.

One subtlety to match real HNSW: the **base layer (layer 0) is denser** and uses a larger max degree, conventionally `M_max0 = 2*M`, while the upper layers use `M`. So the base-layer stride is `2*M`: node `i`'s neighbors live at `neighbors[i*(2M) .. i*(2M) + degree[i]]`. (If you size the base layer at just `M` you'll cap its degree below the reference and lose recall versus a FAISS HNSW at the same `M`.) Upper layers, being sparse, are stored as small CSR arrays.

```
Fixed-stride base layer, same toy graph, stride = 2M (here 2M = 3 for illustration):

           node 0      node 1      node 2      node 3
neighbors[] ┌───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┐
            │ 1 │ 2 │ _ │ 0 │ 2 │ 3 │ 0 │ 1 │ _ │ 1 │ _ │ _ │
            └───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘
             └── i*3 ──┘ └── i*3 ──┘ └── i*3 ──┘ └── i*3 ──┘
              i=0         i=1         i=2         i=3
                    '_' = reserved-but-unused slot (over-allocated)

degree[]    ┌───┬───┬───┬───┐
            │ 2 │ 3 │ 2 │ 1 │     ← how many of each node's slots are live
            └───┴───┴───┴───┘

Visit node 2's neighbors:
   base = 2 * 3 = 6,  count = degree[2] = 2
   neighbors[6 .. 6+2) = {0, 1}   ← one multiply, no offsets[] lookup
```

The trade-off vs CSR: you over-allocate (every node reserves `stride` slots even when it has fewer — the `_` cells above), but you drop the `offsets[]` indirection entirely and get pure index arithmetic. For a from-scratch engine, fixed-stride is the sweet spot.

```cpp
// include/nanorag/hnsw.hpp  (base-layer adjacency, fixed stride)
struct HnswFlat {
    int32_t* neighbors; // N * (2M) ids; slot (i*2M + j) is j-th neighbor of node i
    int32_t* degree;    // N actual neighbor counts
    int32_t  M;         // max degree on upper layers, e.g. 16 or 32
    int32_t  M_max0;    // base-layer max degree = 2*M (the stride for layer 0)
    int32_t  entry;     // entry-point node id for the greedy walk
    // upper layers stored as small CSR arrays (sparse), same idea
};
```

#### 3. The document store: mmap'd, zero-copy

After retrieval gives you the top-`k` ids, you must fetch the *actual text* to feed the LLM. The naive way: open a file, `seek`, `read` into a buffer, copy into a `std::string`. That's a syscall and a copy per fetch.

Better: **memory-map** the document file once with `mmap` (POSIX) / `MapViewOfFile` (Windows). The OS maps the file's bytes directly into your address space; reading a document is just dereferencing a pointer into that mapping — zero copy, and the OS page cache handles what's hot. Store docs as length-prefixed records plus a tiny offset index (`doc_offsets[id]`) so you can jump straight to record `id`.

```
docs.bin (mmap'd read-only):
  [len0][bytes0...][len1][bytes1...][len2][bytes2...] ...
   ^                ^
   doc_offsets[0]   doc_offsets[1]

Fetch doc id: base = mmap_ptr + doc_offsets[id];
              len  = *(uint32_t*)base;
              text = string_view(base + 4, len);   // no allocation, no copy
```

Using `std::string_view` over the mapped bytes means the document text never gets copied until (and unless) you actually need to own it. For building a prompt you just concatenate views.

### Naive layout vs nanoRAG layout — the trade-off

| Axis | Naive (`vector<vector<float>>` + node objects + file reads) | nanoRAG (flat aligned array + CSR/flat adjacency + mmap) |
|---|---|---|
| Scan speed | Slow — 1 cache miss per vector, no SIMD stride | Fast — sequential, SIMD-able, prefetcher-friendly |
| Graph hop cost | Pointer chase → cache miss per neighbor | Index arithmetic → neighbors stream in cache |
| Memory overhead | High — per-vector + per-node alloc headers, fragmentation | Low — two/three packed arrays, near-zero overhead |
| Doc fetch | syscall + copy per fetch | mmap: pointer deref, zero copy |
| SIMD readiness | Poor — unaligned, scattered | Built-in — 64-byte aligned, padded `d` |
| Build complexity | "Easy" to write, easy to be slow | Slightly more bookkeeping, structurally fast |
| Cache behavior | Unpredictable, allocator-dependent | Deterministic, contiguous |

The naive version is *easier to type* and that's its only advantage. Every other axis favors the flat layout — and the flat layout is barely more code once you've seen it.

### Build tooling (the fixtures — buy, don't forge)

```cmake
# CMakeLists.txt (the whole point: -O3 -march=native + AVX intrinsics)
# NOTE: -march=native / -funroll-loops are GCC/Clang flags. On MSVC use
# /O2 /arch:AVX2 (or /arch:AVX512) instead.
cmake_minimum_required(VERSION 3.16)
project(nanoRAG CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_compile_options(-O3 -march=native -funroll-loops)
# -O3        : aggressive optimization
# -march=native : let the compiler emit AVX2/AVX-512 (and FMA) for YOUR cpu
#               (also enables the right <immintrin.h> intrinsics path)

add_executable(brute_force src/brute_force.cpp)
add_executable(simd_kernels src/simd_kernels.cpp)
add_executable(hnsw src/hnsw.cpp src/distance.cpp)
add_executable(bench bench/harness.cpp src/hnsw.cpp src/pq.cpp src/distance.cpp)
```

- `<immintrin.h>` is the header that exposes AVX intrinsics. The fused multiply-add ops (`_mm256_fmadd_ps`, `_mm512_fmadd_ps`) are technically the **FMA** extension — a separate ISA feature from AVX2 itself, but it ships on every AVX2-era x86 CPU and `-march=native` enables both. You include this header in `simd_kernels.cpp` and the distance code. Details of the kernels themselves live in **SIMD Dot Products: From Scalar Loop to AVX-512**.
- `std::chrono::steady_clock` is your timer for every microbenchmark — it's monotonic and meant for measuring intervals. (Avoid `high_resolution_clock`: the standard doesn't require it to be steady, and on some implementations it aliases `system_clock`, so it can jump with wall-clock adjustments.) Wrap the hot loop, run it thousands of times, report the median. Never trust a single timing.
- `-march=native` is the magic flag: it tells the compiler "target exactly this machine's instruction set," which unlocks AVX-512 if your CPU has it. (Caveat: a binary built with `-march=native` may crash with an illegal-instruction fault on an older CPU — fine for self-study, a real distribution problem you'd solve with runtime CPU dispatch.)

**Write by hand vs scaffold:**

| Write BY HAND (the recipes — this is the learning) | Scaffold / generate (the fixtures) |
|---|---|
| The dot-product / L2 kernels (scalar + AVX2 + AVX-512) | `CMakeLists.txt` |
| The HNSW greedy search & insertion logic | `std::chrono` timing wrappers |
| The PQ codebook training (k-means) & ADC (asymmetric distance computation) lookup | `.fvecs`/`.ivecs` file loaders |
| The flat-array / CSR layout management | CLI argument parsing |
| recall@k computation against the oracle | mmap boilerplate (it's the same 10 lines everywhere) |

If you find yourself hand-writing an argument parser for an hour, you've drifted into forging stovetops. Stop and grab a snippet.

### A realistic afternoon

Here's what one focused afternoon actually looks like — concrete, achievable, and it gets you to a *working, measured* core.

```
Hour 0:00–0:30  Scaffold: CMakeLists, an .fvecs loader, the VectorSet struct.
                Allocate the flat aligned array. (Fixtures — go fast.)

Hour 0:30–1:30  brute_force.cpp. Scalar dot product over the flat array.
                Compute exact top-k for the query set. Dump groundtruth.ivecs.
                ✅ You now have the ORACLE. Everything is measurable from here.

Hour 1:30–3:00  simd_kernels.cpp. Port the scalar dot product to AVX2 (8 floats
                wide, so the theoretical ceiling is ~8x). Microbench with
                std::chrono: SIMD vs scalar on cache-resident dot products.
                ASSERT the SIMD result matches scalar bit-for-(near)-bit.
                ✅ You should see a ~4–8x kernel speedup (in-cache) and a green
                   correctness check.

Hour 3:00–EOD   START hnsw.cpp. Lay down the HnswFlat struct (neighbors[]+degree[]).
                Implement the GREEDY SEARCH first against a hand-built tiny graph
                so you can eyeball it. (Build/insertion comes tomorrow.)
                ✅ Greedy walk returns plausible neighbors on a toy graph.
```

End of afternoon you have: exact baseline + a benchmarked SIMD kernel + the bones of HNSW search. That is a genuinely strong day — you've validated the two hardest *correctness* questions (is my distance right? is my SIMD right?) before touching the hard *approximation* question (is my graph recall good enough?).

### The checkable roadmap

Follow this in order. Each step has a pass/fail gate so you never build on sand.

1. **Scaffold.** CMake builds an empty `main`. `.fvecs` loader fills a `VectorSet` (flat, 64-byte aligned). *Gate:* print vector 0's first 5 floats and the dataset size; eyeball them.
2. **Brute force (the oracle).** Scalar exact top-`k`. Write `groundtruth.ivecs`. *Gate:* for a query equal to `x_5`, the #1 result is id 5 at distance 0.
3. **SIMD kernels.** AVX2 dot product, then AVX-512. Microbench vs scalar. The speedup tracks lane width (AVX2 = 8 floats wide, so up to ~8x in theory), but only when operands are **cache-resident** — a scan that streams from RAM becomes memory-bandwidth bound and the gain compresses below 4x because scalar and SIMD saturate the same bandwidth. *Gate:* `|simd_dot - scalar_dot| < 1e-3` for all test pairs, AND a measured ≥4x kernel speedup on cache-resident data logged via `std::chrono`. (See **SIMD Dot Products: From Scalar Loop to AVX-512**.)
4. **HNSW search.** Build the flat `neighbors[]/degree[]` graph; implement greedy search with beam size `ef` (how many candidates the greedy search keeps alive at once — bigger `ef` trades speed for recall; full treatment in **The HNSW Graph Index**). *Gate:* `recall@10 ≥ 0.95` vs the oracle at a chosen `ef`.
5. **Product quantization.** Train codebooks; replace raw vectors with codes; asymmetric distance computation (ADC). *Gate:* index size shrinks ~32x (3 KB → ~96 B/vector) with `recall@10 ≥ 0.90`. (See **Product Quantization: Compressing Vectors**.)
6. **Benchmark harness.** Report `recall@k` and latency `p50/p95/p99`; run the same dataset through FAISS. *Gate:* you are within a stated factor of FAISS on latency at equal recall. (See **Benchmarking: Recall, Latency, and Beating FAISS**.)
7. **Close the RAG loop.** mmap the doc store; plug in a real embedding model for queries; feed top-`k` chunks to an LLM. *Gate:* a natural-language question returns a grounded, correct answer end-to-end. (See **What RAG Is and Why Retrieval Is the Bottleneck** and **From Retrieved Chunks to Generated Answers**.)

Build the kitchen layout once, write the recipes by hand, buy the fixtures. That ordering is the whole game.

### Common pitfalls & misconceptions

- **"`std::vector<std::vector<float>>` is fine, the compiler will optimize it."** It won't. The fragmentation is a runtime memory-placement fact the compiler cannot fix. You will lose 2–10x on scans for no reason. Use one flat array.
- **Skipping the brute-force oracle to "get to the fast stuff."** Without an exact reference you cannot compute recall, so you cannot tell a correct-but-slow index from a fast-but-wrong one. The oracle isn't optional scaffolding; it's your only source of truth.
- **Pointer-based graph nodes because the diagrams have arrows.** The arrows are conceptual. In memory, model them as flat CSR/fixed-stride integer arrays. Pointer-chasing is the classic HNSW performance trap.
- **Sizing the base layer at `M` instead of `2*M`.** Canonical HNSW makes layer 0 denser (`M_max0 = 2*M`); cap it at `M` and your recall drops below a FAISS reference at the same `M`. Use the doubled stride on the base layer.
- **Forgetting alignment and `d` padding.** Misaligned SIMD loads are slower or outright fault on strict instructions, and an unpadded `d` forces an ugly scalar remainder loop. Allocate 64-byte aligned and pad `d` to a multiple of 16 floats (one AVX-512 lane, and a multiple of AVX2's 8) up front.
- **Trusting a single timing.** One `std::chrono` measurement is noise — CPU frequency scaling, cold cache, scheduler hiccups. Run the kernel thousands of times and report the median (and percentiles in the real harness). Use `steady_clock`, not `high_resolution_clock`.
- **Expecting full lane-width SIMD speedup on a RAM-streaming scan.** The 4–8x figure is an *in-cache* number. Once you're streaming gigabytes from RAM the kernel is bandwidth-bound and the gain shrinks — benchmark on cache-resident data when you want the kernel's true speedup.
- **`-march=native` everywhere, then confusion when the binary won't run on another machine.** It bakes in your CPU's exact instruction set. Perfect for learning on one box; for shipping you'd add runtime CPU feature dispatch instead.


> **🎯 Key takeaways**
> - Memory layout dominates algorithm choice for vector search: a contiguous, aligned flat array beats pointer-chasing node objects, which is why the section designs byte placement before writing any search loop.
> - Three core structures carry the engine: one flat 64-byte-aligned float array of N*d_padded (with a parallel int32 id array), fixed-stride CSR-style HNSW adjacency, and an mmap'd zero-copy document store.
> - Build the brute-force oracle first: it is the exact reference every approximate method (HNSW, PQ) is measured against via recall@k, so it is non-optional.
> - d_padded should round up to a multiple of 16 floats (one AVX-512 lane, also a multiple of AVX2's 8-float lane), so one padded array feeds either kernel with no scalar tail.
> - Match canonical HNSW by making the base layer denser with stride M_max0 = 2*M; sizing it at just M under-allocates and costs recall versus a FAISS reference at the same M.
> - Worked numbers: 768-dim float vectors are ~3 KB each, ~3.07 GB for 1M; PQ compresses each to ~96 bytes (96 sub-vectors x 1-byte code) for a ~96 MB index that fits in RAM (not L3), with per-query codes small enough to stay cache-resident.
> - SIMD speedup tracks lane width (AVX2 = 8 floats wide) but only for cache-resident data; a RAM-streaming scan is bandwidth-bound and the gain compresses below 4x.
> - Use steady_clock (monotonic) for microbenchmarks, not high_resolution_clock, and report the median over thousands of runs.


---


## Glossary

Key terms, alphabetized, one line each.

| Term | Definition |
|---|---|
| **ADC (Asymmetric Distance Computation)** | PQ scoring that keeps the query in full precision and database vectors as codes, summing `m` cached lookups per vector instead of `d` multiply-adds. |
| **Amdahl's Law** | End-to-end speedup is capped by the fraction of total time you optimize: `T_new/T_old = (1-p) + p/s`. |
| **ANN (Approximate Nearest Neighbor)** | Search that returns *almost* the true nearest neighbors while touching a tiny fraction of the data, trading a little recall for huge speed. |
| **AoS / SoA** | Array-of-Structures (id+vector interleaved) vs Structure-of-Arrays (dense vectors, ids separate); SoA keeps cache lines 100% useful for scans. |
| **AVX2 / AVX-512** | x86 SIMD instruction sets with 256-bit (8 float32 lanes) and 512-bit (16 lanes) registers. |
| **Brute force (flat kNN)** | Exact search scoring all `N` vectors at `O(N·d)`; slow but provably correct — the ground-truth oracle. |
| **Cache line** | The 64-byte unit memory moves in; touch one float and you pull its 15 neighbors for free. |
| **Codebook** | A small learned table of 256 centroids per PQ subspace; a sub-vector is replaced by its nearest centroid's 1-byte id. |
| **Compute-bound** | When the ALU is the bottleneck (data already in cache); SIMD delivers near its full lane-width speedup here. |
| **Contrastive learning (InfoNCE)** | Training that pulls positive pairs together and pushes negatives apart so semantic similarity becomes geometric closeness. |
| **Cosine similarity** | Direction-only similarity `(a·b)/(\|\|a\|\| \|\|b\|\|)` in `[-1,1]`; equals the dot product for unit vectors. |
| **Curse of dimensionality** | In high `d`, distances concentrate and partitioning (KD-trees) stops pruning, so exact tree search degenerates to a full scan. |
| **DiskANN (Vamana)** | Billion-scale single-box index: PQ codes in RAM guide a graph walk; full vectors + adjacency live on SSD, bounded random reads. |
| **Distributed representation** | Meaning encoded as a *pattern* across all `d` dimensions, with each dimension participating in many concepts. |
| **Dot product (inner product)** | `sum_i a_i b_i = \|\|a\|\| \|\|b\|\| cos(θ)`; the one arithmetic kernel underneath all of vector search. |
| **Embedding** | A learned, lossy compression of meaning into a fixed-length vector, placed so similar meanings land near each other. |
| **ef / efSearch** | HNSW query-time beam width — the primary recall-vs-latency knob (`ef ≥ k`). |
| **FAISS** | Meta's composable ANN toolbox (Flat/IVF/PQ/HNSW, SIMD+GPU); the industry gold standard and default benchmark baseline. |
| **FMA (Fused Multiply-Add)** | One instruction computing `a*b + c` with a single rounding; AVX2 form does 8 lanes (16 FLOPs) at once. |
| **Greedy / beam search** | Graph search that hops to the closest friend (greedy, `ef=1`) or keeps `ef` candidates alive at once (beam) to escape local minima. |
| **HNSW (Hierarchical Navigable Small World)** | The default vector index: a layered proximity graph; coarse hops up top, an `ef`-beam refinement at the dense base layer. |
| **HNSWlib** | The reference header-only C++ HNSW implementation; the in-RAM low-latency target to beat. |
| **IVF (Inverted File)** | Partition space into `nlist` Voronoi cells via k-means; probe only the `nprobe` nearest cells per query. |
| **KV cache** | Stored per-token keys/values that turn `O(N²)` transformer decode into `O(N)`, keeping TPOT nearly flat. |
| **LEANN** | Storage-minimal index that prunes the graph and re-embeds candidates live, trading heavy compute for near-zero stored vectors. |
| **Memory-bound** | When the core waits on DRAM (brute force's ~0.5 flop/byte); the fix is moving fewer bytes, not faster math. |
| **mmap** | Mapping a file into the address space so document fetch is a pointer dereference (zero copy), with the OS page cache managing hot pages. |
| **nprobe** | IVF's recall/speed dial: how many cells to scan; `nprobe = nlist` is brute force, `nprobe = 1` causes boundary misses. |
| **Pareto frontier** | The recall-vs-latency curve; "faster" only means anything when compared at the *same* recall (up-and-left wins). |
| **p99 (tail latency)** | The 1-in-100 slowest request; under fan-out the rare tail becomes the common user experience, so percentiles beat the mean. |
| **PQ (Product Quantization)** | Split a vector into `m` sub-vectors, store each as a 1-byte codebook id; ~32x compression with an implicit `256^m` vocabulary. |
| **Recall@k** | `\|approx top-k ∩ true top-k\| / k`, scored against the brute-force oracle; the accuracy axis of every benchmark. |
| **Scalar quantization (SQ)** | Map each float coordinate to an int8 (256 levels) for an easy 4x size cut at near-baseline recall (accumulate in int32). |
| **Semantic cache** | Key the cache on the query *embedding*; return a stored answer when cosine ≥ τ — can collapse 2000 ms to ~5 ms but risks near-miss wrong answers. |
| **SIMD (Single Instruction, Multiple Data)** | One instruction operating on a whole lane of values (8 float32s on AVX2), the third pillar of fast retrieval. |
| **Skip list** | A sorted linked list with express lanes (`O(log N)` search); HNSW is its graph generalization. |
| **Speculative decoding** | A small draft model proposes `k` tokens, the big model verifies them in one pass; lossless because decode is memory-bandwidth-bound. |
| **Streaming (TTFT)** | Showing tokens as they're produced; cuts zero compute but drops *perceived* wait from ~2000 ms to ~200 ms. |
| **vLLM (PagedAttention)** | LLM serving engine that pages the KV cache like virtual memory, maximizing generation throughput; sits downstream of the retriever. |
| **Voronoi cell** | The region of space closest to one centroid; IVF files each vector under its nearest centroid's cell. |


---


## Further Reading

Curated primary sources — the papers, repos, and systems behind every technique in this guide. Each line says *why* it's worth your time.

### Foundational algorithms (read these first)

- **Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs" (2016/2018)** — *The* HNSW paper and the heart of Section 5; read it for the layered graph, the level distribution, and the neighbor-selection heuristic in the authors' own words.
- **Jégou, Douze & Schmid, "Product Quantization for Nearest Neighbor Search" (2011)** — The original PQ paper behind Section 6; the source of subspace codebooks, the implicit `256^m` codebook, and the ADC/SDC distinction.
- **Jégou et al., "The Inverted File (IVFADC)"** — Introduced alongside PQ; the coarse-quantizer + residual-coding scheme that becomes the FAISS IVF-PQ workhorse of Section 8.

### Production libraries and implementations (read the source)

- **FAISS (github.com/facebookresearch/faiss)** — Meta's composable ANN toolbox; the gold-standard baseline you benchmark against, with battle-tested SIMD/GPU kernels and the `IndexIVFPQ` / fast-scan code worth studying.
- **HNSWlib (github.com/nmslib/hnswlib)** — The compact, readable header-only reference HNSW; the most likely direct yardstick for nanoRAG — clone it and read it line by line.

### Scaling beyond RAM and squeezing bytes

- **DiskANN / Vamana (Subramanya et al., 2019; github.com/microsoft/DiskANN)** — How to serve a billion vectors from one box: PQ in RAM guides the walk, full vectors on SSD with bounded random reads (Section 8).
- **SPANN (Chen et al., 2021)** — An SSD-friendly IVF descendant: RAM-resident centroids, on-disk posting lists; billion-scale at very low memory and high recall.
- **ScaNN (Guo et al., "Accelerating Large-Scale Inference with Anisotropic Vector Quantization", 2020; github.com/google-research/google-research/tree/master/scann)** — Why direction-dependent quantization preserves the along-`q` error that actually moves inner-product rankings — the recall-per-byte champion.
- **LEANN** — The storage-minimal extreme: prune the graph and re-embed live, trading compute for near-total elimination of stored vectors; read it to understand the storage axis's far corner.

### Generation-side and end-to-end

- **vLLM / PagedAttention (Kwon et al., 2023; github.com/vllm-project/vllm)** — Manages the LLM KV cache like OS virtual memory for massive throughput; the system that usually sits downstream of your retriever and dominates wall-clock time (Section 11).
- **Dean & Barroso, "The Tail at Scale" (CACM, 2013)** — Why p99/p99.9 matter: how fan-out turns a rare per-query tail into the common user experience (Section 9).


---


## Editor's Notes: Completeness Audit

*After drafting, an independent reviewer audited the finished guide for topic gaps. Its verdict: coverage is strong across all twelve chapters; the items below are deliberately-deferred **implementation details** you will hit when you start coding — captured here so nothing surprises you.*


**Overall assessment.** Coverage is strong-to-excellent across all eleven required dimensions. The conceptual spine (Amdahl's law framing, the "three multiplicative moves," the memory-bandwidth-bound thesis carried consistently across Sec 1/4/6/7/12) is coherent and the math is correct and repeated where it matters (||q-x||^2 = 2 - 2q.x, dot=cosine only when both normalized, InfoNCE worked example, HNSW additive cost O(M*log N + ef*M) with the explicit correction of the common wrong form). Similarity math, exact brute-force + top-k selection (heap vs nth_element vs partial_sort distinctions are precise), HNSW (graph/hierarchy/search/insert/params/neighbor heuristic/entry-point migration), PQ/IVF/IVF-PQ residuals + ADC amortization, SIMD/cache/bandwidth, the "design cube" stacking, benchmarking (recall@k + percentiles + tail-at-scale + Pareto + hygiene), the landscape, LLM-latency hiding, and the C++ build plan + memory layout are all genuinely covered, often at implementation depth. The gaps below are real but mostly second-order: they are things a learner WILL hit while coding (concurrency, persistence, RNG/level assignment, k-means training, recall-debugging) that the curriculum currently leaves implicit. None are conceptual holes; most are "implementation reality" omissions. I'd prioritize the HNSW level-assignment/RNG gap, the k-means/codebook-training gap, and the chunking/ingestion gap, since those three block a working build and have no current home in any section.


**Deferred topics worth adding as you build:**


- **HNSW level assignment: the exponential-decay random level formula and mL parameter** — Sec 5 describes the hierarchy, entry-point migration (if l > top_layer), and M/M_max0, but never states HOW a node's top layer is chosen: l = floor(-ln(unif(0,1)) * mL), with mL = 1/ln(M) as the canonical default. This is non-optional to implement insert — without it you cannot build the hierarchy at all — and mL is a real tunable that affects the log_M(N) layer count the section already cites. The reproducibility of builds (seeded RNG) also belongs here and connects to the benchmarking-hygiene theme in Sec 9. *(belongs in: Section 5 (HNSW Deep Dive), with the seeded-RNG note cross-referenced to Section 12)*

- **Training the quantizer: k-means for PQ codebooks and IVF centroids** — Sec 6 and Sec 8 USE codebooks (256-centroid per subspace) and Voronoi cells (nlist centroids) and even mention 'centroids drift so retrain,' but no section explains that these come from k-means/Lloyd's algorithm run offline on a training sample, how many training vectors you need (~rule of thumb >= ~256*k or 30-256 points per centroid), or that this is a build-time cost feeding the 'build cost' dial in Sec 10. A learner cannot implement PQ or IVF without writing/calling k-means; right now the codebook appears by magic. OPQ is mentioned but its rotation-learning step is also unexplained. *(belongs in: Section 6 (Quantization, PQ, IVF) — a 'where codebooks come from' subsection)*

- **Document ingestion: chunking, the embed pipeline, and the corpus-to-index boundary** — Sec 1 says 'the index stores vectors+IDs, not text' and Sec 12 has the mmap'd doc store, but nothing covers how raw documents become the N vectors in the first place: chunking strategy (fixed-size vs sentence/semantic, overlap), why chunk size affects retrieval quality, batched embedding, and the ID<->chunk<->source mapping. For an end-to-end RAG engine this is the actual data-ingestion front door; a learner building 'a RAG' (not just an ANN index) needs it. It also grounds the 'fetch-top-k lookup can silently dominate' warning from Sec 1. *(belongs in: Section 2 (Embeddings) or a short addition to Section 12 (Build Plan); arguably deserves the missing 'ingestion' stage of the pipeline)*

- **Concurrency and the threading model: query parallelism vs build parallelism, and HNSW thread-safety** — Sec 1 frames nanoRAG as the THROUGHPUT/queries-per-second game and Sec 7 lists 'threads' as part of using the hardware (~16x), but no section explains how throughput is actually achieved: per-query thread pool, read-mostly concurrent search on an immutable graph, the hard problem of concurrent INSERT into HNSW (locking neighbor lists), and read/write contention. Since q/s is the stated objective and the build plan is C++, the threading model is load-bearing and currently absent. Also relevant: pinning threads, NUMA effects on the bandwidth-bound scan. *(belongs in: Section 7 (Using the Hardware) for query parallelism; Section 12 (Build Plan) for the concurrency model and insert locking)*

- **Persistence and index serialization (save/load, mmap warm-up)** — Sec 12 specifies the in-memory layout (flat aligned array, CSR adjacency, mmap'd doc store) and Sec 10 notes engines add 'persistence,' but there's no plan to serialize/deserialize the built index. Rebuilding HNSW for 1M vectors is minutes-to-hours of build cost (the 'build cost' dial in Sec 10); without save/load every run pays it. The flat-array + CSR layout is deliberately chosen to be mmap-friendly, so this is a natural, cheap addition — and cold-cache vs warm-cache load interacts directly with the benchmarking caveats in Sec 9. *(belongs in: Section 12 (Build Plan and Memory Layout))*

- **Recall debugging and correctness validation as a workflow (not just the metric)** — Sec 9 defines recall@k and Sec 4 establishes brute force as the oracle, and Sec 6 flags the 'nprobe=1 boundary miss' bug and Sec 5 flags the neighbor-heuristic 85%-vs-98% effect — but there's no consolidated guidance on diagnosing WHY a freshly built index has low recall (metric mismatch q vs db, un-normalized one side, wrong pooling, disconnected graph / unreachable nodes, bad entry point, ef too low, overflow in int8 accumulation). These failure modes are scattered as one-line warnings across sections; a learner needs them as an actionable debugging checklist because low recall is the #1 thing that goes wrong when implementing ANN. *(belongs in: Section 9 (Benchmarking Methodology) as a 'debugging recall' subsection, or Section 8)*

- **Metadata filtering / hybrid (filtered) search** — Sec 10 explicitly lists 'filtering' as a thing engines provide, and real RAG almost always needs it (filter by source, date, tenant, access control). Filtered ANN is non-trivial — pre-filter vs post-filter, and the well-known problem that aggressive filters break HNSW graph connectivity and tank recall. Even if nanoRAG intentionally scopes it OUT (consistent with how it scopes out IVF/DiskANN in Sec 8), the curriculum should say so explicitly and explain why it's hard, so the learner understands the boundary of what they built. *(belongs in: Section 8 (scope decisions) or Section 10 (Landscape) — at minimum an explicit in-scope/out-of-scope statement)*

- **Reranking / cross-encoders as the retrieval-quality lever (distinct from PQ exact-rerank)** — Sec 1 lists 'reranking' as part of the throughput game nanoRAG plays, but the only rerank discussed anywhere is the PQ exact-float32 shortlist re-rank (Sec 6/8), which is a DISTANCE-correction step, not a relevance reranker. True two-stage retrieval (bi-encoder recall -> cross-encoder precision rerank) is a different and important concept for RAG quality, with its own latency cost that interacts with the Amdahl budget in Sec 11. The term 'reranking' is currently overloaded and the relevance-reranking meaning is never actually taught. *(belongs in: Section 2 (Embeddings, as the bi- vs cross-encoder distinction) or Section 11)*

- **Build flags, intrinsics surface, and runtime ISA dispatch for the SIMD kernel** — Sec 7 and Sec 9 correctly insist on benchmarking at -O3 -fno-tree-vectorize and Sec 12 specifies 32/64-byte alignment, but there's no concrete on-ramp to writing the kernel: which intrinsics (_mm256_fmadd_ps, _mm256_loadu/load_ps), -mavx2 -mfma vs -march=native, the alignment-vs-unaligned-load gotcha, and crucially runtime CPU feature detection so an AVX-512 binary doesn't SIGILL on an AVX2-only machine (the section repeatedly contrasts AVX2 8-wide vs AVX-512 16-wide, which only matters if you can target both). This is the gap between 'understand SIMD' and 'compile a working kernel.' *(belongs in: Section 7 (SIMD) and Section 12 (Build Plan / d_padded already anticipates dual-ISA))*

- **Updates, deletes, and index churn for HNSW** — Sec 4 lists 'high churn' as a case favoring brute force and Sec 10 notes engines provide 'CRUD,' implying the topic is on the radar — but HNSW deletion is genuinely hard (tombstoning vs actual edge repair, graph-quality degradation over many deletes, periodic rebuild). Sec 5 covers insert thoroughly but never mentions delete/update. A learner who wants an updatable store (the stated RAG value prop in Sec 1: 'updatable... store') will hit this wall. Worth at least an explicit scope note that nanoRAG is build-once/read-heavy. *(belongs in: Section 5 (HNSW) for the mechanics, or Section 8 for the scope decision)*


---


## Closing

You now have the whole map: what an embedding *is*, what "near" *means*, why exact search dies in high dimensions, and the three multiplicative moves — fewer comparisons, cheaper comparisons, full use of the hardware — that turn a hopeless 3 GB-per-query scan into a single-digit-millisecond answer.

The real reward of nanoRAG was never a benchmark number. It's the ability to stand in front of a recall-vs-latency curve and explain, down to the cache line, *why* it sits where it sits — the graph hop that missed L2, the FMA port that went idle, the byte you didn't have to move. That kind of understanding is rare, it is hireable, and it transfers far beyond vector search: it is simply what it feels like to make code genuinely fast on real hardware.

So build the oracle first. Write the kernels by hand. Measure honestly, at the same recall, with the long tail in view. Generation will always own the clock — but retrieval owns the craft, and the craft is yours now. Go flip to the right page faster than anyone thought possible.
