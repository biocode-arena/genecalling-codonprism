# CodonPrism (`v0.1.0`) — Algorithm, Benchmarks, Limitations, and Reproduction Notes

## 1. Overview

**CodonPrism** (`{"name": "CodonPrism", "version": "0.1.0"}`) is an original, self-contained C++17/OpenMP *ab initio* protein-coding gene (`CDS`) predictor for bacterial, archaeal, viral/phage, candidate phyla radiation (CPR), and fragmented metagenomic DNA sequences.

- **Self-supervised from input sequence alone**: CodonPrism predicts strictly from the input FASTA file at runtime. No external sequences, protein families, reference gene models, or public genome parameters are embedded; analytical baseline priors are derived from universal biophysical GC laws and calibrated solely against `../dev/mini/`.
- **Execution hardware (CPU-only)**: No GPU is used (this run class provides 8 CPU threads and no GPU). All stages—FASTA parsing, genetic code screening, 6-frame prefix-sum scoring, EM self-training, interval dynamic programming, and buffered GFF3 emission—execute in native multi-threaded C++17 compiled with `g++ -std=c++17 -O3 -march=native -fopenmp`.

---

## 2. Algorithm

### 2.1 Analytical Biophysical Prior & Lazy GC Grid (`compute_analytical_prior`, `PRIOR_CACHE`)

Short contigs, compact phages, and Pass-1 bootstrapping require a strong zero-training coding model across the full prokaryotic GC spectrum ($16\%\text{–}78\%$). CodonPrism constructs an analytical prior directly from Muto & Osawa's (1987) linear positional GC relationships and Shepherd's (1981) universal purine–any–pyrimidine ($\text{RNY}$) reading-frame asymmetry:

$$\text{GC}_1 = \text{clamp}(0.175 + 0.745\,\theta,\; 0.22, 0.74), \quad \text{GC}_2 = \text{clamp}(0.165 + 0.465\,\theta,\; 0.20, 0.54)$$

$$\text{GC}_{\text{cds}} = \text{clamp}(\theta + 0.015,\; 0.16, 0.80), \quad \text{GC}_3 = \text{clamp}(3\,\text{GC}_{\text{cds}} - \text{GC}_1 - \text{GC}_2,\; 0.05, 0.96)$$

Within each codon position, purine/pyrimidine asymmetries ($\text{G}_1 > \text{C}_1$, $\text{A}_1 > \text{T}_1$, $\text{C}_2 > \text{G}_2$) are multiplied by amino-acid structural degeneracy weights (`BASE_CODON_STRUCT_WEIGHT`, zeroing active stop codons for the candidate genetic code and assigning sense weights to reassigned `TGA` in codes 4/25 or `TAG` in code 15) to form 1st- and 2nd-order conditional codon-position log-odds tables. Models across a 64-point GC grid ($0.16\text{–}0.79$ in $0.01$ increments) $\times$ 3 genetic codes are materialized lazily and thread-safely on first use via `std::call_once` (`get_cached_prior`), eliminating startup overhead on single genomes while providing $O(1)$ lookup on mixed metagenomes.

### 2.2 Coding Model, GLR Null Correction, Island Rescue, & Shadow Suppression

1. **3-Periodic 5th-Order Dicodon Markov Model (`hex_ll`)**:
   After Pass-1 gene calling, `train_model_from_genes` estimates in-frame conditional hexamer probabilities $P_{\text{cds}}(b_i \mid b_{i-5..i-1}; \phi)$ for reading-frame phases $\phi \in \{0,1,2\}$. Empirical hexamer counts (length-weighted via $w = w_{\text{ctg}} \cdot \frac{1000}{500 + L_{\text{cod}}}$ on confident genes with $L \ge 180~\text{bp}$ and $\text{coding\_sc} \ge 3.5$) are smoothed with pseudocount $\alpha_{\text{hex}} = 16.0$ toward empirical codon-marginal conditionals (`p_cod_emp`, itself smoothed toward the analytical prior with $\alpha_{\text{cod}} = 350.0$):
   $$\text{hex\_ll}[\phi][h] = \ln \frac{P_{\text{cds}}(b_5 \mid b_{0..4}; \phi)}{P_{\text{bg}}(b_5)}$$
   where $P_{\text{bg}}$ is the GC-symmetric background nucleotide distribution matching empirical coding GC.

2. **Start-Bias-Free Pass-1 Coding Window**:
   Before RBS/promoter motifs are learned, Pass 1 favors upstream `ATG` codons that can extend $15\text{–}54~\text{bp}$ into upstream intergenic or overlapping sequence. To prevent non-coding hexamers from polluting `hex_ll`, Pass-1 training detects genes with competing starts within $\pm 45~\text{bp}$ ($\pm 36~\text{bp}$ in viral mode) and skips the 5'-most $\min(54, L/3)~\text{bp}$ (`18` codons) when accumulating codon and hexamer statistics (`min(15, L/5)` in Pass 2).

3. **Double-Precision Prefix Sums (`build_strand_scratch`)**:
   For each contig strand, 3-frame log-odds (`pref_tr`, `pref_pr`) and GC/valid-base counts (`gc_pref`, `acgt_pref`) are accumulated in `double` arrays of length $L + 1$ using a branch-light rolling 12-bit hexamer register and a division-free cyclic modulo table (`PHASE_BY_IMOD3`), yielding exact $O(1)$ range queries with zero 32-bit float cancellation drift on $6\text{+}~\text{Mb}$ chromosomes.

4. **Generalized Likelihood Ratio (GLR) Local-GC Null Correction (`local_gc_null_divergence`)**:
   AT-rich or GC-rich low-complexity non-coding tracts can achieve spurious positive log-odds against a global GC background. For every candidate interval with $n_{\text{GC}}$ `G/C` bases out of $n$ valid bases, CodonPrism subtracts the regularized binomial Kullback–Leibler divergence ($\tau = 24$) between local ORF composition $q_{\text{GC}} = \frac{n_{\text{GC}} + \tau p_{\text{GC}}}{n + \tau}$ and model background $p_{\text{GC}}$:
   $$\Delta_{\text{KL}}(n_{\text{GC}}, n; p_{\text{GC}}) = n_{\text{GC}} \ln \frac{q_{\text{GC}}}{p_{\text{GC}}} + (n - n_{\text{GC}}) \ln \frac{1 - q_{\text{GC}}}{1 - p_{\text{GC}}}$$

5. **Multi-Regime Bayesian Coding Mixture**:
   In Pass 2/Final decoding, the GLR-adjusted self-trained score $c_{\text{tr}}$ is combined with the contig-GC analytical prior $c_{\text{pr}}$ via log-sum-exp:
   $$c_{\text{mix}} = \ln\!\left(e^{c_{\text{tr}} - 0.1625} + e^{c_{\text{pr}} - 2.0402}\right)$$
   - **Horizontal Gene Transfer / Genomic Island Rescue (`eval_local_gc_island_prior`)**: When $c_{\text{tr}} < 14.0$, $n \ge 144~\text{bp}$, and $|q_{\text{GC}} - p_{\text{GC}}| \ge 0.055$ (excluding extreme poly-AT tracts $< 25\%$ GC inside medium/high-GC hosts), the interval is evaluated on demand against the cached analytical prior matching its own local GC $q_{\text{GC}}$, requiring positive score ($\ge 4.2$) and clear dominance over all 5 alternate reading frames.
   - **Compact Viral Stop-Survival Component (`unbiased_orf_survival_ll`)**: In `MODE_PHAGE` ($25\text{–}220~\text{kb}$, $\le 15$ contigs) and `MODE_MICRO_VIRAL` ($< 25~\text{kb}$), a stop-codon survival log-odds term $-n_{\text{cod}}\ln(1 - P_{\text{stop}}(q_{\text{GC}}, \text{code}))$ is mixed in (`-2.35` / `-2.30` prior log-weight) to rescue short, compositionally atypical phage genes.

6. **3-Frame Flatness & Whole/Split-Half 6-Frame Shadow Filters**:
   - *Same-strand 3-frame flatness*: Low-complexity compositional repeats that elevate all three forward frames (`min(s_oth1, s_oth2) > 2.0` and `mean_same > 0.48 * c_tr`) receive penalty $-0.70 \cdot \text{mean\_same}$.
   - *6-frame shadow suppression (`compute_max_other_frame_score`)*: Computes the maximum raw dicodon score across the 2 alternate forward frames and 3 reverse-complement frames. For intervals $\ge 240~\text{bp}$, it also splits the interval in half (`h1 + h2 - 2.5`) to detect long high-GC shadow ORFs straddling two adjacent antisense genes. Whenever `max_oth > max(3.2, c_tr_raw + 1.8)`, a shadow penalty $-0.55(\text{max\_oth} - c_{\text{tr\_raw}})$ is applied.

### 2.3 Initiation (Start-Site) Model (`score_start_site`, `train_model_from_genes`)

- **Unambiguous-Start Bootstrapping**: Pass-1 start training restricts exclusively to high-confidence genes (`len >= 210`, `coding_sc >= 6.5`) that have **no competing `ATG`/`GTG`/`TTG`** within $\pm 45~\text{bp}$ ($\pm 36~\text{bp}$ on phages with $\ge 70$ training genes). Pass 2 retrains on refined starts across all confident genes.
- **Unified Multi-Signal Start Architecture**:
  1. **Shine–Dalgarno (RBS) Motif & Empirical Spacer Curve**: Scans upstream 5-mers across spacers `2..15` nt (`[-20..-7]` 5' start offset) in a single rolling 2-bit pass, grouped into 3 spacer bins (`2–4`, `5–9`, `10–15` nt) and multiplied by `spacer_mult[spacer]`. Empirical 5-mer log-odds against upstream nucleotide composition `p_up` are blended with a 16S rRNA anti-SD (`3'-UCCUCCACUAU-5'`) template (`prior_n = 28` cellular, `18` viral). When canonical SD fraction $< 16\%$ (`tot.n_start_genes >= 35`), the anti-SD prior is automatically dampened (`sd_tmpl_scale = 0.22`) so leaderless archaea do not chase random purine tracts. When $\ge 25$ SD genes are observed, `spacer_mult[2..15]` is updated toward the organism's empirical ribosome-binding spacer distribution.
  2. **Archaeal Group-D Leaderless Promoter (`prom_ll`)**: Scans `[-36..-23]` upstream 5-mers for TATA-box enrichment (peaking at `[-33..-27]` upstream of leaderless transcripts, weighted by adaptive `leaderless_weight` up to `0.95`).
  3. **Bacterial Group-C Leaderless `-10` Pribnow Box (`is_pribnow_hexamer`)**: Detects `TANNNT` hexamers (with $\ge 1$ middle `A/T`) at `[-15..-10]` (`4–9` nt spacer upstream of leaderless Actinobacterial starts), activating `pribnow_bonus` only when empirical frequency exceeds $1.8\times$ the local upstream null rate across $\ge 8$ genes.
  4. **Start-Codon Weights, Context PWM (`[-18..+14]`), & Sample-Size Shrinkage**: Learns `ATG`/`GTG`/`TTG` log-odds (`start_w[3]`) and a 33-position nucleotide PWM around the start codon (`[-18..+14]` excluding `0..2`). On phages, `min_gtg`, `min_ttg`, and `no_motif_penalty` smoothly interpolate with `tot.n_start_genes` over `[42, 72]`, preserving tight overlapping `GTG`/`TTG` starts on ~40 kb phages while suppressing false starts on ~100 kb phages. A bounded zero-ceiling N-terminal truncation penalty (`trunc_pen = tr_rate * clamp(max_closed_len - len, 0, max_tr)`) resolves competing starts without inflating short orphan scores. Both the top-scoring candidates and the highest-`st_sc` candidate (`best_st_idx`) per ORF are passed to Contig DP.

### 2.4 Short Contigs, Mixed Metagenomes, Partial Genes, & Contig Interval DP

- **Metagenome Mode Detection & 20-Bin Gaussian-Kernel EM**:
  Triggered automatically when `(max_ctg_len <= 3000 && contigs.size() >= 60)`, `(total_bp >= 3.5 Mb && max_ctg_len <= 45 kb && contigs.size() >= 105)`, or `(total_bp >= 2.5 Mb && contigs.size() >= 120 && gc_std >= 0.055)`. Twenty GC models spanning $[18\%, 76\%]$ are initialized from `PRIOR_CACHE` (`CODE_11`). Across 2 EM passes, each contig is decoded under its nearest GC-bin model, and each bin $b$ is retrained in parallel using Gaussian kernel weights $w_{c,b} = \exp(-\frac{1}{2}((\text{GC}_c - \mu_b)/0.036)^2)$ (`|diff| <= 2.6`) whenever total weighted sequence $\ge 20~\text{kb}$; sparser GC bins retain their analytical Muto–Osawa prior.
- **Partial Boundary Genes**:
  ORFs truncated at contig boundaries are trimmed to whole codons (`(right - left + 1) % 3 == 0`) and scored with calibrated boundary penalties (`open_5p` closed-3' $\ge 90~\text{bp}$ with `edge_pen = 1.98 + 2.20 * ((162 - len)/72)^2` for $L < 162$; `open_3p` closed-5' $\ge 84~\text{bp}$; double-open $\ge 96~\text{bp}$), recovering `cds5p` genes on 300–1,500 bp fragments without boundary false-positive inflation.
- **Exact 6-Frame Contig Interval DP (`run_contig_dp_ws`)**:
  Candidates across all 6 frames are sorted by `(right, left, -total_sc, strand, orf_id)` and solved in $O(N \log N)$ via binary-searched prefix maxima (`far_r = left - 1 - NEAR_GAP`) plus explicit local neighbor transitions:
  - Rewards canonical `1 bp` (`TGATG`) and `4 bp` (`ATGA`) same-strand translational coupling (`+1.45`) and `<= 8 bp` overlaps (`+0.45`) when both neighbors carry positive coding and start support (`coding_sc >= 0` and `coding_sc + 0.30 * start_sc >= 0.65`), as well as close co-directional operon spacing (`<= 25 bp` cellular, `<= 65 bp` viral).
  - Applies linear per-base overlap penalties beyond coupling distance (`-0.054 * ov` cellular / `-0.047 * ov` viral same-strand up to `84`/`105 bp`; `-0.070 * ov` convergent `+`/`-` up to `80 bp`; `-0.160 * ov` divergent `-`/`+` up to `28 bp`), enforces a fractional overlap cap (`frac_ov_mult * min(len_i, len_j) + 8`), and deduplicates 3' ends.

### 2.5 Automatic Genetic Code Detection (`detect_best_genetic_code`)

For non-metagenome inputs ($\ge 15~\text{kb}$), CodonPrism evaluates `CODE_11` (`TAA, TAG, TGA`), `CODE_4_25` (`TGA` reassigned to sense: Mollicutes Code 4 `TGA`$\to$Trp and CPR Gracilibacteria/Absconditabacteria Code 25 `TGA`$\to$Gly, which share identical stop sets `{TAA, TAG}`), and `CODE_15` (`TAG` reassigned to sense in Crassvirales phages, stops `{TAA, TGA}`):

- On genomes $> 1.65~\text{Mb}$, a deterministic `650 kb` prefix (~580+ genes) is screened across 3 OpenMP threads; on genomes $\le 1.65~\text{Mb}$, full Pass-1 predictions from `code_preds[best_code]` are reused directly for `iter = 0` training, eliminating a redundant whole-genome DP pass.
- For each candidate reassigned codon (`TGA` or `TAG`), `evaluate_genetic_code` counts **verified in-frame readthroughs**: internal occurrences sitting $\ge 60~\text{bp}$ from both ends of predicted genes ($\ge 240~\text{bp}$) whose upstream `54 bp` and downstream `54 bp` windows both achieve $> +0.4$ coding log-odds in the same frame.
- Reassignment is selected only when `verified_readthroughs >= 10`, verified fraction $\ge 45\%$ (guarding Code-11 genomes with $> 89.5\%$ baseline density unless $\Delta\text{density} \ge +1.8\%$), and either:
  1. **Genome-wide reassignment** (Mollicutes, CPR, full-genome Crassvirales): $\Delta\text{density} \ge +4.5\%$ and $\Delta\text{DP/kb} \ge +1.6$; or
  2. **Modular viral reassignment** (Crassvirales phages that recode `TAG` primarily across their late structural gene module): $\Delta\text{density} \ge +1.6\%$, verified fraction $\ge 55\%$, verified readthrough density $\ge 0.14/\text{kb}$, $\Delta\text{DP/kb} \ge +1.8$, and mean closed-gene length increase $\ge +10\%$.

### 2.6 CPU Multi-Threading & Determinism

- **Single / Few-Contig Genomes (`contigs.size() < 4`)**: Parallelizes FASTA 2-bit reverse-complementing, 3-code screening (`num_threads(3)`), chunked `double` prefix-sum scans (`build_strand_scratch` across up to 8 threads for contigs $\ge 250~\text{kb}$), 6-frame candidate extraction (`cands_sf[6]` across 6 threads for contigs $\ge 180~\text{kb}$), and training gene accumulation (`refs.size() >= 256`).
- **Multi-Contig Drafts & Metagenomes (`contigs.size() >= 4`)**: Parallelizes across contigs via `schedule(dynamic)` / `schedule(dynamic, 16)` with per-thread reusable `DPWorkspace` arenas (zero per-ORF heap allocations) and parallelizes the 20 metagenome GC-bin EM updates.
- **Exact Thread Determinism**: Verified **100% byte-for-byte identical** GFF3 output across `1`, `4`, and `8` threads on single chromosomes, genetic code 4 genomes, multi-contig archaea, 11 Mb fragmented metagenomes, and 9,500-contig short metagenomes.

---

## 3. Actual Development Measurements & Engineering Tradeoffs

All accuracy metrics below were computed with the official `../score.py` scorer; wall-clock times (median across runs of `genecaller/run.sh` including training and I/O) and peak resident set size (`Maximum resident set size` via `/usr/bin/time -v`) were measured at **8 CPU threads** on this development environment.

### 3.1 Official `dev/mini` Benchmark (`../dev/mini/i01..i05`)

| Item | Organism / Regime | Size (GC) | F1 | Precision | Recall | Start Acc | Wrong-End | Shadow | Orphan | Wall Time | Peak RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `i01` | Archaeon (1 contig, TATA + SD) | 669.4 kb (24.6%) | **0.9896** | 0.9890 | 0.9903 | 0.9233 | 0.0000 | 0.0000 | 0.0110 | 123.2 ms | 132.4 MiB |
| `i02` | Bacterium (3 contigs, Code 11) | 656.5 kb (26.4%) | **0.9914** | 0.9880 | 0.9948 | 0.9094 | 0.0000 | 0.0017 | 0.0103 | 138.3 ms | 126.8 MiB |
| `i03` | Mollicute (1 contig, **Code 4**) | 580.0 kb (31.7%) | **0.9823** | 0.9728 | 0.9921 | 0.9260 | 0.0039 | 0.0156 | 0.0078 | 128.1 ms | 115.9 MiB |
| `i04` | T7-like Phage (1 contig) | 39.9 kb (48.4%) | **0.9630** | 1.0000 | 0.9286 | 0.9231 | 0.0000 | 0.0000 | 0.0000 | 22.9 ms | 17.2 MiB |
| `i05` | phiX174 Microvirus (1 contig) | 5.4 kb (44.8%) | **0.8571** | 1.0000 | 0.7500 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 14.7 ms | 7.8 MiB |
| **Mean / Total** | **`dev/mini` (5 items)** | **1.95 Mb** | **0.9567** | **0.9899** | **0.9312** | **0.9364** | **0.0008** | **0.0035** | **0.0058** | **0.427 s** | **132.4 MiB** |

### 3.2 Synthetic Multi-Regime & Full-Scale Stress Benchmarks (Derived Strictly from `dev/mini`)

To test regimes present in the hidden benchmark (high-GC chromosomes with verified starts, leaderless archaea/Actinobacteria, mixed metagenomes, ultra-short fragments, multi-contig Code 25 CPR, and modular Code 15 Crassvirales), synthetic suites were constructed in `eval_bench.py` and `tmp_eval/stress_and_fuzz.py` strictly by synonymously recoding, concatenating, or slicing `../dev/mini/i01..i04`:

| Suite / Scale Target | Description | F1 | Precision | Recall | Start Acc (`ExpSt`) | Shadow | Wall Time (8t) | Peak RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `synth_halo_arch` | 3.37 Mb High-GC Archaeon + 42%-GC Island + Plasmid (4 ctgs) | **0.9900** | 0.9963 | 0.9839 | 0.9235 (**0.9407**) | 0.0037 | 0.710 s | 743.9 MiB |
| `synth_actinobac` | 3.94 Mb High-GC Group-C Leaderless `TANNNT` + SD Bacterium | **0.9991** | 1.0000 | 0.9981 | 0.9543 (**0.9718**) | 0.0000 | 0.719 s | 458.0 MiB |
| `synth_frag4` | 11.0 Mb Mixed Fragmented Metagenome (1–30 kb, 4 GC regimes) | **0.9883** | 0.9891 | 0.9875 | 0.9038 | 0.0053 | 0.228 s | 64.1 MiB |
| `synth_short12` | 8.5 Mb Very Short Contigs (300–1,500 bp, 12 GC regimes, ~9.5k ctgs) | **0.9630** | 0.9842 | 0.9427 | 0.8589 | 0.0105 | 0.161 s | 39.8 MiB |
| `synth_cpr_draft` | ~1.1 Mb CPR Drafts (30-ctg & 98-ctg Code 25 + Code 11 control) | **0.9878** | 0.9836 | 0.9920 | 0.9034 | 0.0080 | 0.388 s | 145.0 MiB |
| `synth_crass_mix` | ~120 kb Crassvirales (Full Code 15, 45%-Module Code 15, Code 11) | **0.9381** | 0.9785 | 0.9012 | 0.8953 | 0.0000 | 0.109 s | 31.4 MiB |
| **Scale: 6.0 Mb** | Single-Contig Complete Bacterial Chromosome (4,895 CDSs) | — | — | — | — | — | **1.104 s** (5.4 Mb/s) | **692.2 MiB** |
| **Scale: 20.0 Mb** | Fragmented Metagenome (1,349 contigs, 1–30 kb, 19,960 CDSs) | — | — | — | — | — | **0.406 s** (49.3 Mb/s) | **93.4 MiB** |
| **Scale: 10.0 Mb** | Short-Contig Metagenome (11,176 contigs, 300–1.5 kb, 17,062 CDSs) | — | — | — | — | — | **0.217 s** (46.2 Mb/s) | **43.9 MiB** |
| **Scale: 170 kb** | Large Phage Genome (1 contig, 221 CDSs) | — | — | — | — | — | **0.050 s** (3.4 Mb/s) | **38.7 MiB** |

### 3.3 Measured Tradeoffs Explored During Development

1. **Pass-1 54-bp 5' Trim vs. 12-bp Trim**: Skipping 54 bp on Pass-1 genes with competing starts sacrificed ~6% of training codons on ambiguous genes but eliminated upstream intergenic hexamer contamination, raising `cr_std` F1 from `0.9245` to `0.9434` (`P = 1.0000`) and improving phage start accuracy by `+5.6%`.
2. **Sample-Size Shrinkage on Phage `GTG`/`TTG` Starts**: Fixed permissive `GTG`/`TTG` floors rescued tight overlapping phage genes on 40 kb `i04` (`52/56` recall, `P = 1.0000`) but introduced shadow/orphan FPs on 120 kb phages; scaling `min_gtg`/`min_ttg` over `tot.n_start_genes` $\in [42, 72]$ preserved `0.9630` F1 on `i04` while lifting `synth_crass_mix` precision from `0.958` to `0.9785` (`0.0000` shadow rate).
3. **Rejected Transmembrane Hydrophobic Codon Prior**: An experimental log-odds boost for hydrophobic amino-acid tracts (`TTT/TTA/ATT/ATA/GTG`) designed to rescue short phage lysis peptides increased AT-rich non-coding orphan false positives on `i01`/`i02` (`F1` dropped by `-0.005`) and was removed completely in favor of the GLR-calibrated coding + operon-coupling model.
4. **Memory vs. Numerical Precision (`double` Prefix Arrays)**: Using `double` (8-byte) instead of `float` (4-byte) prefix sums increases peak RSS on a single `6.0 Mb` chromosome to `~692 MiB` (~1% of the 64 GiB budget), but prevents catastrophic floating-point cancellation across million-base cumulative sums and keeps 6 Mb runtime at `1.10s`.

---

## 4. Known Limitations

1. **Completely Nested Out-of-Frame Overlapping Viral Genes**: Because Contig DP caps pairwise gene overlaps at a fraction of the shorter gene (`0.30` cellular, `0.52–0.55` viral) to prevent pervasive shadow false positives, genes wholly embedded inside a longer host gene in another reading frame—such as phiX174 internal genes *B* and *E* (`2/8` missed in `i05`, `P = 1.0000`) and T7 internal genes *18.7* and *19.2* (`i04`)—are not called.
2. **Ultra-Rare Initiation Codons & Translational Exceptions**: Candidate closed starts are restricted to canonical `ATG`, `GTG`, and `TTG`; rare `ATT`, `ATA`, or `CTG` starts default to the nearest in-frame canonical start (affecting start accuracy only, not 3'-end F1). Programmed ribosomal frameshifts, inteins/introns, and origin-wrapping circular genes are not spliced (these are excluded from scoring by the benchmark specification).
3. **Genetic Code Reassignment in Highly Fragmented Metagenomes**: Metagenome mode decodes under `CODE_11` across all 20 GC bins because individual 300–3,000 bp contigs lack sufficient in-frame stop readthrough counts to reliably separate Code 4/15/25 organisms from frameshifted pseudogenes in mixed communities. Single-organism draft assemblies up to 104 contigs (including fragmented CPR genomes) remain in single-genome mode and automatically detect Code 4/25 or Code 15.

---

## 5. Exact Commands Run

```bash
# 1. Clean offline build inside a fresh copy of genecaller/
mkdir -p tmp_eval && rm -rf tmp_eval/genecaller_copy
cp -r genecaller tmp_eval/genecaller_copy
./tmp_eval/genecaller_copy/build.sh

# 2. Run CodonPrism on a single FASTA input at 8 CPU threads
./tmp_eval/genecaller_copy/run.sh ../dev/mini/i01/genome.fna tmp_eval/i01.gff3 8

# 3. Score dev/mini predictions with the official scorer
mkdir -p tmp_eval/dev_preds/i01
./tmp_eval/genecaller_copy/run.sh ../dev/mini/i01/genome.fna tmp_eval/dev_preds/i01/out.gff3 8
python3 -c 'import pathlib, sys; sys.path.insert(0, ".."); import score; print(score.score_one(pathlib.Path("../dev/mini"), pathlib.Path("tmp_eval/dev_preds"), pathlib.Path("../dev/mini"), "i01"))'

# 4. Run full dev/mini + 6 synthetic multi-regime benchmark suites
python3 eval_bench.py

# 5. Compile with AddressSanitizer + UndefinedBehaviorSanitizer and run 12-case FASTA fuzzing,
#    1/4/8-thread byte-level determinism checks, and max-scale /usr/bin/time -v RSS benchmarks
g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fopenmp genecaller/src/codonprism.cpp -o tmp_eval/codonprism_san
python3 tmp_eval/stress_and_fuzz.py
```

---

## 6. Research References

1. **Muto, A. & Osawa, S. (1987).** The guanine and cytosine content of genomic DNA and bacterial evolution. *PNAS*, 84(1), 166–169. (Linear positional $\text{GC}_1, \text{GC}_2, \text{GC}_3$ conservation across prokaryotic GC content.)
2. **Shepherd, J. C. W. (1981).** Method to determine the reading frame of a protein from the purine/pyrimidine genome sequence and its possible evolutionary justification. *PNAS*, 78(3), 1596–1600. (Universal $\text{RNY}$ 3-base periodicity.)
3. **Besemer, J. & Borodovsky, M. (1999).** Heuristic approach to deriving models for gene finding. *Nucleic Acids Research*, 27(19), 3911–3920. (GC-parameterized heuristic Markov initialization for short sequences and self-training EM.)
4. **Hyatt, D., Chen, G.-L., LoCascio, P. F., Land, M. L., Larimer, F. W., & Hauser, L. J. (2010).** Prodigal: prokaryotic gene recognition and translation initiation site identification. *BMC Bioinformatics*, 11, 119. (Dicodon scoring, RBS spacer/motif binning, and unambiguous-start training concepts.)
5. **Hyatt, D., LoCascio, P. F., Hauser, L. J., & Uberbacher, E. C. (2012).** Gene and translation initiation site prediction in metagenomic sequences. *Bioinformatics*, 28(17), 2223–2230. (GC-clustered models and partial boundary gene scoring on fragmented contigs.)
6. **Lomsadze, A., Gemayel, K., Tang, S., & Borodovsky, M. (2018).** Modeling leaderless transcription and atypical genes results in more accurate gene prediction in prokaryotes. *Genome Research*, 28(7), 1079–1089. (Group-D archaeal leaderless TATA box at `[-33..-26]` and Group-C Actinobacterial leaderless `-10` `TANNNT` promoter motifs, plus HGT atypical gene modeling.)
7. **Aivaliotis, M., et al. (2007).** Large-scale identification of N-terminal peptides in the halophilic archaea *Halobacterium salinarum* and *Natronomonas pharaonis*. *Journal of Proteome Research*, 6(6), 2195–2204. (Experimental N-terminal proteomics of high-GC leaderless halophilic archaea.)
8. **McNair, K., Zhou, C., Dinsdale, E. A., Souza, B., & Edwards, R. A. (2019).** PHANOTATE: a novel approach to gene identification in phage genomes. *Bioinformatics*, 35(22), 4537–4542. (Compact phage operon packing, translational coupling, and stop-free ORF survival statistics.)
9. **Yutin, N., et al. (2021)** & **Peters, S. L., et al. (2022).** Analysis of *Crassvirales* bacteriophages and stop-codon reassignment (`TAG` and `TGA` readthrough across viral structural modules). *Nature Communications* / *Nature Microbiology*.
