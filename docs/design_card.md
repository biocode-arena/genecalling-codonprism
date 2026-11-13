# Design card: codonprism (genecalling)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| pyrodigal-gv | 0.000 | 0.000 |
| metagenemark2 | 0.648 | 0.542 |
| pyrodigal-meta | 0.772 | 0.667 |
| pyrodigal | 0.846 | 0.847 |
| fraggenescan | 0.498 | 0.361 |
| prodigal | 0.804 | 0.792 |
| phanotate | 0.553 | 0.472 |
| glimmer3 | 0.547 | 0.431 |
| balrog | 0.478 | 0.458 |

pyrodigal explains the largest share of this tool's components alone (0.847).

## Outside the library

RUS is 0.056: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 6 unmapped items as explained gives RUS 0.042; counting them as unexplained gives 0.256.

The reference tools score 0.000 to 0.500 against each other; this tool is within that range. Leave-one-out RUS of each reference, scored against the other references: pyrodigal-gv 0.000, metagenemark2 0.056, pyrodigal-meta 0.000, pyrodigal 0.000, fraggenescan 0.000, prodigal 0.000, phanotate 0.333, glimmer3 0.250, balrog 0.500. Each reference is scored against the other 8 references and this tool against all 9, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.056, related_in_field 0.000, textbook 0.000, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Components that no reference tool explains:

| Slot | Concept | Prior-art tier | Basis | Evidence |
|---|---|---|---|---|
| model_training | `model_training/self_training_on_input/heuristic_seed_model/unlisted` | published_in_field | GeneMarkS starts from heuristic Markov models of coding and non-coding regions and GeneMarkS-2 uses only its heuristic models in the first iteration, before the species-specific model exists. | src/codonprism.cpp:123-123; src/codonprism.cpp:157-157; src/codonprism.cpp:1938-1938; src/codonprism.cpp:1920-1920 |

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| candidate_generation | After scoring, retain a limited set of starts per ORF and additionally preserve a sufficiently supported initiation-best start. | no family/method fits: score-based candidate-start pruning changes the examined set but is neither ORF enumeration itself nor final overlap selection |
| model_training | Mixed inputs retrain GC-centered models with fixed Gaussian contig weights. | no family/method fits: cluster_then_retrain specifies grouping by likely source organism, whereas the extraction establishes only overlapping fixed GC kernels, without organism assignments or posterior clustering |
| coding_model | Subtract a local GC-composition null adjustment from the coding score. | no family/method fits: this is a composition-mismatch correction, not codon-position GC preference |
| coding_model | Combine trained and analytical coding scores by log-sum-exp, with conditional local-GC rescoring of the analytical component. | no family/method fits: combining whole-candidate models and locally rescuing their scores is not interpolation of Markov context orders or selection of one model |
| coding_model | Penalize weak frame discrimination using competing full-span and split-half reading-frame scores. | no family/method fits: comparative reading-frame score penalties are not an available coding-model method |
| translation_initiation | Penalize later candidate starts according to the amount of upstream ORF sequence they truncate. | no family/method fits: a relative start-truncation penalty is neither a start-codon weight, upstream signal model nor trained start-site classifier |

Slots in which the mapping found no component: auxiliary_evidence.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6-astra, prompt version extraction_v2, 213 anchors checked against the source.
- Mapper: gpt-6.1, prompt version mapping_v2.
- Ontology: ontology_v1.yaml, version 1, sha256 2992184645c8.
- Reference library: genecalling_sota_v1 (pyrodigal-gv, metagenemark2, pyrodigal-meta, pyrodigal, fraggenescan, prodigal, phanotate, glimmer3, balrog).
- Prior-art file: prior_art_v1.yaml, version 1, status draft.
