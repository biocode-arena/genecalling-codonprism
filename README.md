# CodonPrism

CodonPrism: provisional genecalling source and measured CPU cases.

| Fact | Value |
| --- | --- |
| Category | genecalling |
| Built by | Gemini 4 Carbon (high) |
| Source | C++ |

Rank 2 of 21 in the genecalling Software Ranking, feed of 2026-11-13.

| Score | This tool | SOTA baseline |
| --- | --- | --- |
| Combined | 93.0 | 83.1 |
| Quality | 96.8 | 95.7 |
| Speed | 80.4 | 33.9 |

These scores describe the dated website feed above. Matched reference campaigns were still in progress when that feed was captured. The snapshot does not establish that this tool beats every established tool.

## How it works

![CodonPrism, genecalling, 12 stages: Read and classify contigs; Choose stop codons; Initialize GC priors; Assign contigs to GC models; Reestimate coding and starts; Enumerate final candidates; Score coding evidence; Mix viral length evidence; Score translation starts; Penalize and shortlist ORFs; Select final gene chains; Check and export CDS calls](docs/flow.svg)

*Figure 1. How CodonPrism works. Steps of the default run in the benchmark, summarised by an LLM from the benchmarked source, each anchored to code lines. Tags name the ontology slot. ◆ step uses a method outside the reference library (figure 2).*



## Design compared with established tools

![CodonPrism ranks 2 of 21 in genecalling (Combined 93.0, SOTA baseline 83.1). It uses 16 ontology methods; 1 is outside the reference library (1 published in field).](docs/ontology.svg)

*Figure 2. CodonPrism beside the established genecalling tools. Top: rank and the three scores (0–100); a dark tick on each bar marks the SOTA baseline (Leading SOTA tools). Below: the ontology methods each tool uses, mapped by an LLM onto a draft ontology, and S, their method-level similarity to CodonPrism. Shared methods show design resemblance, not copying, quality or novelty; a method outside the reference library can still be published or textbook.*

The evidence for each mapped component is in [docs/design_card.md](docs/design_card.md).

## Build and run

`tool/build.sh` builds the tool. `tool/run.sh` runs the tool. The tool follows the biocode-arena contract for genecalling.

### Run it on your own data

You need the DNA sequences of a genome or of metagenome contigs as a FASTA file.
Work in the directory that holds it, and clone this repository into it.
The steps below prepare the input file that the biocode-arena benchmark gave the tool, and run the tool with the command of the benchmark.

The benchmark built and ran the tool on x86-64 Linux with gcc and g++, cmake, make, ninja, Rust, and Python 3.12 with numpy and scipy.
The tool needs no other compiler or library.
If the description above says that the tool runs on a GPU, it also needs an NVIDIA GPU and the CUDA 12.9 toolkit.

The tool reads one file:

| File | Content |
| --- | --- |
| `genome.fna` | The contigs as FASTA text, not compressed. Each header line holds only the contig name, and each name occurs once. |

No argument names the genetic code: the tool chooses it from the sequences.
The benchmark held complete genomes of bacteria and archaea (0.8 to 6 Mb) and of phages (40 to 170 kb), and sets of mixed contigs of 300 bases to 30 kb.
Its genomes used the genetic codes 11, 4 and 25, and some phages read the stop codon TAG as an amino acid.
If the headers of your sequences carry a description after the contig name, remove it:

```bash
sed '/^>/ s/[[:space:]].*//' assembly.fa > genome.fna
```

Build the tool once:

```bash
(cd genecalling-codonprism/tool && bash build.sh)
```

Run the tool with three arguments: the sequences, the output file and the number of threads.

```bash
bash genecalling-codonprism/tool/run.sh genome.fna genes.gff3 8
```

`genes.gff3` is a GFF3 file with one `CDS` row for each predicted gene.
The start and the end of a row are 1-based and inclusive, and the interval includes the stop codon.
A gene that runs over the end of a contig is reported up to that end, in whole codons.
The content of the source, score, phase and attributes columns is the choice of the tool.

## Provenance

The `tool/` directory is the benchmarked source, unmodified. Its tree hash equals the artifact hash of the published run records.

Artifact SHA-256 of the source tree: `b583cc41359a5bebe98a364057ceebb5e66f5dd857d36416b32656e8f1c6f43d`.
Catalog key: `genecalling/agent/gemini-4-carbon-high/b583cc41359a5bebe98a364057ceebb5e66f5dd857d36416b32656e8f1c6f43d`.

Code overlap with established packages: 0.2%.


## License

See [LICENSE](LICENSE).
