# NAPKIN Public-Domain Long-Context Benchmark Corpus

`public_domain_scientific_prose.txt` contains unwrapped, continuous English scientific and expository prose
from four worldwide **Public Domain** works (1859–1920), trimmed strictly to authorial chapters (no external
headers/footers, tables of contents, footnotes, page indexes, or 70-column hard line wraps) for clean
redistribution under Apache License 2.0:

| Work | Year | Paragraphs | Words |
| :--- | :---: | :---: | :---: |
| Albert Einstein — Relativity: The Special and General Theory | 1920 | `294` | `29,035` |
| Nikola Tesla — Experiments with Alternate Currents of High Potential and High Frequency | 1892 | `249` | `36,746` |
| Michael Faraday — The Chemical History of a Candle | 1861 | `127` | `29,926` |
| Charles Darwin — On the Origin of Species | 1859 | `689` | `149,027` |

- **Total Corpus Size:** `1,359` paragraphs · `244,734` words · `1,431,978` bytes
- **SHA-256:** `6fe20035d766cd4184ec8359bf83f5fd2ce8fb4c27ea434f23fb1b5466d2a719`
- **Zero Task Overlap:** Verified zero occurrences of `SQL`, `B-Tree`, `Write-Ahead Logging`, `ACID`, `Java`, or any benchmark class identifier so `Prompt Lookup` never matches background context.
- **Slicing Discipline:** In `cold` mode, each `(mode, temperature, batch, context, workload, trial, slot)` request selects a distinct deterministic paragraph offset and prepends a unique opening session header (`cached_tokens = 0` asserted on engine completion). In `warm` Radix mode, slots within a cell share the same contiguous passage so `2,048`-token Radix checkpoints are genuinely exercised.
