# Choosing a tokenizer for lattice’s first decoder

**Recommendation.** Keep D7 and 8,192 total rows for the first 200M-target English run. This is the largest candidate that fits within the [pretraining plan](../adr/INDEX.md#pretraining-plan-labels)’s 10,131,968 parameters with the specified body. It covers 6.92% more text per context than 4,096 on the probe (44,690 / 41,798 − 1). The 4,096 option is the serious challenger on compute. The probe measures compression. Model quality remains untested.

## Parameter and text budgets

The [pretraining plan](../adr/INDEX.md#pretraining-plan-labels) §2a supplies the shape and target budget. With width 256, the body has 10 × (4 × 256² + 3 × 256 × 704 + 2 × 256 + 2 × 64) + 256 = 8,034,816 parameters. One tied matrix costs E = 256V, total N = 8,034,816 + E. The head still computes V logits per position. The fixed-budget column uses exactly 10,000,000. Holding that total fixed would require resizing the body.

|      V |         E |          N |    E/N |  E/10M | English B/token [1] / [2] | Alice tokens | Alice tokens/B | MB at 200M |
| -----: | --------: | ---------: | -----: | -----: | ------------------------: | -----------: | -------------: | ---------: |
|    260 |    66,560 |  8,101,376 |  0.82% |  0.67% |         1 by construction |      150,291 |        1.00000 |      200.0 |
|  4,096 | 1,048,576 |  9,083,392 | 11.54% | 10.49% |             3.196 / 3.296 |       44,690 |        0.29736 |      672.6 |
|  8,192 | 2,097,152 | 10,131,968 | 20.70% | 20.97% |             3.430 / 3.710 |       41,798 |        0.27811 |      719.1 |
| 16,384 | 4,194,304 | 12,229,120 | 34.30% | 41.94% |             3.632 / 4.090 |       39,766 |        0.26459 |      755.9 |
| 32,768 | 8,388,608 | 16,423,424 | 51.08% | 83.89% |             3.760 / 4.361 |       38,284 |        0.25473 |      785.1 |

[1] Stanley Jacob, [Language Models from Scratch](https://www.stanleyjacob.dev/classes/language-models-from-scratch), vocabulary-size table, held-out English after 8.1 MB of prose. [2] [Dive into Deep Learning §20.6.3](https://d2l.ai/chapter_lm-data/tokenizers.html), English FineWeb-Edu prefix sweep, 9,566 documents, about 46 MB. These are two external scenarios with different fits. At 8,192 they imply 1/3.430 to 1/3.710 ≈ 0.292 to 0.270 tokens/byte and 686 to 742 decimal MB. They do not bound other corpora.

Alice columns are independent observations below. For t text IDs over B bytes, r = t/B, bytes per token = 1/r and 200M ordinary tokens cover 200/r MB. With D1/D2’s within-window shift, 200M valid targets require ceil(200M/1,023) = 195,504 full windows, or 200,196,096 stream positions before any dropped tail. The final window scores 431 labels. EOT uses positions. Subtract scored controls before projecting scored text, and count actual scored byte spans for evaluation.

## What the alternatives buy

For a controlled segmentation comparison I held the split and 8,188 ordinary entries fixed (8,192 − 4). All three compressed methods therefore cost 2,097,152 tied weights. The plain byte baseline needs only 256 + 4 rows.

| Alice segmentation                 |       t |     t/B | 200/r MB |
| ---------------------------------- | ------: | ------: | -------: |
| One ID per byte                    | 150,291 | 1.00000 |    200.0 |
| Ranked byte BPE                    |  41,798 | 0.27811 |    719.1 |
| Unigram scoring on this dictionary |  42,210 | 0.28086 |    712.1 |
| Minimum tokens on this dictionary  |  41,537 | 0.27638 |    723.6 |

- **BPE and bytes.** Wang, Cho & Gu [arXiv:1909.03341](https://arxiv.org/abs/1909.03341), Tables 4–5 and the paragraph defining “+”, report 143 bytes versus 36 tokens for 8K BBPE per English source training sentence. With Bi-GRU contextualization, raw bytes score 26.59 BLEU at 45M versus 27.08 at 47M for 4K BBPE on En→De. Translation is indirect evidence. At closer scale, [arXiv:2608.28151](https://arxiv.org/abs/2608.28151), abstract sentences 3–5, tests 3.1M and 10.6M bodies on 200M tokens. Sharing across vocabulary caps trails fixed specialists by 2.96% in bits/byte at 8K. This supports testing a fixed cap and leaves the best size open.
- **Unigram.** Kudo [arXiv:1804.10959](https://arxiv.org/abs/1804.10959) §3.2 eqs. 6–7 gives the product score and Viterbi choice. Kudo & Richardson [arXiv:1808.06226](https://arxiv.org/abs/1808.06226) §3.4 (default normalization sentence) and §4.1 Table 1 report default NFKC and 8K shared En→Ja BLEU 21.62 from raw text versus 20.86 with pre-splitting. In [2] §20.6.2, 7.3M models, V=16,384, seed 0, 100 multilingual held-out documents, SentencePiece unigram gets 3.9874 B/token (0.25079 tokens/B, 797.5 MB) and 1.9416 bits/B versus SentencePiece BPE’s 1.9378. A true SentencePiece fit would need its own learned scores and lossless normalization policy. The Alice proxy uses uniform initial probabilities, ten weighted forward-backward EM iterations with one pseudocount per ordinary entry per iteration, then maximum-product segmentation per piece. It isolates scoring. SentencePiece itself was NOT RUN.
- **PathPiece.** Schmidt et al. [arXiv:2402.18376](https://arxiv.org/abs/2402.18376), Algorithm 1 and Table 1, 350M models, 32,768 column, FirstSpace. PathPiece-L initialized from BPE scores 49.3% across ten tasks, standard BPE 49.0%, and shortest segmentation directly on the BPE vocabulary 45.6%. No matched 10M result found. Our proxy uses d[0]=0 and d[j]=min(d[i]+1) over vocabulary spans [i,j) within each piece. It saves only 261/41,798 = 0.62% of IDs and requires a different serving algorithm.

## Reproducible probe

GitHub blobs checked at the linked revisions. Take inclusive one-based lines after CRLF→LF, retaining the last LF. Treat each extract as one document.

| Use   | GITenberg text                                                                                                                                              |      Lines | UTF-8 bytes |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------: | ----------: |
| Fit   | [War and Peace](https://github.com/GITenberg/War-and-Peace_2600/blob/fa22ab90f00f627e83d14acabe32d91602d2365d/2600-0.txt)                                   | 837–65,690 |   3,267,465 |
| Fit   | [Pride and Prejudice](https://github.com/GITenberg/Pride-and-Prejudice_1342/blob/81db45c9c48c592f0b77f01fc59e677ad0a5634e/1342-0.txt)                       |  38–13,061 |     691,804 |
| Score | [Alice’s Adventures in Wonderland](https://github.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/blob/7f18748e114b994d5d9454d5793581bc0b9cf9d7/11-0.txt) |   41–3,368 |     150,291 |

Independent V8 calculation using the ADR pattern with explicit ASCII contraction case pairs, Unicode White_Space and unmatched-scalar preservation. An independent branch-by-branch scanner gave identical piece histograms on all three documents. Counted 29,782 unique training pieces spanning 241,383 distinct-piece bytes. Trained to 32,768 by the ADR tie rule, evaluated each prefix by ranked replay, no controls. Reversing the unique-piece order reproduced every rank and identical 8K JSON bytes. The 234,324-byte reference SHA-256 is `84482028dfa80a0b98144f911eb668f63897b9f7bdaeab45b3e22f1306357655`. Independent JSON parsing checked dense IDs and parent closure. Replaying from JSON reproduced 41,798. The reference also round-tripped literal controls, combining marks, unusual Unicode, runs of 65,537 spaces or letters and the raw 0–255 byte sequence. These are candidate test vectors. Rust parity is NOT RUN.

**Research only.** War and Peace credits translators at line 14, outside D1’s original-English proposal. Dropping it and fitting on Pride and Prejudice alone changed 8K to 48,583 Alice tokens (0.32326 tokens/B, 618.7 MB). This sensitivity is why the production estimate needs a new fit on approved train families. Exclude all probe families from the sealed test.

## Reversal rule

With the 6N matrix-work approximation in [2] §20.6.3, the 8K/4K work-per-byte ratio is (10,131,968 × 41,798)/(9,083,392 × 44,690) = 1.043. D2’s ADR-115 includes head replay and square attention. X(V) = 6 × 8,028,160 + 8 × 256V + 12 × 10 × 256 × 1,024 matrix FLOPs/position, where 8,028,160 excludes 10 × (512 + 128) + 256 scale parameters from the body. This gives (96,403,456 × 41,798)/(88,014,848 × 44,690) = 1.024 before packing. Neither proxy measures device time.

Compare 4K and 8K on identical train families with paired seeds. Record validation curves at equal device time and time to matched quality. Precommit scored validation spans with common token boundaries and identical preceding text that fits both contexts. Publish omitted bytes. Choose 4K if it matches or improves text bits/byte at lower cost, or if the approved corpus runs short at 8K but suffices at 4K. Reopen larger sizes only with a revised parameter budget and measured gains. Keep test sealed.
