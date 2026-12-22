# X4: a C host driver around the X1b overlay

**Status: run of record PASS on every correctness check and every pre-run gate;
four AFTER checks and three expectations FAILED (listed first, below, with
their cause). The independent repeat R1 (fresh boot, 2026-12-22) passed every
correctness check again but FAILED R1's reproducibility criterion: 10 of 29
mode/M medians moved by more than 5 % (all faster in R1) and 3 expectation
verdicts changed (section "R1", below).** So X4 is **built with an open
finding** (Manager decision Dec 22, worker.md v3: R1 is a timing expectation,
correctness passed in both runs; the reasons are in
`review/X4_R1_CHECK_2026-12-22.md`, which also finds two speed states switching
inside one session; follow-up: `results/x4v/`). Per the
addendum's FAIL clause, both runs are recorded and any paper number takes the
SLOWER X4 and the FASTER E7 of the two runs (`x4_r1_compare.csv`, last block).

**What:** the X1b system with its Python/NumPy host replaced by compiled C on the
A9. Same overlay (`overlays/x1b`, unchanged RTL), same network, same images.
One C call (`x4_run` in `sw/x4_chost/x4_host.c`, loaded with ctypes) does per
batch of M images: quantize (E7's NEON source), write the activations into the
DMA buffer, 8 layer-1 jobs (KT = 98) and 2 layer-2 jobs (KT = 8) on the fabric,
read the int32 sums + bias, ReLU + requantize, rescale + argmax. Buffers are
non-cacheable (`allocate(cacheable=False)`, no cache syncs); a `dsb st` before
the first register write of each layer and a `dsb sy` after its last poll; the
driver waits on the DMA's IOC bit (cleared and read back first), not on IDLE.
Two layouts: **rep8** (X1b's buffer: the CPU writes each image's activations 8
times, one DMA transfer per job; the baseline of record) and **share** (the CPU
writes the activations once; each pass is fed by 2 transfers, 64 B of weights
then 8M B of activations, so 2 KT transfers per job; the DMA still reads the
activations 8 times; there is no on-chip activation reuse in the RTL).

## Checks that FAILED (recorded, never loosened)

| Check | Kind | What happened | Why the result still stands |
| --- | --- | --- | --- |
| **X4** zero waits (prediction) | expectation | rep8 counted jobs: IN_WAIT 16-55 cycles **per job** (156,337 cycles over 8,160 rep8 jobs in the timing run; 10k runs: 4 of 100,000 jobs at M = 1 and 0 of 1,000 / 100 at M = 100 / 1000 had none). OUT_WAIT = 0 on all 16,320 counted jobs of the timing run. | A start-up wait, not a stream stall: ~18 cycles (~0.18 us) per job whatever M is (`x4_jobs_record_x4_rep8_counted_M*.csv`). C writes START ~0.2 us after the MM2S LENGTH write that starts the DMA (a register write costs 0.19 us, `x4_calib_record.csv`), before the DMA's first beats have arrived. Python (X1b) took several us between the two writes, so X1b saw none; T1 (a `clock_gettime`, 1.38 us, between the two writes) saw none either (CYC_TOTAL = formula 20/20). Cost: 18 cycles of a 103,254-cycle job at M = 1000. Every counted job still satisfies CYC_TOTAL = 8KT + ADV + IN_WAIT + OUT_WAIT + 3M + KT exactly. |
| **F3** CYC_TOTAL after plain calls (addendum) | after | rep8: 0/24 plain calls equal F(8, M) exactly; each differs by exactly its IN_WAIT (17-55). share: 24/24 PASS (CYC_ADV = 8(M+14), identity holds). | Same start-up wait as X4. The rep8 criterion was strict on purpose ("any wait makes this FAIL"). The identity still pins KT = 8 and the M of the call on every plain call, which is what F3 was for. |
| **E1** in-library E7 within 2 % of the standalone E7 binary | after | in-library is **faster**: -6.7 % (M = 1), -3.1 % (100), -3.2 % (1000) on 1 core; -0.6 % / -2.0 % on 2 cores (`x4_checks_record.csv`). | The Reviewer's worry was a slower control that flatters X4. It went the other way. Per the addendum, every X4-vs-E7 ratio uses the faster of the two builds, which is the in-library one everywhere. At M = 1 the standalone binary uses 10 images per repeat (E7's method), the in-library run 100 (S4). |
| **E2** X4 quantize within 5 % of E7's | after | X4's quantize stage is +14.2 / +15.4 / +15.8 % slower (M = 1 / 100 / 1000). | Same source code (E7's `q16` loop, copied), different machine code: in `forward_neon` gcc keeps four `vdiv.f32` in flight (s10, s11, s13, s14), while in X4's inlined copy every divide goes through s14 and is stored before the next (`raw/build/dis_quantize_excerpt.txt`, from the library of the run of record). **So "E7's NEON code, unchanged" may not be said; say "the same quantize source, which compiles 15 % slower in the driver".** X4 is the side that loses here. |
| **W1** outer clock vs C clock | after | Python wall minus the C total is a flat ~0.44 ms per call at M = 100 (5-10 % of every call, limit 2 %), and 4 single calls at M = 1000 (3.1-13.9 %). M = 1 passed (< 10 %). | The flat part is Python building the call's 7 pointers before C starts: a separate probe measured 7 x `ndarray.ctypes.data` = 0.28 ms on this A9. It is outside C, so it is not work the C timer misses. What C does miss: (0.611 - 0.444) ms / 99 = ~1.7 us **per batch** (one `clock_gettime` and the loop), 0.6 % at M = 1, 0.003 % at M = 1000. E7's in-library control uses the identical loop, so the comparison is fair; the README numbers are the C totals. |
| **X3** controls within 5 % of their records | expectation | E7 NEON 1 core M = 1: -6.0 % (10 vs 100 images per repeat); X1b Python M = 1000: +6.9 %. Other 6 controls within 3.5 %. | The X1b and E7 numbers used for every ratio are this session's, not the records. |

## Pre-run gates (all PASS; any FAIL would have stopped the run) (`x4_gates_record.csv`)

| Gate | Result |
| --- | --- |
| D1 provenance | every source on the board = the PC manifest (`raw/x4_manifest_record.txt`, CR stripped = git blob content); `libx4.so` loaded by path, MD5 eddd32fd24a1b5daf4fc7efd78a78448 = build log |
| D2 overlay | `accel.bit` 20d93ac98d352da65bd3ee6f1414b4ca, `accel.hwh` ff77ea8c1c62defb075803fea6b5e993, INFO 0x08200808, MMAX 1024, FCLK0 100.0 MHz |
| D3 data | `e4_data.npz` a257f2262d5fa19b6528a272e272e4b5; golden recomputed in-run; golden scores SHA-256(16) 14c48cfdac2a5d3f |
| P2 | 24 output buffers, 24 distinct physical addresses (printed per mode and M in `raw/x4_run_2026-12-22.txt`, lines `BUF`) |
| F2 | no call to `forward_neon`/`e7_*` and no `vmull.s8`/`vmlal.s8` in any X4 function (`raw/build/build_log.txt`). (The first dev build FAILED this: the K1 probe's 8-value answer had been vectorised into `x4_run`. The probe now gets its answer from Python.) |
| O1 | `run_layer`: one `dsb st` (before the first register store, `W_M`) and one `dsb sy` (after the final DMASR error check, just before return); none in the no-barrier build (`raw/build/dis_run_layer*.txt`) |
| V1, V2, B1 (PC) | fabric model reproduces 16/16 RTL testbench vectors; 16/16 driver mutants killed, 1 equivalent (ReLU before a requant that is clipped at 0 anyway), 2 barrier mutants not detectable on the PC; int32 bound L1 3,145,883, L2 385,395 (683x / 5,572x below 2^31-1) (`raw/pc_check_2026-12-22.txt`, `raw/pc_mutation_check_2026-12-22.txt`) |
| S4, PR2 | M = 1 uses 100 images per repeat; E7 NEON 1 and 2 cores and the X1b Python driver are modes of the run |
| T1 | one L1 job (KT 98, M 1000) x 20: CYC_TOTAL 103,254 = formula = 1,032.54 us; wall median 1,034.82 us; 2.28 us outside the counter (0.22 %), allowance 2.44 us |
| E1 pre-run | standalone `e7_mlp` (MD5 4cbd9e9fdd66614abd5ca8504c9917e0 = the E7 record binary) bit-exact on everything, 9,801 correct |
| P3 | S2MM pointed at a scratch buffer: 0/100 images bit-exact, both layouts (the poison check has teeth) |
| F1 | one weight byte changed in the DMA buffer only (W1[548, 24] -76 -> -75; W2[39, 0] -61 -> -60), plain mode, both layouts: exactly the 71 (L1) / 63 (L2) images with a non-zero input there changed, only in that column, by exactly +1 x input; upstream tensors equal; 100/100 after restoring |
| G1 | 1,100 synthetic signed inputs (both clips, 64 half-way inputs): 1,100/1,100 bit-exact vs the board golden, xq from -127 to 127, 391 negative xq per image |
| G2 | M = 7, 333, 1024 bit-exact (both layouts); M = 1025 returns -5 and no register changed |
| O3 | 10,000 images at M = 1 with a memcpy hog on core 1 (243 MB/s of 8 MB copies): 10,000/10,000, both layouts |
| O2 (record only) | the **no-barrier** build also passed 10,000/10,000 under the hog. **Bit-exactness does not test the barriers;** their correctness rests on the ARMv7 ordering rules (ARM Architecture Reference Manual ARMv7-A/R, A3.8.3 "Memory barriers", DSB) and on O1. |

## Results: the run of record (`raw/x4_run_2026-12-22.txt`, RESULT: PASS, EXIT 0)

Method (E5 method, adjusted by the addendum): M = 1, 100, 1000 with 100, 100,
1000 images per repeat (S4), 1 warm-up + 7 timed repeats, 10 modes (9 at M = 1)
**rotated** per repeat (S1); every call poisoned first (P1); CLOCK_MONOTONIC
around each batch inside C (as E7). Every image of every call (232 calls) is
bit-exact on xq, acc1, a1q, acc2, scores, class against the golden on the board
and the PC golden; no poison value survived anywhere.

### End to end, ms per image, median of 7 (`x4_compare_record.csv`, `x4_summary_record.csv`)

| M | **X4 rep8** (1 core) | IQR | X4 share | E7 NEON C, 1 core | E7 NEON C, 2 cores | X1b Python | predicted rep8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **0.2963** | 0.03 % | 2.4213 | 0.1066 | - | 4.1001 | ~0.265 (0.22-0.33): held |
| 100 | **0.0497** | 1.05 % | 0.0693 | 0.0866 | 0.0444 | 0.3282 | ~0.051 (0.042-0.068): held |
| 1000 | **0.0496** | 0.20 % | 0.0489 | 0.0861 | 0.0406 | 0.3311 | ~0.050 (0.040-0.065): held |

E7 columns: the faster of the in-library control and the standalone binary
(always the in-library one, see E1).

### Verdicts, decided pairwise per repeat (S2: >= 6 of 7 and the medians agree)

| Claim | Pairs | Verdict |
| --- | --- | --- |
| X4 rep8 vs E7 NEON 1 core, M = 1 | 0/7 X4 faster | **X4 slower, 2.8x** (98 passes for one image: 0.194 ms of array time alone) |
| X4 rep8 vs E7 NEON 1 core, M = 100 / 1000 | 7/7, 7/7 | **X4 faster, 1.74x / 1.74x** |
| X4 rep8 (1 core) vs E7 NEON 2 cores, M = 100 / 1000 | 0/7, 0/7 | **X4 slower, by 12 % / 22 %** (X6, within +-25 %: PASS) |
| X4 share vs rep8, M = 1 / 100 | 0/7, 0/7 | share slower (8.2x / 1.39x): 2 KT DMA transfers per job, each waited for |
| X4 share vs rep8, M = 1000 | 6/7 | share faster by 1.3 % (0.0489 vs 0.0496) |
| X4 rep8 vs X1b Python | 7/7 each | **13.8x / 6.6x / 6.7x faster** |

The X4/X1b ratio is **"C host system vs Python host system"**, not "C vs
Python": X4 also changes the buffer policy (non-cacheable, no cache syncs vs
cacheable with 4 syncs per batch) and the wait (IOC poll vs IDLE poll).

### Where the C host's time goes, M = 1000, rep8, timed mode (instrumentation +0.0 %)

| Stage | ms/image | % |
| --- | --- | --- |
| quantize (float divide + NEON round/clip) | 0.0285 | 57 % |
| l1_jobs (8 jobs, wall: register writes to last S2MM IOC) | 0.0083 | 17 % |
| l1_fill (8x activation copy into the uncached buffer) | 0.0059 | 12 % |
| l1_post (ReLU + requant) | 0.0040 | 8 % |
| l1_read, l2 fill/jobs/read/post | 0.0027 | 5 % |

The array (counters) is 0.00849 ms/image, 17 % of the end to end. Predicted:
quantize ~48 %, fill ~20 %, array 17-20 %. share at M = 1000 trades 0.0029 ms
of fill for 0.0022 ms more of l1_jobs (DMA waits between transfers: IN_WAIT
~36,000 cycles per L1 job).

### Like for like (T2: reported twice, the paper uses (b))

| | NEON matmul stages (E7, layer 1 + 2) | Fabric | ratio |
| --- | --- | --- | --- |
| (a) array counters: busy cycles only, no DMA set-up, fill or read-out | 0.05631 ms/image | 0.00849 | 6.64x (predicted 6-8x: held) |
| (b) X4 `l1_jobs + l2_jobs` wall: first register write of a layer to its last S2MM poll, incl. job control and DMA streaming; no fill/read-out | 0.05631 | 0.00852 | **6.61x** |

### Order effects and spread (S1, S3)

Rotated order: no mode's median moved by more than 2.7 % between first and last
place (18 mode/M pairs had both), nor by more than 1.9 % between the first and
second half of the order: PASS. All 7 values, min, max, IQR per mode in
`x4_summary_record.csv`; outliers above Q3 + 1.5 IQR (13, listed in
`x4_checks_record.csv`, S3) are kept.

### Counted jobs (C3, N15, K1)

Timing run: 48 counted calls, 16,320 jobs; 10k runs: 202,200 jobs. Every job:
STATUS (rep8 0x1, share 0x5 = DONE + the expected TLAST_ERR), no DMA error
bits, MM2S idle after the job, S2MM length 32M, CYC_ADV = KT(M+14), the counter
identity, transfers per job (1 / 2 KT), MM2S idle **before** every MM2S program
and every DMA address read back equal (N15). Share: a KT = 1, M = 1 probe job
with a known answer after every batch, 10,926 probes, 0 wrong (K1). The probe's
negative control (a wrong expected answer is flagged on every batch) is in the
PC check. Instrumentation: counted rep8 costs +8 % at M = 1 and ~0 at M >= 100.

### All 10,000 test images (`x4_10k_runs_record.csv`)

rep8 and share, M = 1, 100, 1000, plain and counted (12 runs): every run
10,000/10,000 bit-exact, 9,801 correct = 98.01 %, scores SHA-256(16)
14c48cfdac2a5d3f (= X1a, X1b, E4, and the golden recomputed in this run).
Every job of the counted runs checked (100,000 jobs at M = 1, so N13: all
counted runs counted every job).

### Repeat: the notebook on the board (`raw/notebook/`, not R1)

`sw/x4_chost.ipynb` executed with `jupyter nbconvert --execute` in the same
folder, same boot, minutes later (06:26-06:30 UTC), quick mode: every gate
again (all PASS), 2 timed repeats, no 10k runs; RESULT: PASS (quick), no cell
errors (`raw/notebook/x4_chost_executed.ipynb`, `nb_exec_log.txt`, CSVs with
tag `record_quick`). Every mode ran 0-10 % **faster** than in the run of
record: X4 rep8 -2.5 / -4.8 / -2.8 %, E7 NEON 1 core -10.3 / -6.5 / -4.0 %,
2 cores -0.9 / +0.4 %, X1b Python -2.8 / -2.6 / -2.6 % (M = 1 / 100 / 1000).
The ratios held: X4 rep8 vs NEON 1 core 1.71x / 1.72x at M = 100 / 1000
(record 1.74x / 1.74x). NEON on one core is the number that moves most between
sessions; R1's 5 % criterion will test exactly that.

## R1: independent repeat on a fresh boot (addendum R1): **FAIL**

How it was run (2026-12-22): a new board folder `~/jupyter_notebooks/x4_r1`
filled from the **committed** sources (each file `git show HEAD:<path>`, CR
stripped; MD5s equal to the run of record's manifest, checked on the PC
before upload and again on the board, `raw/r1/x4_manifest_r1.txt`); the PC
checks re-run fresh (`raw/r1/pc_check_r1.txt`, `raw/r1/pc_mutation_check_r1.txt`,
RESULT: PASS, same lines as the record's). Then ONE `sudo reboot` (06:40 UTC;
back on the network after ~1.5 min; nothing else changed on the board), and
as root `bash x4_chost/run_x4.sh x4_r1_2026-12-22.txt reverse`: libx4.so
rebuilt from those sources (md5 `eddd32fd...`, **identical** to the run of
record's library, `raw/r1/build/build_log.txt`), new Python process, new
buffers, mode order **reversed**, 7 timed repeats, all 10,000 images.
06:43:51-06:50:06 UTC, RESULT: PASS, EXIT 0 (`raw/r1/x4_r1_2026-12-22.txt`).
Analysis: `python python/x4_analyze.py` (`raw/r1/x4_analyze_r1.txt`).

| R1 criterion (addendum) | Result |
| --- | --- |
| Fresh boot (Peter's OK, Dec 22) | yes: one reboot at 06:40 UTC, run started ~3 min after boot |
| Sources rebuilt from the commit, MD5s logged and equal (CR stripped) | **PASS** (D1 gate; all 15 sources) |
| Every correctness check again | **PASS**: all 30 GATE lines, both RECORD lines and E1post PASS (`x4_gates_r1.csv`); 12 runs of 10,000 images, each 10,000/10,000 bit-exact, 9,801 correct = 98.01 %, SHA 14c48cfdac2a5d3f (`x4_10k_runs_r1.csv`); C3/N15/K1 on 16,320 + 202,200 counted jobs, 0 wrong probes |
| Every X4 and control median within 5 % of the record, or inside the wider of the two runs' [Q1 - 1.5 IQR, Q3 + 1.5 IQR] | **FAIL**: 19 of 29 PASS, 10 FAIL (below) |
| Every expectation verdict X1-X7 the same | **FAIL**: 17 equal, 3 changed, all in X3 (controls vs their E7/X1b records): e7_neon M = 100 and 1000 PASS -> FAIL (-9.2 / -9.9 % vs the E7 record), x1b M = 1000 FAIL -> PASS. X1, X2, X4, X5, X6, X7 unchanged |

Medians, ms per image (`x4_r1_compare.csv`; every mode in that file):

| M | mode | record | R1 | change | 5 % | wider IQR range | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | X4 rep8 | 0.2963 | 0.2898 | -2.2 % | yes | yes | PASS |
| 1 | E7 NEON 1 core | 0.1066 | 0.0964 | -9.6 % | no | yes | PASS |
| 1 | X1b Python | 4.1001 | 4.1331 | +0.8 % | yes | yes | PASS |
| 100 | X4 rep8 | 0.0497 | 0.0477 | -3.9 % | yes | no | PASS |
| 100 | E7 NEON 1 core | 0.0866 | 0.0805 | -7.1 % | no | no | **FAIL** |
| 100 | E7 NEON 2 cores | 0.0444 | 0.0445 | +0.4 % | yes | yes | PASS |
| 100 | X1b Python | 0.3282 | 0.3164 | -3.6 % | yes | no | PASS |
| 1000 | X4 rep8 | 0.0496 | 0.0464 | -6.5 % | no | no | **FAIL** |
| 1000 | X4 share | 0.0489 | 0.0460 | -6.0 % | no | no | **FAIL** |
| 1000 | E7 NEON 1 core | 0.0861 | 0.0796 | -7.6 % | no | no | **FAIL** |
| 1000 | E7 NEON 2 cores | 0.0406 | 0.0407 | +0.5 % | yes | yes | PASS |
| 1000 | X1b Python | 0.3311 | 0.3164 | -4.4 % | yes | no | PASS |

The other FAILs: E7 NEON timed at M = 100 and 1000, and X4 rep8 timed and
counted and X4 share timed and counted at M = 1000 (all -5.9 to -7.5 %).

What the failure is: **R1 was faster almost everywhere**: X4 by 6-6.5 % at
M = 1000 (1-4 % at M = 1 and 100), NEON on 1 core by 7-10 % at every M, X1b
by up to 4.4 %, while NEON on 2 cores did not move (+0.4 / +0.5 %). The ratios moved less than the medians
because both sides got faster: X4 rep8 vs NEON 1 core 1.69x / 1.72x at
M = 100 / 1000 in R1 (record 1.74x / 1.74x); X4 vs X1b 6.6x / 6.8x (record
6.6x / 6.7x); X4 (1 core) vs NEON 2 cores 8 % / 14 % slower (record 12 % /
22 %). The like-for-like ratio (T2 b) is **6.06x** in R1 vs 6.61x in the
record: the fabric did not change (0.00852 ms/image both runs), NEON's matmul
stages did (0.0516 vs 0.0563 ms).

Cause: **not known.** Same bitstream, same library bytes, same clocks (A9
650 MHz, FCLK0 100 MHz), same kernel. What differs: the fresh boot (CMA
buffer placement, page cache, whatever ran in the earlier boot), the order,
and the folder. Observations that bound it: the run of record's boot had been
up ~1.4 h when it started; the same-boot notebook repeat minutes after the
record was already 2.5-10 % faster on the 1-core modes; R1 has
new order effects the record did not (S1a/S1b FAIL in R1: NEON 1 core at M = 1
+11.8 % between first and last place in a repeat, X1b +10.5 %; in the record
the worst was 2.7 %). So single-core timing on this board moves by up to
~10 % between sessions, and with the order, more than the 5 % R1 allows. A
hypothesis, untested: memory-system state (CMA / page placement, L2 contents
left by the previous mode). Testing it needs more board sessions, which is a
decision for the Manager.

Other check changes in R1 (AFTER checks, not part of the R1 criterion):
S1a and S1b PASS -> FAIL (above); E1, E2, F3, W1 FAIL in both runs; X4 (waits)
FAIL in both (158,902 vs 156,337 wait cycles over 8,160 rep8 jobs).

Per the addendum's FAIL clause, numbers for the paper (slower X4, faster E7
of the two runs; `x4_r1_compare.csv`, last block): X4 rep8 0.2963 / 0.0497 /
0.0496 ms/image (the record's); E7 NEON 1 core 0.0964 / 0.0805 / 0.0796 (R1's);
2 cores 0.0443 / 0.0406 (R1's standalone at M = 100, the record's at 1000).
**X4 vs NEON 1 core: 0.33x (slower) / 1.62x / 1.60x; vs NEON 2 cores: 0.89x /
0.82x.**

Correction found while evaluating R1: `python/x4_analyze.py`'s R1 comparison
used the UNION of the two runs' IQR ranges, which always holds both medians,
so the "or within the IQR range" alternative could never fail (with it, all
29 medians showed PASS). Fixed before this README was written: the wider of the
two ranges, both medians inside it (stricter; the code comment says so). The
overall verdict is FAIL either way, because 3 X3 verdicts changed. Re-running
the analyzer leaves every `*_record*` file byte-identical (git shows no change).

R1 files: `x4_reps_r1.csv`, `x4_summary_r1.csv`, `x4_checks_r1.csv`,
`x4_compare_r1.csv`, `x4_gates_r1.csv`, `x4_10k_runs_r1.csv`,
`x4_calib_r1.csv`, `x4_e7_standalone_r1.csv`, `x4_env_r1.txt`,
`x4_jobs_r1_*.csv`, `x4_r1_compare.csv`; `raw/r1/` (run log, E7 standalone
pre/post, build log and `run_layer` disassembly, manifest, PC logs, analyzer
output, regression logs).

### Not done in this run

- (R1 has since run: see "R1" above. It FAILED; X4 is built with an open
  finding, see the status paragraph at the top.)
- No per-image int32 overflow check in the C host (RV1 R-17): by B1, no int8
  input in [-127, 127] can overflow either layer with these weights.

## Files

| | |
| --- | --- |
| Prediction | `prediction_2026-12-19.txt` (committed alone, d3d48d7), `prediction_addendum_2026-12-22.txt` (the Reviewer's checks, committed alone, 72ee70e) |
| Driver | `sw/x4_chost/x4_host.c` (C host driver + E7 control + T1 + probe), `sw/x4_chost/build.sh` (builds `libx4.so`, `libx4_nobar.so`, `hog`; F2/O1 checks), `sw/x4_chost/hog.c`, `sw/x4_chost/run_x4.sh` |
| Board scripts | `sw/x4_chost.py` (gates, timing run, 10k runs, E1 halves), `sw/x4_layout.py` (DMA buffer layouts; also used by the PC check), `sw/x4_chost.ipynb` (Jupyter repeat); unchanged: `sw/x1b_kacc.py`, `sw/x1a_lean.py`, `sw/e3d_mlp.py`, `sw/e5_timing.py`, `sw/e7_cpu/mlp_neon.c`, `sw/e7_cpu/mlp.h`, `python/{golden_model,quantize,data}.py` |
| PC | `sw/pc_sim/x4_pc_check.py` (V1, B1, G1/G2/P3 on the PC, ties, K1 negative control; `--mutants` = V2), `sw/pc_sim/x4_fabric_sim.c` (wrapper + DMA model), `python/x4_analyze.py` (every AFTER check and expectation) |
| Data | `x4_reps_record.csv` (every call: C total, Python wall, F3 registers, counted summary, all stages), `x4_summary_record.csv`, `x4_checks_record.csv`, `x4_compare_record.csv`, `x4_gates_record.csv`, `x4_10k_runs_record.csv`, `x4_jobs_record_*.csv` (every job of the last counted repeat), `x4_calib_record.csv` (calibration, T1's 20 wall times), `x4_e7_standalone_record.csv` (E1, both halves), `x4_env_record.txt` |
| Raw | `raw/x4_run_2026-12-22.txt` (full log), `raw/x4_e7_standalone_record_{pre,post}.txt`, `raw/build/` (build log, `run_layer` disassembly with and without barriers), `raw/pc_check_2026-12-22.txt`, `raw/pc_mutation_check_2026-12-22.txt`, `raw/x4_analyze_record.txt`, `raw/x4_manifest_record.txt`, regression logs |

## How it was run

- PC (WSL, repo root): `PYTHONPATH=sw:python .venv/bin/python sw/pc_sim/x4_pc_check.py` and
  `... x4_pc_check.py --mutants`; `make -C tb test`; `./scripts/run_phase1.sh`.
- Board: folder `~/jupyter_notebooks/x4` with `overlays/x1b/accel.{bit,hwh}`,
  `sw/e4_data.npz`, the scripts above (LF line endings), `x4_manifest.txt`,
  the two PC logs, and `x4_chost/`, `e7_cpu/`; the E7 record binary and data in
  `~/jupyter_notebooks/e7`. As root: `bash x4_chost/run_x4.sh x4_run_2026-12-22.txt`
  (builds, then runs everything, ~6 min). Run of record 06:16-06:22 UTC.
- PC: `python python/x4_analyze.py` (Windows Python 3.13).

| | |
| --- | --- |
| Tools | board: PYNQ 3.1.1, kernel 6.6.10-xilinx-v2024.1, Python 3.10.4, NumPy 1.21.5, gcc 11.2.0 (`-O3 -mcpu=cortex-a9 -mtune=cortex-a9 -mfpu=neon -mfloat-abi=hard`, E7's flags, plus `-fPIC -shared`), A9 650 MHz, FCLK0 100 MHz; PC: WSL2 Ubuntu, gcc, Verilator 5.032 |
| Date | 2026-12-22 |
| Commit | the commit that adds this README |
| Regression | `make -C tb test` EXIT 0, `./scripts/run_phase1.sh` EXIT 0 (`raw/regression_*_2026-12-22.txt`); neither builds or runs the X4 driver (C5 is an RTL/Python regression only) |
