"""N4 gate G5, from the disassembly of libn4.so: python3 callgraph.py libn4.dis

Everything the four N4 programs can reach from n4_run is followed through its branches.
PASS if
  - the only float divide (vdiv.f32) in there is in sh_quantize,
  - the 32 x 32 -> 64 bit multiplies of requantize are only in sh_relu_requant / sh_rescale
    (now_ns has one of its own: seconds to nanoseconds),
  - each sh_ function exists once and is called for both hosts, dense and skipping NEON,
  - the array hosts reach no NEON product (vmull.s8 / vmlal.s8) of their own,
  - jobs_overlap has one "dsb st" and one "dsb sy".
"""
import re
import sys

body, cur = {}, None
for ln in open(sys.argv[1]):
    m = re.match(r"^[0-9a-f]+ <([^>]+)>:", ln)
    if m:
        cur = m.group(1)
        if cur in body:
            sys.exit(f"G5 FAIL: two functions named {cur}")
        body[cur] = []
    elif cur and ln.strip():
        body[cur].append(ln)


def calls(f):
    out = {}
    for ln in body.get(f, ()):
        m = re.search(r"\sb[a-z]*\s+[0-9a-f]+ <([^>+]+)>", ln)
        t = m.group(1).replace("@plt", "") if m else f    # exported functions go through the PLT
        if t != f:
            out[t] = out.get(t, 0) + 1
    return out


def reach(f):
    seen, todo = set(), [f]
    while todo:
        g = todo.pop()
        if g not in seen:
            seen.add(g)
            todo += list(calls(g))
    return seen


def count(f, pat):
    return sum(bool(re.search(pat, ln)) for ln in body.get(f, ()))


R = sorted(f for f in reach("n4_run") if f in body and not f.endswith("@plt"))
DENSE = [f for f in R if f.startswith("n4_forward_dense")]
SKIP = [f for f in R if f.startswith("n4_forward_skip")]
NEON = set().union(*[reach(f) for f in DENSE + SKIP])
HOST = [f for f in R if f not in NEON]
bad = []
print(f"{'function':28s} instr  vdiv.f32  smull/smlal  vmull/vmlal.s8  calls of shared stages")
for f in R:
    nd, nl, nv = count(f, r"\svdiv\.f32"), count(f, r"\ss(mull|mlal)\s"), count(f, r"\sv(mull|mlal)\.s8")
    sh = {k: v for k, v in calls(f).items() if k.startswith("sh_")}
    print(f"{f:28s} {len(body[f]):5d}  {nd:8d}  {nl:11d}  {nv:14d}  {sh or ''}")
    if nd and f != "sh_quantize":
        bad.append(f"divide in {f}")
    if nl and f not in ("sh_relu_requant", "sh_rescale", "now_ns"):
        bad.append(f"requantize multiply in {f}")
    if nv and f in HOST:
        bad.append(f"NEON product in host function {f}")
for s in ("sh_quantize", "sh_relu_requant", "sh_rescale"):
    if s not in body:
        bad.append(f"{s} missing")
    for who, fs in (("dense", DENSE), ("skip", SKIP), ("host", HOST)):
        if not any(s in calls(f) for f in fs if not f.startswith("sh_")):
            bad.append(f"{who} does not call {s}")
j = [f for f in R if f.startswith("jobs_overlap")]
st, sy = sum(count(f, r"\sdsb\s+st") for f in j), sum(count(f, r"\sdsb\s+sy") for f in j)
print(f"jobs_overlap copies {j}: dsb st {st}, dsb sy {sy}")
if not j or st != len(j) or sy != len(j):
    bad.append("barriers in jobs_overlap")
print("G5 " + ("PASS" if not bad else "FAIL: " + "; ".join(bad)))
sys.exit(bool(bad))
