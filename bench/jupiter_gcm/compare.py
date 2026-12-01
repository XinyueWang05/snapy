"""compare.py bitwise <prefixA> <prefixB> : bitwise compare of the raw FP64 hydro_u dumps <prefix>.r*.b*.bin
compare.py timing <runs_dir> <tag> <nrounds> <base> <head> : rank-0 per-cycle times, median of run medians, min,
and the paired per-round difference base - head (positive: head faster)"""
import glob, os, statistics as st, sys
import numpy as np

if sys.argv[1] == "bitwise":
    a, b = sys.argv[2], sys.argv[3]
    same, nd, ntot, files = True, 0, 0, 0
    for fa in sorted(glob.glob(a + ".r*.b*.bin")):
        x = np.fromfile(fa, dtype=np.float64); y = np.fromfile(b + fa[len(a):], dtype=np.float64)
        files += 1; ntot += x.size; nd += int(np.count_nonzero(x.view(np.uint64) != y.view(np.uint64)))
        same &= x.tobytes() == y.tobytes()
    print(f"{os.path.basename(a)} vs {os.path.basename(b)}: {files} block files, bitwise={'YES' if same and files else 'NO'}, differing {nd}/{ntot}")
else:
    d, tag, n, base, head = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]
    T = lambda x, r: [float(v) for v in open(f"{d}/{tag}_{x}_rep{r}.r0.times") if not v.startswith("#")]
    for x in (base, head):
        meds = [st.median(T(x, r)) for r in range(1, n + 1)]; allc = sum((T(x, r) for r in range(1, n + 1)), [])
        print(f"{x}: median of run medians {st.median(meds):.1f} ms [{min(meds):.1f}..{max(meds):.1f}], min {min(allc):.1f}")
    dd = [st.median(T(base, r)) - st.median(T(head, r)) for r in range(1, n + 1)]
    print(f"{base} - {head}: median {st.median(dd):+.1f} ms per cycle [{min(dd):+.1f}..{max(dd):+.1f}] over {n} rounds")
