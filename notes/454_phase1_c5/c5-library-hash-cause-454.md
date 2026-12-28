# Why the C5 library SHA-256 values differ from the README (#454 study)

README: jihenghu/snapy `04253071dc96c288b1d8708df6e1c89e68d34127`, `notes/454_phase1_c5/README.md`. "Used" means the library the scored C5 runs loaded. No K1 or K2 value was computed.

## Conclusion

| Possible cause | Base | Prototype |
|---|---|---|
| The build is not reproducible | **refuted** on my machine: 2 of 2 rebuilds give the used SHA-256 | **refuted** on my machine: 2 of 2 rebuilds |
| The recorded settings difference (tests on in the README, off in mine) | **refuted**: README options give the used SHA-256 | **refuted**, the same |
| A different source commit | none recorded: README and used build name the same commit | the same |
| A different folder path | **not settled**: a path change alone changes the SHA-256, but the README's path is not recorded | **not settled**, the same |

The README's hashes were not reproduced. That a path difference explains them is a hypothesis. Nothing here shows that the README's libraries would give the same results.

## All hashes of `libsnap_release.so`

| Library | Base `60bed3261eb080b9b4762d4e997666da01e91250` | Prototype `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47` |
|---|---|---|
| Used by the runs | `492af190771f2a2b56c8902b6135cdc3e93f5f63b00f16dcf3d65d95cdfbb7ab` | `5001131a2f85d79e7dc6f9a4d17cef0535fa25dfad3cc2c869989aea21caef53` |
| Rebuild 1, original path | `492af190771f2a2b56c8902b6135cdc3e93f5f63b00f16dcf3d65d95cdfbb7ab` | `5001131a2f85d79e7dc6f9a4d17cef0535fa25dfad3cc2c869989aea21caef53` |
| Rebuild 2, original path | `492af190771f2a2b56c8902b6135cdc3e93f5f63b00f16dcf3d65d95cdfbb7ab` | `5001131a2f85d79e7dc6f9a4d17cef0535fa25dfad3cc2c869989aea21caef53` |
| README options, original path | `492af190771f2a2b56c8902b6135cdc3e93f5f63b00f16dcf3d65d95cdfbb7ab` | `5001131a2f85d79e7dc6f9a4d17cef0535fa25dfad3cc2c869989aea21caef53` |
| Rebuild 1's settings, other path | `992c39d4450830fbd7a41f08633571a9b629a6abfd19ccd8ee4e8ab84b142c9d` | `912720f2ae81bc387347e229fc83d2ae3625c985fbd4c09878a5c9104cec5f24` |
| README line 38 | `944617dffbdeeb21745f0f2720dcbd6bf6ba433ee70cbd43a0b214396e80e80b` | `a7a30376f674a568df5dd058f20859e8add7046e2885b4703d1ff1231255600e` |

## README against the build that ran

The same for base and prototype unless stated. "Library changed?" is the result of a build, not of reading.

| Item | README (line) | Build that ran | Difference | Library changed? |
|---|---|---|---|---|
| Base commit | `60bed3261eb080b9b4762d4e997666da01e91250` (7) | the same | none | |
| Prototype commit | `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47` (8) | the same | none | |
| Tree | "Two clean checkouts" (24) | clean | none | |
| Build type, CUDA, NetCDF | Release, OFF, ON (27) | the same | none | |
| `BUILD_TESTS` | ON (27) | OFF | **yes** | no |
| `FULL_TESTS` | ON (27) | OFF | **yes** | no |
| Generator | none given in the command (27) | Ninja 1.13.2 | **yes, or not recorded** | no (Unix Makefiles tried) |
| Parallel jobs | 8 (28) | 3 | **yes** | 8 not tried |
| Library flags | `-O3 -funroll-loops -funroll-all-loops -fstrict-aliasing -std=c++17 -fPIC` (36) | the same, the first four written twice by CMake | none | |
| `-ffp-contract=off` on two files | not recorded | yes, set by snapy's own CMake file | not recorded | |
| Compiler | GCC 13.3.1 (35) | GCC 13.3.1 20240611 (Red Hat 13.3.1-2) | package build not recorded | not tried |
| CMake | 3.26.5 (35) | 3.26.5 | none | |
| Linker | not recorded | GNU binutils 2.40-21.el9 | not recorded | not tried |
| torch, kintera, pyharp | 2.10.0+cu128, 2.7.8, 2.9.0 (37) | the same | none | |
| numpy, commux, pinc, Python | 2.4.6, 0.2.2, 0.2.0, 3.11.13 (37) | the same | none | |
| pydisort | not recorded | 1.8.16 | not recorded | not tried |
| Source and build path | not recorded | two folders, one per build | not recorded | **yes**, path text only |
| Folder of the Python packages | not recorded | one environment | not recorded | not tried; stored in the library too |
| Built by, where, when | not recorded; the lines came in commit `7ac07f6599f4480bdb35f88b4c8e8395715678d1` by Jiheng Hu | me, on my machine, 2026-12-27 | not recorded | |

The dependency versions are compared by number. The README gives no hashes for them.

## What changes with the path

The other path has the same length, so that code positions stay comparable. Used library against the other-path build, all 30 named sections:

| Section | Base | Prototype |
|---|---|---|
| `.text` (machine code) | same, 4580590 bytes | same, 4776926 bytes |
| `.data`, `.data.rel.ro` | same | same |
| `.rodata` (constants and text) | 1053 of 166341 bytes differ | 1071 of 173053 bytes differ |
| `.rodata` after replacing the path text | same | same |
| `.note.gnu.build-id` | 20 bytes, a checksum the linker makes from the content | 19 bytes |
| `.dynamic`, `.dynstr` (holds the RUNPATH), `.comment` and the other 22 | same | same |

The library has no debug sections and the source uses no build date. The path is stored on purpose (`configure.h`, `KINTERA_ROOT_DIR`) and in error messages. The RUNPATH holds the folders of the Python packages. A path of another **length** can also move code and data; that was not tried.

## Limits

- One machine, one compiler package, one Python environment. The rebuilds reused that environment.
- "Original path" was reproduced by mounting a new folder over it, visible only to the build. The original folders were read-only for the build.
- The README-options build made the library only, not the tests.
- The README's libraries were not available, so no section of them was compared.

## Unchanged

All 13689 files of the two installed packages and the two build folders have the same SHA-256 before and after, both used libraries included. The 250 scored result files pass their checksum list.

## Commands

`all.sh` ran four rounds, base and prototype together with 3 jobs each: `r1`, `r2`, `opts`, `path`. Every round starts from a fresh clone in a new folder. A first attempt stopped at configure, because `tar` could not set file owners in the mount namespace; `TAR_OPTIONS=--no-same-owner` fixed it.

```bash
#!/bin/bash
# build.sh ARM(base|proto) ROUND(r1|r2|path|opts) JOBS -- fresh clone and build in a new directory, never in c5env.
# r1, r2, opts: the new directory is mounted over the original source path in a private mount namespace.
# path: built at its own new path. opts: README options (tests on, default generator), library target only.
set -u
W=$ROOT; E=$W/c5env; A=$1; R=$2; J=$3; L=$W/libcause; N=$L/b/$R-$A; O=$L/out/$R-$A
if [ "${4:-}" != in ]; then
  [ -e $N ] && { echo "$N exists"; exit 1; }
  mkdir -p $N; git clone -q --no-hardlinks $E/src_$A $N/s && git -C $N/s -c advice.detachedHead=false checkout -q $(git -C $E/src_$A rev-parse HEAD) || exit 1
  cp -r $E/src_$A/.cache $N/s/; echo $R-$A > $N/s/.git/libcause-mark
  exec unshare -Urm bash $0 $A $R $J in
fi
mount --bind $E $E && mount -o remount,bind,ro $E || { echo "ro mount failed"; exit 1; }
if [ $R = path ]; then S=$L/b$A; mkdir -p $S; mount --bind $N/s $S || exit 1; else S=$E/src_$A; mount --bind $N/s $S || exit 1; fi
[ "$(cat $S/.git/libcause-mark 2>/dev/null)" = $R-$A ] || { echo "mark missing, stop"; exit 1; }
if ! [ $R = path ]; then touch $E/x 2>/dev/null && { echo "c5env writable, stop"; exit 1; }; fi
T=$E/tools/opt/rh/gcc-toolset-13/root/usr; PY=$E/venv/bin/python
export PATH=$E/venv/bin:$T/bin:$E/tools/usr/bin:/usr/bin:/bin LD_LIBRARY_PATH=$T/lib64 CC=$T/bin/gcc CXX=$T/bin/g++ PYTHONDONTWRITEBYTECODE=1 TAR_OPTIONS=--no-same-owner
G="-G Ninja -DBUILD_TESTS=OFF"; TG=""; [ $R = opts ] && { G="-DBUILD_TESTS=ON -DFULL_TESTS=ON"; TG="--target snap_release"; }
s=$(date +%s); echo "$(git -C $S rev-parse HEAD) dirty=$(git -C $S status --porcelain | wc -l) path=$S"
cmake -S $S -B $S/build $G -DCMAKE_BUILD_TYPE=Release -DCUDA=OFF -DNETCDF=ON -DPython3_EXECUTABLE=$PY -DCMAKE_PREFIX_PATH="$($PY -c 'import torch.utils; print(torch.utils.cmake_prefix_path)')" > $O-cfg.log 2>&1; r=$?; echo "CFG $r"; [ $r = 0 ] || exit 1
cmake --build $S/build --parallel $J $TG > $O-lib.log 2>&1; r=$?; echo "LIB $r $(( $(date +%s)-s ))s"; [ $r = 0 ] || exit 1
cp $S/build/lib/libsnap_release.so $O.so; cp $S/build/CMakeCache.txt $O-CMakeCache.txt; sha256sum $O.so
```

Sections were compared by a script that reads the ELF headers:

```python
"""Section-by-section comparison of two ELF64 libraries. usage: cmp.py A B"""
import hashlib, re, struct, sys
import numpy as np
def secs(p):
    d = open(p, "rb").read(); assert d[:6] == b"\x7fELF\x02\x01"
    off, = struct.unpack_from("<Q", d, 40); n, sx = struct.unpack_from("<HH", d, 60)
    H = [struct.unpack_from("<IIQQQQIIQQ", d, off + 64 * i) for i in range(n)]
    names = d[H[sx][4]:H[sx][4] + H[sx][5]]; out = {}
    for h in H[1:]:
        nm = names[h[0]:names.index(b"\0", h[0])].decode()
        out[nm] = (h[3], h[5], b"" if h[1] == 8 else d[h[4]:h[4] + h[5]])
    return hashlib.sha256(d).hexdigest(), len(d), out
A, B = sys.argv[1:3]; ha, la, a = secs(A); hb, lb, b = secs(B)
print("SHA-256", "SAME" if ha == hb else "DIFFER", ha, la, hb, lb)
print("sections", "same names" if list(a) == list(b) else set(a) ^ set(b))
for s in a:
    if s not in b: continue
    (va, na, x), (vb, nb, y) = a[s], b[s]
    if x == y and na == nb: r = "same" + ("" if va == vb else " (moved)")
    elif na != nb: r = "DIFFERS in size, %+d bytes" % (nb - na)
    else: r = "DIFFERS in %d of %d bytes" % (int((np.frombuffer(x, "u1") != np.frombuffer(y, "u1")).sum()), na)
    print("%-24s %9d %9d  %s" % (s, na, nb, r))
    if s == ".rodata" and x != y and len(sys.argv) > 4:
        f, t = sys.argv[3].encode(), sys.argv[4].encode()
        print("   .rodata after replacing the path %s: %s" % (sys.argv[3], "same" if x.replace(f, t) == y else "still differs"))
```
