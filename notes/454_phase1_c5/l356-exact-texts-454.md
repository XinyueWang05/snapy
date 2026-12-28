# L3, L5 and L6: exact texts for the six script points, and answers 8 to 11

For Jiheng to apply. No L3, L5 or L6 case was run, and no snapy step was taken. Everything here was tested on made-up results only.

**Script base:** jihenghu/snapy `981a85ffd35b5b132c4ede2e5e1067d8d7b6302b`, folder `notes/454_l356_test_only`. It is still the head of `canoe246-l356-review`. Paths `t/` and `chk/` are in that folder.

**How to apply.** Every line number is a line of that commit, before any edit. "Old" is the whole of the named lines and "New" replaces them. Apply all six points together: points 1 and 4 share the name `marked`, and points 2, 3 and 4 share the transient's code. No line is used twice.

**Checked:** the 54 edits of the six points, and the 6 `CRITERIA.md` edits of questions 8, 9 and 11, were read back from this document. Each old text equals the file's lines word for word. The six points apply together without overlap, and so do all 60. The four plan and draft texts, 8c, 9a, 10 and 11a, match once each on their lines at jihenghu/snapy `a0c884cdc30d9a152790bdd511c4f8b1a11c36a5`, the joint commit.

**What needs a yes from Sihe and Jiheng.** Points 3 and 4 change what counts as a pass. Point 6 states a departure from the draft rule. They are listed as 12, 13 and 14 in `CRITERIA.md`. The plan and draft texts under 8, 9, 10 and 11 need it too.

## Summary

| Point | What it fixes | Edits | Covered by 628e8f9b, by its description only |
|---|---|---:|---|
| 1 | `--judge` exits 0 on missed or incomplete; a second result directory silently replaces the first | 8 | not at all |
| 2 | errors and non-finite values are partly missed or not labelled | 11 | partly |
| 3 | a transient window cut short by the 2 % guard reads "all steps taken" and can pass | 5 | partly |
| 4 | floors in accepted steps never reach the verdict | 20 | not at all |
| 5 | "never scored" is said of the whole test, not only of the limit-off arm | 6 | not at all |
| 6 | `CRITERIA.md` cites an old commit and does not name rules P and B as a departure | 4 | not at all |

| Question | Answer |
|---|---|
| 8 | **Yes** to the run values, with three text changes: 8a, 8b, 8c |
| 9 | **Yes**, closure on at gate 0 in both arms, with 9a |
| 10 | **Yes**, with the text in 10 |
| 11 | **Yes with additions**: replacement sentence in 11a |

# Part 1: the six script points

## Point 1: The judge's exit code and duplicate results

**1.1** `t/ltest.py:359`. A second result directory of the same build can no longer replace the first one silently.

Old:

~~~text
            got.setdefault(meta["build"], {}).update({json.loads(x)["case"]: json.loads(x) for x in open(os.path.join(d, "runs.jsonl"))})
~~~

New:

~~~text
            for r in map(json.loads, open(os.path.join(d, "runs.jsonl"))):
                if r["case"] in got.setdefault(meta["build"], {}):
                    refuse(f"{r['case']} is in two result sets of build {meta['build']}")
                got[meta["build"]][r["case"]] = r
~~~

**1.2** `t/ltest.py:367-369`. The exit code now carries the verdict.

Old:

~~~text
        judge(got)
        print(f"{test}: {MARK}")
        return
~~~

New:

~~~text
        code = judge(got)  # 0 passed; 1 missed, undecided, not covered or marked; 4 incomplete (3: refused)
        print(f"{test}: {MARK}")
        sys.exit(code)
~~~

**1.3** `t/l3.py:29`. Incomplete results give exit 4.

Old:

~~~text
        return
~~~

New:

~~~text
        return 4
~~~

**1.4** `t/l3.py:42`. L3 returns its verdict (`marked` comes from point 4).

Old:

~~~text
    print(f"L3, limit off: {fails} of {len(CASES)} runs go below; " + ("the test sees the limit" if fails else "THE TEST DOES NOT SHOW THAT THE LIMIT IS NEEDED"))
~~~

New:

~~~text
    print(f"L3, limit off: {fails} of {len(CASES)} runs go below; " + ("the test sees the limit" if fails else "THE TEST DOES NOT SHOW THAT THE LIMIT IS NEEDED"))
    return 0 if ok and not marked else 1
~~~

**1.5** `t/l5.py:72`. Incomplete results give exit 4.

Old:

~~~text
        return
~~~

New:

~~~text
        return 4
~~~

**1.6** `t/l5.py:89`. L5 returns its verdict.

Old:

~~~text
          + " (compared: state, primitives, x1 flux after every stage, and the floor record of every attempt)")
~~~

New:

~~~text
          + " (compared: state, primitives, x1 flux after every stage, and the floor record of every attempt)")
    return 0 if worst == "passed" else 1
~~~

**1.7** `t/l6.py:124`. Incomplete results give exit 4. L6 returns its verdict in the last edit of point 4.

Old:

~~~text
        return
~~~

New:

~~~text
        return 4
~~~

**1.8** `t/CRITERIA.md:39`. States the exit codes.

Old:

~~~text
**The cut count** is `net_flux_stats[2]`, counted from 0, added over every attempt, rejected ones included (DR:205). `Block.step` in `ltest.py` reads it once per attempt, after the third stage and before the accept-or-reject answer. The short trial in `../trial` checked this on both builds (logs of its final repeat in `../trial/log`).
~~~

New:

~~~text
**The cut count** is `net_flux_stats[2]`, counted from 0, added over every attempt, rejected ones included (DR:205). `Block.step` in `ltest.py` reads it once per attempt, after the third stage and before the accept-or-reject answer. The short trial in `../trial` checked this on both builds (logs of its final repeat in `../trial/log`).

**Exit codes of `--judge`:** 0 passed; 1 missed, undecided, not covered or marked; 3 refused; 4 incomplete.
~~~

**Tested on made-up results** (before / after): L3 missed, exit 0 / 1; one case missing, 0 / 4; one arm missing, 0 / 4; a failing limit-on directory followed by a good one, "MET" with exit 0 / refused with exit 3; L6 missed, 0 / 1. Good results give exit 0 in all three tests, before and after.

## Point 2: Errors and non-finite values

**2.1** `t/ltest.py:228-229`. Python's `min()` drops a NaN; `np.minimum` keeps it.

Old:

~~~text
        solve = min(solve, float((x / x.sum(0)).min()))
        state = min(state, float((u[GAS] / u[GAS].sum(0)).min()))
~~~

New:

~~~text
        solve = float(np.minimum(solve, (x / x.sum(0)).min()))  # np.minimum keeps a NaN, min() drops it
        state = float(np.minimum(state, (u[GAS] / u[GAS].sum(0)).min()))
~~~

**2.2** `t/ltest.py:231`. Two helpers: one checks every stage, one names an error even when its message is empty.

Old:

~~~text
    return state, solve
~~~

New:

~~~text
    return state, solve


def finite(us):
    """Every value of the state after every stage is finite."""
    return all(np.isfinite(q).all() for q in us)


def why(e):
    """Type and first line of an error; the message may be empty."""
    return f"{type(e).__name__}: {(str(e).splitlines() or ['no message'])[0][:200]}"
~~~

**2.3** `t/ltest.py:242-243`. Any error, not only a `RuntimeError`, ends its own case only.

Old:

~~~text
        except RuntimeError as e:
            ended = f"stopped by an error in step {k + 1}: {str(e).splitlines()[0][:200]}"
~~~

New:

~~~text
        except Exception as e:
            ended = f"stopped by an error in step {k + 1}: {why(e)}"
~~~

**2.4** `t/ltest.py:251-252`. A non-finite value in any stage ends the run, has its own label and counts as a rejected attempt.

Old:

~~~text
        if redo or not np.isfinite(T).all():
            ended = f"rejected at step {k + 1}" if redo else f"not finite at step {k + 1}"
~~~

New:

~~~text
        bad = not finite((*us, T))
        if redo or bad:
            b.count.rejected += not redo
            ended = f"non-finite value at step {k + 1}" if bad else f"rejected at step {k + 1}"
~~~

**2.5** `t/l6.py:11`. Imports the two helpers.

Old:

~~~text
from ltest import GAS, T0, Block, col, column, cons, config, effective, lowest, main, march, missing, prim
~~~

New:

~~~text
from ltest import GAS, T0, Block, col, column, cons, config, effective, finite, lowest, main, march, missing, prim, why
~~~

**2.6** `t/l6.py:70-71`. The transient checks every stage and says which of the two causes ended it.

Old:

~~~text
        low = min(low, *lowest(start, us))
        return us[-1], redo
~~~

New:

~~~text
        low = float(np.min([low, *lowest(start, us)]))  # np.min keeps a NaN
        bad = not finite(us)
        b.count.rejected += bad and not redo
        return us[-1], "non-finite value" if bad else "rejected" if redo else ""
~~~

**2.7** `t/l6.py:76-77`. Any error in the undisturbed step is recorded.

Old:

~~~text
    except RuntimeError as e:
        P, redo0, ended = base, 1, f"stopped by an error in the first step: {str(e).splitlines()[0][:200]}"
~~~

New:

~~~text
    except Exception as e:
        P, redo0, ended = base, 1, f"stopped by an error in the first step: {why(e)}"
~~~

**2.8** `t/l6.py:81`. Names the cause.

Old:

~~~text
            ended = ended if "error" in ended else "the undisturbed step is rejected"
~~~

New:

~~~text
            ended = ended if "error" in ended else f"{redo0} in the undisturbed step"
~~~

**2.9** `t/l6.py:85-86`. Any error in a later step is recorded.

Old:

~~~text
        except RuntimeError as e:
            ended = f"stopped by an error in step {k + 1}: {str(e).splitlines()[0][:200]}"
~~~

New:

~~~text
        except Exception as e:
            ended = f"stopped by an error in step {k + 1}: {why(e)}"
~~~

**2.10** `t/l6.py:91`. Replaces "rejected or not finite" by the actual cause.

Old:

~~~text
            ended = f"rejected or not finite at step {k + 1}"
~~~

New:

~~~text
            ended = f"{redo or 'non-finite value'} at step {k + 1}"
~~~

**2.11** `t/CRITERIA.md:112`. Says what is checked and how it is recorded.

Old:

~~~text
- **10 (proposed). A run that ends with an error or a value that is not finite** is treated like a rejected step. Neither text names this case.
~~~

New:

~~~text
- **10 (proposed). A run that ends with an error or a value that is not finite** is treated like a run with a rejected step at that step, and recorded as "stopped by an error" or "non-finite value". Every value of the state after every stage is checked. Neither text names this case.
~~~

**Tested on made-up results** (before / after), in `march()` and in the transient: a NaN in stage 1 only, "all steps taken" / "non-finite value at step 1"; `ValueError` or `KeyError`, the script stops / the case ends with the error's type; an error with an empty message, the script stops with an `IndexError` / "RuntimeError: no message". A NaN in stage 1 gave `lowest()` = 0.2 before and gives NaN now. A plain rejected step still reads "rejected".

New since my saved read: `why()` (2.2), because an empty message broke the old line, and `np.min` in 2.6.

## Point 3: Transient windows that end early

**3.1** `t/l6.py:18`. One label, used in two places.

Old:

~~~text
EPS, ITER = 1.0e-4, 50
~~~

New:

~~~text
EPS, ITER = 1.0e-4, 50
CUT_SHORT = "window cut short"
~~~

**3.2** `t/l6.py:97`. A window ended by the 2 % guard is no longer recorded as "all steps taken".

Old:

~~~text
        if abs(d[GAS] / prim(base)[0][0]).max() > 0.02:
~~~

New:

~~~text
        if k + 1 < ITER and abs(d[GAS] / prim(base)[0][0]).max() > 0.02:
            ended = f"{CUT_SHORT} at step {k + 1}: a gas departs by more than 2 % of the density"
~~~

**3.3** `t/l6.py:119`. A short window is undecided, so it can no longer pass.

Old:

~~~text
    return "undecided" if t["ended"] != full else "miss" if n["ended"] != full else None
~~~

New:

~~~text
    return "undecided" if t["ended"] != full or n["ended"].startswith(CUT_SHORT) else "miss" if n["ended"] != full else None
~~~

**3.4** `t/l6.py:149`. Every start with fewer than 50 factors is listed with its number of steps, as answer 11 asks.

Old:

~~~text
                  + (f"; {pair(n, t)}: on {n['ended']}, off {t['ended']}" if pair(n, t) else ""))
~~~

New:

~~~text
                  + (f"; factors on {len(n['factors'])}, off {len(t['factors'])} of {ITER}" if min(len(n["factors"]), len(t["factors"])) < ITER else "")
                  + (f"; {pair(n, t)}: on {n['ended']}, off {t['ended']}" if pair(n, t) else ""))
~~~

**3.5** `chk/fake.py:79`. The existing checks need `factors` (this point) and `floor_log` (point 4) in their made-up transients.

Old:

~~~text
    def tr(c,v): return dict(case=c,ended='all steps taken',transient=v,cuts_total=0)
~~~

New:

~~~text
    def tr(c,v): return dict(case=c,ended='all steps taken',transient=v,factors=[1.0]*50,floor_log=[],cuts_total=0)
~~~

**Tested on made-up results** (before / after): a made-up drift past 2 % at step 1, "all steps taken" with 1 factor / "window cut short at step 1". In the judge after the change: cut short in the limit-on arm only, undecided; in the limit-off arm only, undecided; limit-on rejected and limit-off cut short, undecided; limit-on rejected and limit-off complete, miss. A disturbance that died out after 7 and 8 steps still passes and is listed as "factors on 7, off 8 of 50".

The `CRITERIA.md` text of this point is item 12 in the last edit of point 6, because both change the same line. New since my saved read: 3.4, which answer 11 needs, and the matching check in 3.5.

## Point 4: Floors and the "marked" verdict

**4.1** `t/ltest.py:238`. Starts the floor log.

Old:

~~~text
    rows, marks, ended = [], [digest(b.u())], "all steps taken"
~~~

New:

~~~text
    rows, marks, ended, log = [], [digest(b.u())], "all steps taken", []
~~~

**4.2** `t/ltest.py:250`. Keeps the floor record of every accepted step.

Old:

~~~text
        marks += mark
~~~

New:

~~~text
        marks += mark
        if c.sum() and not redo:  # R section 2b, F2; everything F3 needs is kept
            log.append(dict(step=k + 1, **{q: v.tolist() for q, v in floors.items()}))
~~~

**4.3** `t/ltest.py:254`. Saves the log.

Old:

~~~text
    return dict(case=case, dt=dt, steps_asked=steps, ended=ended, seconds=round(time.time() - t, 1), rows=np.array(rows, float).tolist(), marks=marks, **b.count.report())
~~~

New:

~~~text
    return dict(case=case, dt=dt, steps_asked=steps, ended=ended, seconds=round(time.time() - t, 1), rows=np.array(rows, float).tolist(), marks=marks, floor_log=log, **b.count.report())
~~~

**4.4** `t/l3.py:30`. Collects marked runs.

Old:

~~~text
    ok, fails = True, 0
~~~

New:

~~~text
    ok, fails, marked = True, 0, []
~~~

**4.5** `t/l3.py:35`. A limit-on run with a floor is marked.

Old:

~~~text
            good = low >= LIMIT and full
~~~

New:

~~~text
            good = low >= LIMIT and full
            marked += [c] if b == "N" and r["floor_log"] else []
~~~

**4.6** `t/l3.py:38-39`. L3 with a marked limit-on run is not "MET".

Old:

~~~text
                  + (f" net-flux cuts {r['cuts_total']:.0f} in {r['attempts']} attempts ({r['attempts_rejected']} rejected);" if b == "N" else "") + f" {r['ended']}: {'within' if good else 'NOT within'} the limit")
    print(f"L3, limit on: {'MET' if ok else 'MISSED'} (no gas below {LIMIT:g} of the density after any stage, all 40 steps taken)")
~~~

New:

~~~text
                  + (f" net-flux cuts {r['cuts_total']:.0f} in {r['attempts']} attempts ({r['attempts_rejected']} rejected);" if b == "N" else "") + f" floors in {len(r['floor_log'])} accepted steps; {r['ended']}: {'within' if good else 'NOT within'} the limit")
    print(f"L3, limit on: {'MISSED' if not ok else 'MARKED, not passed: ' + ', '.join(marked) if marked else 'MET'} (no gas below {LIMIT:g} of the density after any stage, all 40 steps taken)")
~~~

**4.7** `t/l5.py:57`. Adds the category.

Old:

~~~text
KINDS = ("pass", "miss", "undecided", "not covered")
~~~

New:

~~~text
KINDS = ("pass", "miss", "undecided", "not covered", "marked")
~~~

**4.8** `t/l5.py:67`. A pair that would pass is marked if either arm has a floor.

Old:

~~~text
    return "pass" if n["ended"] == "all steps taken" else "undecided"
~~~

New:

~~~text
    if n["ended"] != "all steps taken":
        return "undecided"
    return "marked" if n["floor_log"] or t["floor_log"] else "pass"
~~~

**4.9** `t/l5.py:85`. Carries it to each test.

Old:

~~~text
        result[k] = "missed" if q["miss"] else "not covered" if q["not covered"] == planned else "undecided" if q["undecided"] else "passed"
~~~

New:

~~~text
        result[k] = "missed" if q["miss"] else "not covered" if q["not covered"] == planned else "undecided" if q["undecided"] else "marked" if q["marked"] else "passed"
~~~

**4.10** `t/l5.py:87`. Carries it to L5.

Old:

~~~text
    worst = next(v for v in ("missed", "undecided", "not covered", "passed") if v in result.values())
~~~

New:

~~~text
    worst = next(v for v in ("missed", "undecided", "marked", "not covered", "passed") if v in result.values())
~~~

**4.11** `t/l6.py:64`. Starts the floor log of the transient.

Old:

~~~text
    low, ended = 1.0, "all steps taken"
~~~

New:

~~~text
    low, ended, log = 1.0, "all steps taken", []
~~~

**4.12** `t/l6.py:69`. The transient no longer throws the floor record away.

Old:

~~~text
        start, us, _, _, redo, _ = b.step(dt)
~~~

New:

~~~text
        start, us, _, _, redo, floors = b.step(dt)
        if floors["counts"].sum() and not redo:
            log.append(dict(attempt=b.count.attempts, **{q: v.tolist() for q, v in floors.items()}))
~~~

**4.13** `t/l6.py:99`. Saves the log.

Old:

~~~text
    return dict(case=name, dt=dt, ended=ended, seconds=round(time.time() - t, 1), factors=h, transient=float(np.cumprod(h).max()) if h else None, low=low, **b.count.report())
~~~

New:

~~~text
    return dict(case=name, dt=dt, ended=ended, seconds=round(time.time() - t, 1), factors=h, transient=float(np.cumprod(h).max()) if h else None, low=low, floor_log=log, **b.count.report())
~~~

**4.14** `t/l6.py:127-128`. A miss stays a miss; a would-be pass with a floor is marked.

Old:

~~~text
    def put(kind, text, on, off, stop):
        v = stop or ("pass" if on <= 1.01 * off else "miss")
~~~

New:

~~~text
    def put(kind, text, on, off, stop, mark):
        v = stop or ("miss" if not on <= 1.01 * off else "marked" if mark else "pass")
~~~

**4.15** `t/l6.py:134`. Either arm can mark the pair.

Old:

~~~text
        stop = pair(n, t)
~~~

New:

~~~text
        stop, mark = pair(n, t), bool(n["floor_log"] or t["floor_log"])
~~~

**4.16** `t/l6.py:140-141`. Passes the mark on.

Old:

~~~text
        put("contact error", "  peak, K", col(n, "peak32").max(), col(t, "peak32").max(), stop)
        put("contact error", "  last, K", col(n, "peak32")[-1], col(t, "peak32")[-1], stop)
~~~

New:

~~~text
        put("contact error", "  peak, K", col(n, "peak32").max(), col(t, "peak32").max(), stop, mark)
        put("contact error", "  last, K", col(n, "peak32")[-1], col(t, "peak32")[-1], stop, mark)
~~~

**4.17** `t/l6.py:152`. A floor in any of the 24 runs marks the group.

Old:

~~~text
        put("transient", f"{nc} column{'s' * (nc > 1)}, {dt:g} s, largest of 12 starts" + (" (9 distinct)" if nc == 1 else ""), *top, "miss" if "miss" in stops else "undecided" if "undecided" in stops else None)
~~~

New:

~~~text
        put("transient", f"{nc} column{'s' * (nc > 1)}, {dt:g} s, largest of 12 starts" + (" (9 distinct)" if nc == 1 else ""), *top, "miss" if "miss" in stops else "undecided" if "undecided" in stops else None, any(r["floor_log"] for r in on + off))
~~~

**4.18** `t/l6.py:155`. Reports the category. The last line is the L6 exit code of point 1.

Old:

~~~text
        print(f"L6, {kind}: " + ("missed" if "miss" in v else "undecided" if "undecided" in v else "passed") + "; " + ", ".join(f"{x} {v.count(x)}" for x in ("pass", "miss", "undecided")))
~~~

New:

~~~text
        print(f"L6, {kind}: " + ("missed" if "miss" in v else "undecided" if "undecided" in v else "marked" if "marked" in v else "passed") + "; " + ", ".join(f"{x} {v.count(x)}" for x in ("pass", "miss", "undecided", "marked")))
    return 0 if all(x == "pass" for v in verdict.values() for x in v) else 1
~~~

**4.19** `t/CRITERIA.md:37`. States the rule the judges now follow.

Old:

~~~text
**L6**, L3's 4 runs, 6 runs in one column, 48 transient runs (12 starts x 2 steps x 2 set-ups), in each build. Readings b, c and d.
~~~

New:

~~~text
**L6**, L3's 4 runs, 6 runs in one column, 48 transient runs (12 starts x 2 steps x 2 set-ups), in each build. Readings b, c and d.

**Marked runs** (DR:21; R section 2b, F2): a run with any floor or clamp in an accepted step is "marked", never a pass. L3: a marked limit-on run means L3 is not passed. L5 and L6: a comparison that would pass is "marked" if either arm is marked; a miss stays a miss. How a mark combines in L5 and L6 is proposed (point 14). Floor sizes are saved with each run. The scripts do not apply the F3 exemption.
~~~

**4.20** `chk/fake.py:46`. The existing checks need the new field in their made-up results.

Old:

~~~text
def run(c,steps=40,cuts=0,ended='all steps taken',marks='abcdefgh',**v): return dict(case=c,ended=ended,rows=[row(k+1,**v) for k in range(steps)],marks=list(marks),cuts_total=cuts,short_total=0,attempts=steps,attempts_rejected=0)
~~~

New:

~~~text
def run(c,steps=40,cuts=0,ended='all steps taken',marks='abcdefgh',**v): return dict(case=c,ended=ended,rows=[row(k+1,**v) for k in range(steps)],marks=list(marks),floor_log=[],cuts_total=cuts,short_total=0,attempts=steps,attempts_rejected=0)
~~~

Source: rule draft lines 18-21, `notes/454_net_flux_solve/rule-draft-454-v2.md:21` at jihenghu/snapy `a0c884cdc30d9a152790bdd511c4f8b1a11c36a5`, and F2 in `notes/454_net_flux_solve/rule-text-454.md:51` at cshsgy/snapy `1c5baffb5b4365cf1d99574cc988b9d203dfab9d`.

**Tested on made-up results** (before / after), floors in every step: L3 "MET" / "MARKED, not passed"; L5 passed / 189 marked; L6 contact error passed / 12 marked, 8 passed. A pair with floors and a real difference is still a miss. Floors in a rejected step are not logged as marks.

## Point 5: The label

**5.1** `t/ltest.py:1`. Only the limit-off arm is never scored.

Old:

~~~text
"""TEST ONLY, REPORTED, NEVER SCORED. Shared part of l3.py, l5.py and l6.py (#454 study, design A, limit on against limit off).
~~~

New:

~~~text
"""Limit-off arm TEST ONLY, never a scored arm of its own. Shared part of l3.py, l5.py and l6.py (#454 study, design A, limit on against limit off).
~~~

**5.2** `t/ltest.py:15`. The same in every printed and saved result.

Old:

~~~text
MARK = "TEST ONLY, REPORTED, NEVER SCORED"
~~~

New:

~~~text
MARK = "LIMIT-OFF ARM IS TEST ONLY, NEVER A SCORED ARM OF ITS OWN"
~~~

**5.3** `t/l3.py:2`. Same label.

Old:

~~~text
40 steps of 110 and 250 s, seeds 1-2. TEST ONLY, REPORTED, NEVER SCORED.
~~~

New:

~~~text
40 steps of 110 and 250 s, seeds 1-2. Limit-off arm TEST ONLY, never a scored arm of its own.
~~~

**5.4** `t/l5.py:2`. Same label.

Old:

~~~text
TEST ONLY, REPORTED, NEVER SCORED.
~~~

New:

~~~text
Limit-off arm TEST ONLY, never a scored arm of its own.
~~~

**5.5** `t/l6.py:2`. Same label.

Old:

~~~text
transient at most 1 % larger than with the limit off. TEST ONLY, REPORTED, NEVER SCORED.
~~~

New:

~~~text
transient at most 1 % larger than with the limit off. Limit-off arm TEST ONLY, never a scored arm of its own.
~~~

**5.6** `t/CRITERIA.md:3`. Same label, with its source.

Old:

~~~text
**TEST ONLY, REPORTED, NEVER SCORED.** First written 2026-12-26, revised 2026-12-28 for the agreed readings. None of the three tests had been run at either date.
~~~

New:

~~~text
**The limit-off arm (T) is TEST ONLY and never a scored arm of its own (DR:204).** First written 2026-12-26, revised 2026-12-28 for the agreed readings. None of the three tests had been run at either date.
~~~

Source: `notes/454_net_flux_solve/rule-draft-454-v2.md:204` at jihenghu/snapy `a0c884cdc30d9a152790bdd511c4f8b1a11c36a5`: only the limit-off arm "is never a scored arm of its own".

**Tested on made-up results:** the judge accepts results saved with the new label. By reading, `t/ltest.py:358` stops on results saved with the old label. No L result exists yet, so nothing is lost.

## Point 6: CRITERIA.md: sources and the departure on face rules

**6.1** `t/CRITERIA.md:6`. Cites the current published commit and defines R, which the new texts use.

Old:

~~~text
- **DR**, **PL** = `rule-draft-454-v2.md`, `prototype-plan-454-v2.md` in `notes/454_net_flux_solve/` at jihenghu/snapy `f0816a7728d08e7848dac9978e4849d4e9db8d55`.
~~~

New:

~~~text
- **DR**, **PL** = `rule-draft-454-v2.md`, `prototype-plan-454-v2.md` in `notes/454_net_flux_solve/` at jihenghu/snapy `a0c884cdc30d9a152790bdd511c4f8b1a11c36a5`.
- **R** = `rule-text-454.md` in the same folder at cshsgy/snapy `1c5baffb5b4365cf1d99574cc988b9d203dfab9d`.
~~~

**6.2** `t/CRITERIA.md:106`. Points 12 to 14 are new.

Old:

~~~text
## Points 8 to 11: proposed, not agreed
~~~

New:

~~~text
## Points 8 to 14: proposed, not agreed
~~~

**6.3** `t/CRITERIA.md:108`. True as it stands when the revision is published.

Old:

~~~text
Sihe and Xinyue have not yet answered these. No case is run before they do. The numbers are those used in the thread.
~~~

New:

~~~text
Points 8 to 14 are open until Sihe, Xinyue and Jiheng have each said yes to them. No case is run before that. The numbers are those used in the thread.
~~~

**6.4** `t/CRITERIA.md:115`. Names the departure from DR:26, and lists the two readings that points 3 and 4 add.

Old:

~~~text
Not run in any arm: rules P and B, T3 on 8 columns (H2) and T5's uniform-gas controls.
~~~

New:

~~~text
- **12 (proposed). Transient windows that end early.** The window is 50 steps (`l6.py`, `ITER`). If a gas departs by more than 2 % of the density before step 50 (`two.py:201`), the start is recorded as "window cut short". A start whose window is cut short in either arm is undecided. A limit-on stop for any other reason is a miss only where limit-off finishes. If the disturbance has died out (`two.py:198`), the window counts as complete. A start with fewer than 50 factors is listed with its number.
- **13 (proposed). Face rules.** L3, L5 and L6 run rule D only. DR:26 has D, P and B run and reported separately, with D's verdict deciding; for these three tests P and B read "not run".
- **14 (proposed). Marked runs in L5 and L6.** A comparison that would pass is "marked" if either arm has a floor or clamp in an accepted step.

Not run in any arm: rules P and B (point 13), T3 on 8 columns (H2) and T5's uniform-gas controls.
~~~

Source of item 13: `notes/454_net_flux_solve/rule-draft-454-v2.md:26` at jihenghu/snapy `a0c884cdc30d9a152790bdd511c4f8b1a11c36a5`.

**Tested:** text only. `chk/cite.py`, run against the plan and draft at the new commit, finds every citation it checks. It does not check the citations these edits add; I checked those by script or by reading.

This is the joint commit, now the head of `canoe246-plan-next-review`. When the texts 8c, 9a, 10 and 11a go into a later commit, use that commit's full SHA in 6.1 and rerun `chk/cite.py`. **After all three have said yes,** `t/CRITERIA.md:106` and `:108` need the message numbers instead. I leave that text to the commit that has the numbers.

**All six together:** the 31 checks of `chk/fake.py` pass on the changed scripts, with edits 3.5 and 4.20 to its made-up inputs. The unchanged scripts also pass their own 31.

To check an application against `981a85ff` alone, the files then have these SHA-256 values:

| File | after the six points | after all 60 edits |
|---|---|---|
| `t/ltest.py` | `c01cb3d40fef08d108341af30f244b8ee1f91d25d9eceb1dd87afb8aae7b0f60` | the same |
| `t/l3.py` | `9d84472cf9af1d1dc1280b07495d8aefc5afec2f15650650cf090d8df81a6df7` | the same |
| `t/l5.py` | `54ca329f0b8d68cca8e482c67247b1bb1666325a10cdf2cbe7e6038614a60057` | the same |
| `t/l6.py` | `d7894208b3efc8da01b7fd39cb5dbbc6eed0c0ca59909e6b5eef086ddeabcff3` | the same |
| `t/CRITERIA.md` | `1af89610a33ac5b47821e66eb764c9add2486cc4ab188e9d0578bb0824876c88` | `66bf86a2f00e4b52544b0eed2dd177b660f57fe2a4d76a2424ac1348e8d2047a` |
| `chk/fake.py` | `70715d95998fd24e20837bdc816902673cd9930465b5e2eb3018f4d28fd55d92` | the same |

# Part 2: what the unpublished revision seems to cover

**Based only on the description in Slack 1798480226.** Commit `628e8f9bbb1b0f97d281cff1ee419a3c8c6f2cc7` is not public: GitHub does not serve it, so I have not read any of its code.

| Point | Covered | What the description says | What it does not mention |
|---|---|---|---|
| 1 | not at all | nothing on exit codes or on duplicate result directories | all of it |
| 2 | partly | any exception is saved with type, message and traceback and ends only its own case; an exception outside the solver call is counted once; an error while a deck is built is recorded | non-finite values in stages 1 and 2; `min()` dropping a NaN; separate labels for "rejected" and "non-finite"; counting a non-finite step as rejected |
| 3 | partly | a transient that stops early says so; the judge prints the factor count below 50 | that such a start is undecided. "No verdict rule changed" suggests it can still pass |
| 4 | not at all | nothing on floors; "no verdict rule changed" | all of it |
| 5 | not at all | nothing on the label | all of it |
| 6 | not at all | nothing on the cited commit or on rules P and B | all of it |

**When you merge the two:**

- That revision probably changes some of the lines in 2.3, 2.7, 2.9, 3.2 and 3.4. Where it already saves type, message and traceback, keep its version and drop `why()`.
- Keep the traceback in a field of its own, not in `ended`. L5 compares `ended` between the arms (`t/l5.py:65`). In a made-up pair where both arms stop with the same error but a different folder name in the message, the verdict is "miss" instead of "undecided".
- The labels must start with "window cut short" and contain "error" as in the texts here, because 2.8 and 3.3 look for those words.
- What it adds beyond my points, such as recording deck errors, does not conflict with them as described.

# Part 3: questions 8 to 11

Scripts named here without a folder are in `notes/454_net_flux_solve/` at jihenghu/snapy `3ab83656dab2479698166d341f8fc9bcfbdd134d`. `tests/` is at the same commit. `PART2.md` is in the same folder.

## Question 8: yes to the run values, with three text changes

"Match" means the listed value is the one in the source.

| Test | Value | Source at `3ab83656dab2479698166d341f8fc9bcfbdd134d` | Result |
|---|---|---|---|
| all | closure across the columns: on, gate 0 | `rule_k/fpart.py:6-7`, `rule_k/filt2d.py:7`, `wind.py:9-10`, `clos.py:6-8` | **used but not listed: 8a** |
| T3, T4, T5, L6 one column | 1e5 Pa as first guess one layer below the array | `clos.py:12-15`, `wind.py:13-15` | match; at g = 0 it is 1e5 Pa everywhere |
| T1 at g = -10, T2, L3, 8-column transient | the same 1e5 Pa base | `two.py:30-31` | **different: 1e5 Pa was the top cell. 8b** |
| all | helium 0.15 of the dry gas by mole | `two.py:12`, `two.py:30`, `clos.py:11`, `wind.py:13` | match |
| T3, T4, T5, L6 one column | balance to 1e-13 | `clos.py:15`, `wind.py:15` | match; 4000 iterations is in `wind.py:15` |
| T1 at g = -10, T2, L3, 8-column transient | balance to 1e-13 | none: `two.py:31` used snapy's default, 1e-10 | different; `CRITERIA.md:53` already says so |
| all | weno5 with scale and shock, hllc, floors 1e-10 | `tests/test_vic_counterflow.py:33-37` | match |
| all | rk3, implicit scheme 1 | `tests/test_vic_counterflow.py:46` | match; not in the `CRITERIA.md` table |
| all but T5 | closed ends | `tests/test_vic_counterflow.py:40-41` | match |
| L3 | 48 layers; cfl 1.2; cell width 1200 m/s x step | `two.py:11`; `two.py:23`; `two.py:27` | match |
| L3 | g = -10; uniform noise in x1 and x2, numpy | `rule_k/filt2d.py:7` | match |
| T1, T2 | 110, 150, 200, 250 s | `STAGE2.md:182`, `RULE.md:23` | match |
| T1, T2 | seeds 900-903, normal noise in x1 and x2 | `filt.py:12-13`, `rule_k/fpart.py:15` | match |
| T1, T2 | 48 layers; T1 in one column; cfl and width as L3 | `two.py:11`; `filt.py:5`; `two.py:23`, `two.py:27` | match |
| T3 | 384 layers, one column, no noise, cfl 0.3 | `rule_k/cases.py:7-8`, `clos.py:9` | match; the g = 0 record used gate 0.01 (`rule_k/jobs.txt:1`) |
| T4 | 0.80 and 0.90 over 0.05; 0.02 and 0.1 m/s; 27.5 and 110 s | `PART2.md:566-575`, `PART2.md:706`, `RULE4.md:14` | match, and fixed by a definition: 8d |
| T4 | seeds 21-23 | `PART2.md:564`, `RULE4.md:12` | match |
| T4 | uniform +-5e-5 m/s in x1; one column, cfl 0.3 | `RULE4.md:12`, `clos.py:18-20`; `clos.py:9` | match |
| T5 | 800 km cells, cfl 0.3; normal 5e-5 m/s noise in x1 and x2 | `wind.py:12`; `wind.py:16` | match |
| L6 one column | seeds 1-3; +-5 m/s in x1, g = -10, cfl 0.3 | `rule_k/dry.txt:1-6`; `rule_k/cases.py:11`, `clos.py:9`, `clos.py:18-20` | match |
| L6 transient | the 12 starts | `two.py:178-190` | match |
| L6 transient, 8 columns | 1e-4 K; 110 and 250 s | `PART2.md:306`; `PART2.md:314` | match |
| L6 transient, one column | 1e-4 K | **none**: the recorded one-column runs used 1e-3 K (`PART2.md:307`) | accepted as a new choice: 8e |
| L6 transient, one column | 384 layers, 110 and 27.5 s over dry gas | **none as a transient run**; the grid and steps are L6's own (`PART2.md:763`) | accepted as a new choice |

**The start pressure.** Balancing the old 48-layer columns, with no step, done earlier with snapy 3.2.10, gives 1.000e5 Pa in the top cell and 1.370e5 to 1.706e5 Pa in the lowest. I expect no verdict to depend on this: the gas equations do not change when pressure and density are scaled together, apart from the 1e-10 floors. That is reasoning, not a run.

### Must fix

**8a** `t/CRITERIA.md:50`. The horizontal closure is on in the decks but not listed; left off, 8-column runs would give other numbers.

Old:

~~~text
| face rule; closure | D (`donor`); on, gate 0 | P2:697 | given, but the closure in T1 and T2 is **proposed** (point 9) |
~~~

New:

~~~text
| face rule; closure | D (`donor`); on, gate 0 | P2:697 | given, but the closure in T1 and T2 is **proposed** (point 9) |
| closure across the columns | `consistent-temperature: true`, `consistent-temperature-umin: 0` in `reconstruct/horizontal` too, in both arms of every test; it matters only on 8 columns (T2, T5, L3, L6) | `rule_k/fpart.py:6-7` (used by `rule_k/filt2d.py:7`), `wind.py:9-10`, `clos.py:6-8`; allowed by R line 13 | proposed |
~~~

**8b** `t/CRITERIA.md:52`. "1e5 Pa base" is not what the old 48-layer runs had.

Old:

~~~text
| base pressure | 1e5 Pa, balanced column | `two.py:30`, `clos.py:12-15` | proposed |
~~~

New:

~~~text
| start pressure | At g = 0 (T1, T3): 1e5 Pa everywhere. Otherwise a 348 K column whose first guess has 1e5 Pa one layer below the lowest cell of the array (in T5 the array includes three ghost layers); balancing keeps the top cell's pressure | `clos.py:12-15`, `wind.py:13-15`. The old T1 (g = -10), T2, L3 and 8-column transient runs had 1e5 Pa in the top cell instead (`two.py:30-31`), 1.37e5 to 1.71e5 Pa in the lowest cell | proposed |
~~~

The next text is for the plan at jihenghu/snapy `a0c884cdc30d9a152790bdd511c4f8b1a11c36a5`. Line 181 allows `scale: true`, `shock: true` for L5 but not for L3 and L6, which use them too. The same old words are also in line 179; change them only in line 181.

**8c** `notes/454_net_flux_solve/prototype-plan-454-v2.md:181`, part of the line.

Old:

~~~text
L5 of the draft rule, section 6, with its five tests, T1 to T5
~~~

New:

~~~text
L3, L5 and L6 of the draft rule, section 6, L5 with its five tests, T1 to T5
~~~

### Wording only

**8d** `t/CRITERIA.md:83`. These cases have a definition (wording only, not a must-fix).

Old:

~~~text
| T4 | cases | 0.80 and 0.90 over 0.05; 0.02 and 0.1 m/s downward; 27.5 and 110 s | `RULE4.md:14` | proposed |
~~~

New:

~~~text
| T4 | cases | 0.80 and 0.90 over 0.05; 0.02 and 0.1 m/s downward; 27.5 and 110 s | P2:566-575, in section 6, named by P2:706; `RULE4.md:14` | given |
~~~

**8e** `t/CRITERIA.md:101`. P2:306 is the filter-on row, so it does not cover one column.

Old:

~~~text
| transient | size of the starts | 1e-4 K | P2:306 | proposed |
~~~

New:

~~~text
| transient | size of the starts | 1e-4 K, by the size measure of point 11 | 8 columns with the filter: P2:306, P2:314. One column: no recorded run at this size; the recorded ones used 1e-3 K (P2:307) | proposed |
~~~

## Question 9: yes, closure on at gate 0 in both arms

- "After" is A with the closure at gate 0: `PART2.md:697` at `3ab83656dab2479698166d341f8fc9bcfbdd134d`.
- Off is not possible: the prototype refuses its key without the vertical closure, `src/implicit/vic_net_flux.cpp:184` at jihenghu/snapy `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47`.
- The recorded 2e-5 and 6.2e-4 K are for the closure off: `PART2.md:703-704` and `results2.txt:206`, `:8` at `3ab83656dab2479698166d341f8fc9bcfbdd134d`.
- No L5 criterion uses a recorded value: `PART2.md:762` at `3ab83656dab2479698166d341f8fc9bcfbdd134d` asks only that the two arms are bitwise equal.

The first text is for the plan at jihenghu/snapy `a0c884cdc30d9a152790bdd511c4f8b1a11c36a5`.

**9a** `notes/454_net_flux_solve/prototype-plan-454-v2.md:179`, part of the line.

Old:

~~~text
because L5 repeats each test as it was run and the recorded runs used `true` (`tests/test_vic_counterflow.py:33` at jihenghu/snapy `3ab83656dab2479698166d341f8fc9bcfbdd134d`; agreed: Sihe 1798470213, Xinyue, and me);
~~~

New:

~~~text
because L5 repeats each test with the limiter setting it was run with, and the recorded runs used `true` (`tests/test_vic_counterflow.py:33` at jihenghu/snapy `3ab83656dab2479698166d341f8fc9bcfbdd134d`; agreed: Sihe 1798470213, Xinyue, and me). In L5 the closure is on at gate 0 in both arms of all five tests, because design A refuses to run without it. The recorded values quoted for T1 and T2 (2e-5 and 6.2e-4 K) were run with the closure off, and T3 at g = 0 with gate 0.01, so new and recorded values cannot be compared directly. L5 compares only its own two arms, so it uses no recorded value;
~~~

**9b** `t/CRITERIA.md:111`. Replaces "The two texts differ", which stops being true once plan line 179 has the text in 9a.

Old:

~~~text
- **9 (proposed). Closure in T1 and T2: on in both arms.** The scripts have it on (P2:697, "'After' is A with the closure, gate 0"). The recorded values of T1 and T2 are for the closure off (P2:703-704, DR:168-169), while PL:179 says L5 "repeats each test as it was run". The two texts differ.
~~~

New:

~~~text
- **9 (proposed). Closure in T1 and T2: on at gate 0 in both arms**, as in T3 to T5 (P2:697, "'After' is A with the closure, gate 0"). Design A refuses to run without it. The recorded values of T1 and T2 are for the closure off (P2:703-704, DR:168-169), so new and recorded values cannot be compared directly. L5 compares only its own two arms and uses no recorded value.
~~~

## Question 10: yes, with this text

No source defines this case. The nearest text is `notes/454_net_flux_solve/rule-draft-454-v2.md:21` at jihenghu/snapy `a0c884cdc30d9a152790bdd511c4f8b1a11c36a5`: "A rejected or stopped run is reported, not left out." The scoring of a rejected step that it follows is in lines 205-206 of the same file.

The last sentence of the new text, on killed jobs, is my addition. The text goes in as a new list item after line 206. The `CRITERIA.md` side is the last edit of point 2.

**10** `notes/454_net_flux_solve/rule-draft-454-v2.md:206`, part of the line.

Old:

~~~text
limit-off rejected is undecided; both rejected is undecided.
~~~

New:

~~~text
limit-off rejected is undecided; both rejected is undecided.
- **L3, L5 and L6, errors and values that are not finite:** a run in which a step ends with an error, or leaves any value of the state not finite, stops there. It is treated in its arm like a run with a rejected step at that step, for the reference step of L6's transient too. It is never a pass and never left out: it is listed with its step and cause. In L5 a pair with a cut stays "not covered", with the stop named beside it. An error from outside the solver, such as a killed job, is not a result: the run is repeated with nothing changed, and both are listed.
~~~

**L4 has the same gap:** it uses L3's runs, and no text says that a stopped run cannot pass L4. This does not hold up L3, L5 or L6.

## Question 11: yes with additions

These points were open in the sentence, and each would change a number. All sources are at `3ab83656dab2479698166d341f8fc9bcfbdd134d`.

| Point | Value | Source |
|---|---|---|
| window | 50 steps | `rule_k/fpart.py:11`, `filt.py:7` |
| size of a difference | largest of dT, 348 dp/p, 0.348 dv; no composition | `two.py:177` |
| growth factor | step(u0 + d) - step(u0), u0 never advanced, scaled back each step | `two.py:191-202` |
| start of the product | the first factor, not 1 | `rule_k/fpart.py:11` |
| starts | the 12 starts, contact at rest | `two.py:180-190` |
| start size | 1e-4 K on 8 columns; none for one column | `PART2.md:306`, `PART2.md:314` |
| early end | died out, or a gas departs by more than 2 % | `two.py:198`, `two.py:201` |
| the 1 % limit | unchanged | `PART2.md:763` |

`t/l6.py` at `981a85ffd35b5b132c4ede2e5e1067d8d7b6302b` already computes it this way. The first text is for the draft at jihenghu/snapy `a0c884cdc30d9a152790bdd511c4f8b1a11c36a5`; its old words end the *Transient* part of the line.

**11a** `notes/454_net_flux_solve/rule-draft-454-v2.md:206`, part of the line.

Old:

~~~text
The limit-on largest may be at most 1.01 times the limit-off largest.
~~~

New:

~~~text
The limit-on largest may be at most 1.01 times the limit-off largest. L6's transient is the largest running product of the growth factors over the first 50 steps from the contact at rest (0.80 over dry gas, without L3's noise), for the 12 starts of `notes/454_net_flux_solve/two.py:180-190` at jihenghu/snapy `3ab83656dab2479698166d341f8fc9bcfbdd134d`, each scaled to 1e-4 K, on 8 columns with L3's grid, filter and steps, and in one column with 384 layers, no filter, and steps of 110 and 27.5 s. The size of a difference is the largest of |dT| in K, 348 |dp/p| and 0.348 |dv| with v in m/s; composition is not in it. A step's growth factor is the size of step(u0 + d) - step(u0) divided by the size of d, with u0 always the undisturbed column; the difference is then scaled back to 1e-4 K. The product starts with the first factor, not with 1. A start that ends before 50 steps is listed with its number of steps.
~~~

**11b** `t/CRITERIA.md:113`. Same sentence as for the draft.

Old:

~~~text
- **11 (proposed). Sentence for DR:206,** which uses "transient" without a formula: "L6's transient is the largest running product of the growth factors over the first 50 steps from the contact at rest, for 12 starts of 1e-4 K, on 8 columns with L3's grid, filter and steps, and in one column with 384 layers, no filter, and steps of 110 and 27.5 s."
~~~

New:

~~~text
- **11 (proposed). Sentence for DR:206,** which uses "transient" without a formula: "L6's transient is the largest running product of the growth factors over the first 50 steps from the contact at rest (0.80 over dry gas, without L3's noise), for the 12 starts of `notes/454_net_flux_solve/two.py:180-190` at jihenghu/snapy `3ab83656dab2479698166d341f8fc9bcfbdd134d`, each scaled to 1e-4 K, on 8 columns with L3's grid, filter and steps, and in one column with 384 layers, no filter, and steps of 110 and 27.5 s. The size of a difference is the largest of |dT| in K, 348 |dp/p| and 0.348 |dv| with v in m/s; composition is not in it. A step's growth factor is the size of step(u0 + d) - step(u0) divided by the size of d, with u0 always the undisturbed column; the difference is then scaled back to 1e-4 K. The product starts with the first factor, not with 1. A start that ends before 50 steps is listed with its number of steps."
~~~

# Part 4: what was not tested

- **No script text here has been tried on a real snapy step.** The block, the solver and the floor record were made-up stand-ins. The real floor buffers may differ in shape or size from mine.
- How large the saved floor log gets if floors act in many steps.
- A crash of the whole process, such as a segmentation fault. These texts do not catch it.
- An error while a deck is built, or in the code after a step. These texts do not catch it; by its description, `628e8f9bbb1b0f97d281cff1ee419a3c8c6f2cc7` records the first.
- Whether `628e8f9bbb1b0f97d281cff1ee419a3c8c6f2cc7` and these texts merge cleanly: that commit is not public.
- Whether any L case meets the 2 % guard or a floor.
- The trial scripts and logs with the changed code. Repeat the short trial on both builds before the first L run.
- The F3 round-off exemption: any floor in an accepted step marks the run. Its sizes are saved, so F3 can be applied later without a rerun.
- `sustained-wind-setup.md`, which `STAGE4.md:57` at `3ab83656dab2479698166d341f8fc9bcfbdd134d` names for T5, is not at that commit. I cannot say whether it also fixes T5's cell width, cfl or noise.
