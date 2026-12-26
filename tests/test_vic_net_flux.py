"""integration/vic-net-flux (#454 study, design A): the key, what it refuses and
the decks it runs. test_vic_net_flux_solve.py checks the solve itself.

Every refusal must come from the key: the message names the key and the failed
setting, and the same deck with the key and the closure off still loads (except
more than one block in x1, which snapy's column solve itself refuses, at its
first solve).

usage: python test_vic_net_flux.py
"""

import copy
import os
import re
import subprocess
import sys
import tempfile
from typing import Dict

import torch
import yaml

import snapy

DECK = """
reference-state: {Tref: 0., Pref: 100000.}
species:
- {name: H2, composition: {H: 2}, cv_R: 2.5, phase: gas}
- {name: He, composition: {He: 1}, cv_R: 1.5, phase: gas}
- {name: H2O, composition: {H: 2, O: 1}, cv_R: 3., phase: gas}
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 8000., x2min: 0., x2max: 8000., x3min: 0., x3max: 1.}
  cells: {nx1: 16, nx2: 1, nx3: 1, nghost: 3}
distribute: {layout: slab, backend: gloo, nb2: 1, nb3: 1, blocks_per_process: 1}
dynamics:
  precision: float64
  equation-of-state: {type: ideal-moist, density-floor: 1.e-10, pressure-floor: 1.e-10, limiter: true}
  reconstruct:
    vertical: {type: weno5, scale: true, shock: true, consistent-temperature: true, consistent-temperature-umin: 0.}
    horizontal: {type: weno5, scale: true, shock: true}
  riemann-solver: {type: hllc}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: periodic, x2-outer: periodic, x3-inner: periodic, x3-outer: periodic}
integration: {type: rk3, cfl: 0.3, implicit-scheme: 1, vic-net-flux: donor, nlim: -1, tlim: 1.e9, ncycle_out: 0, execution: eager}
forcing: {const-gravity: {grav1: -10.}}
outputs: []
"""

KEY = "integration/vic-net-flux"
SWITCH = "test_only_closure_off"


def deck(**paths):
    """DECK with entries set by path (a__b__c=value); None removes the entry."""
    cfg = yaml.safe_load(DECK)
    for path, value in paths.items():
        *head, last = path.replace("_x_", "-").split("__")
        node = cfg
        for k in head:
            node = node.setdefault(k, {})
        if value is None:
            node.pop(last, None)
        else:
            node[last] = value
    return cfg


def options(cfg):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(cfg, f)
        f.flush()
        return snapy.MeshOptions.from_yaml(f.name)


def build(cfg):
    return snapy.Mesh(options(cfg))


def message(call, *args):
    """The first line of the error `call` raises; fails if it raises none."""
    try:
        call(*args)
    except Exception as err:  # pybind maps c10, yaml and std errors differently
        return str(err).split("\n")[0]
    raise AssertionError("accepted")


def off(cfg):
    """The deck with the design A key and the closure off."""
    cfg = copy.deepcopy(cfg)
    cfg["integration"].pop("vic-net-flux", None)
    for side in ("vertical", "horizontal"):
        cfg["dynamics"]["reconstruct"].get(side, {}).pop("consistent-temperature", None)
    return cfg


def step(mesh):
    block = mesh.blocks[0]
    nx = [block.options.coord().nx1(), block.options.coord().nx2()]
    g = [3 if n > 1 else 0 for n in nx]
    w = torch.zeros(7, 1, nx[1] + 2 * g[1], nx[0] + 2 * g[0], dtype=torch.float64)
    w[0], w[4], w[5], w[6] = 0.1, 1.0e5, 0.2, 0.1
    state = mesh.initialize([{"hydro_w": w}])[0]
    mesh.forward(state, 0.1, 0)
    return state[0]["hydro_u"]


V = "dynamics__reconstruct__vertical__consistent-temperature"
H = "dynamics__reconstruct__horizontal__consistent-temperature"
CLOUD = {"name": "H2O(l)", "composition": {"H": 2, "O": 1}, "cv_R": 9.0, "phase": "liquid"}

# name, deck entries, the failed setting as the message names it, and whether
# the matching deck with the key and the closure off loads
REFUSED = [
    ("scheme 9", {"integration__implicit-scheme": 9}, "integration/implicit-scheme 1, got 9"),
    ("scheme 0", {"integration__implicit-scheme": 0}, "integration/implicit-scheme 1, got none or 0"),
    ("no scheme", {"integration__implicit-scheme": None}, "integration/implicit-scheme 1, got none or 0"),
    ("graph capture", {"integration__execution": "cuda-graph"}, "integration/execution eager"),
    ("strict auto", {"integration__execution": "auto", "integration__execution-strict": True}, "integration/execution-strict false"),
    ("fp32", {"dynamics__precision": "float32"}, "dynamics/precision float64, got float32"),
    ("fp32 solve", {"integration__implicit-precision": "float32"}, "integration/implicit-precision auto or float64"),
    ("perturbation-flux", {"dynamics__anomaly": True, "dynamics__perturbation-flux": True}, "dynamics/perturbation-flux false"),
    ("anomaly", {"dynamics__anomaly": True}, "dynamics/anomaly false"),
    ("x1-mass-covariance", {"dynamics__x1-mass-covariance": True}, "dynamics/x1-mass-covariance false"),
    ("x1 flux off", {"dynamics__disable-flux-x1": True}, "dynamics/disable-flux-x1 false"),
    ("non-hydrostatic", {"forcing__const-gravity__non-hydrostatic": 0.5}, "forcing/const-gravity/non-hydrostatic 1, got 0.5"),
    ("rk2", {"integration__type": "rk2"}, "integration/type rk3, got rk2"),
    ("rk3s4", {"integration__type": "rk3s4"}, "integration/type rk3, got rk3s4"),
    ("stretched x1", {"geometry__cells__x1rat": 1.05}, "uniform x1 spacing"),
    ("conversion order", {"dynamics__conversion-order": 4}, "dynamics/conversion-order 2, got 4"),
    ("coriolis", {"forcing__coriolis": {"omega1": 1.0e-4}}, "no forcing/coriolis"),
    ("body heat", {"forcing__body-heat": {}}, "const-gravity as the only forcing"),
    ("bottom heat", {"forcing__bot-heat": {}}, "const-gravity as the only forcing"),
    ("top cooling", {"forcing__top-cool": {}}, "const-gravity as the only forcing"),
    ("bottom temperature", {"forcing__relax-bot-temp": {"btemp": 300.0, "tau": 1.0}}, "const-gravity as the only forcing"),
    ("bottom composition", {"forcing__relax-bot-comp": {"species": ["H2O"], "xfrac": [0.1], "tau": 1.0}}, "const-gravity as the only forcing"),
    ("bottom velocity", {"forcing__relax-bot-velo": {"tau": 1.0}}, "const-gravity as the only forcing"),
    ("top sponge", {"forcing__top-sponge-lyr": {"tau": 1.0, "width": 1000.0}}, "const-gravity as the only forcing"),
    ("bottom sponge", {"forcing__bot-sponge-lyr": {"tau": 1.0, "width": 1000.0}}, "const-gravity as the only forcing"),
    ("riemann", {"dynamics__riemann-solver__type": "lmars"}, "dynamics/riemann-solver/type hllc, got lmars"),
    ("diffusion", {"forcing__diffusion": {"nu_iso": 1.0}}, "no forcing/diffusion"),
    ("scalars", {"scalar": {"nvar": 1}}, "no passive scalars (scalar/nvar 0), got 1"),
    ("nasa9 heat capacity", {"reference-state__use-nasa9-cp": True}, "constant heat capacities"),
    ("H2 heat capacity", {"reference-state__use-h2-cp": True}, "constant heat capacities"),
    ("condensate", {"species": yaml.safe_load(DECK)["species"] + [CLOUD]}, "gas species only"),
    ("inner end", {"boundary-condition__external__x1-inner": "outflow"}, "boundary-condition/external/x1-inner reflecting or custom"),
    ("outer end", {"boundary-condition__external__x1-outer": "outflow"}, "boundary-condition/external/x1-outer reflecting or custom"),
    ("periodic ends", {"boundary-condition__external__x1-inner": "periodic", "boundary-condition__external__x1-outer": "periodic"}, "boundary-condition/external/x1-inner reflecting or custom"),
    ("no gravity", {"forcing__const-gravity": None}, "forcing/const-gravity"),
    ("gravity in x2", {"forcing__const-gravity__grav2": -1.0}, "gravity along x1 only"),
    ("gravity in x3", {"forcing__const-gravity__grav3": -1.0}, "gravity along x1 only"),
    ("x2 flux off", {"dynamics__disable-flux-x2": True}, "dynamics/disable-flux-x2 false"),
    ("x3 flux off", {"dynamics__disable-flux-x3": True}, "dynamics/disable-flux-x3 false"),
    ("flux covariance off", {"dynamics__flux-covariance": False}, "dynamics/flux-covariance true"),
    ("wall clamp off", {"dynamics__wb-wall-clamp": False}, "dynamics/wb-wall-clamp true"),
    ("level-set velocity", {"dynamics__level-set-velocity": True}, "dynamics/level-set-velocity false"),
    ("axial momentum", {"dynamics__conserve-axial-momentum": "transport"}, "dynamics/conserve-axial-momentum off, got transport"),
    ("vertical reconstruction", {"dynamics__reconstruct__vertical__type": "plm"}, "dynamics/reconstruct/vertical/type weno5, got plm"),
    ("horizontal reconstruction", {"dynamics__reconstruct__horizontal__type": "plm"}, "dynamics/reconstruct/horizontal/type weno5, got plm"),
    ("x2 ends", {"boundary-condition__external__x2-inner": "outflow", "boundary-condition__external__x2-outer": "outflow", "geometry__cells__nx2": 16}, "boundary-condition/external/x2-inner periodic or reflecting"),
    ("x3 ends", {"boundary-condition__external__x3-inner": "outflow", "boundary-condition__external__x3-outer": "outflow", "geometry__cells__nx3": 16}, "boundary-condition/external/x3-inner periodic or reflecting"),
    ("closure off", {V: False}, "vertical/consistent-temperature true"),
    ("closure absent", {V: None}, "vertical/consistent-temperature true"),
    ("gate", {V + "-umin": 0.01}, "vertical/consistent-temperature-umin 0, got 0.01"),
    ("default gate", {V + "-umin": None}, "vertical/consistent-temperature-umin 0, got 0.01"),
    ("horizontal gate", {H: True}, "horizontal/consistent-temperature-umin 0, got 0.01"),
    ("closure off, no species", {V: False, "species": yaml.safe_load(DECK)["species"][:1]}, "vertical/consistent-temperature true"),
    ("closure off, one x1 cell", {V: False, "geometry__cells__nx1": 1, "geometry__cells__nx2": 16}, "vertical/consistent-temperature true"),
]


def refusal(name, entries, setting):
    def test():
        cfg = deck(**entries)
        said = message(build, cfg)
        assert KEY + " requires" in said and setting in said, (name, said)
        build(off(cfg))
        print(f"refused  {name}: {said}")

    return test


# one test per setting
for row in REFUSED:
    globals()["test_refuses_" + re.sub("[^a-z0-9]+", "_", row[0].lower())] = refusal(*row)


def test_refuses_perturbation():
    with open(os.path.join(os.path.dirname(__file__), "test_reference_column.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["integration"]["implicit-scheme"] = 1
    build(cfg)
    cfg["integration"]["vic-net-flux"] = "donor"
    said = message(build, cfg)
    assert KEY + " requires dynamics/perturbation false" in said, said
    print("refused  perturbation:", said)


def test_refuses_ideal_gas():
    cfg = deck(**{"dynamics__equation-of-state": {"type": "ideal-gas", "gammad": 1.4, "weight": 0.029, "limiter": False}, "species": None, "reference-state": None})
    said = message(build, cfg)
    assert KEY + " requires dynamics/equation-of-state/type ideal-moist, got ideal-gas" in said, said
    build(off(cfg))
    print("refused  equation of state:", said)


def test_refuses_sedimentation():
    cfg = deck(species=yaml.safe_load(DECK)["species"] + [CLOUD])
    cfg["sedimentation"] = {"radius": {"H2O(l)": 1.0e-5}, "density": {"H2O(l)": 1000.0}, "const-vsed": {"H2O(l)": -1.0}}
    said = message(build, cfg)
    assert KEY + " requires no sedimentation block" in said, said
    build(off(cfg))
    print("refused  sedimentation:", said)


def test_refuses_curved_grids():
    # the face areas grow with height as r^2: the message names the grid and the areas
    for kind, bounds in (
        ("spherical-polar", {"x1min": 1.0e6, "x1max": 1.1e6, "x2min": 1.0, "x2max": 1.1, "x3min": 0.0, "x3max": 0.1}),
        ("gnomonic-equiangle", {"x1min": 1.0e6, "x1max": 1.1e6, "x2min": -0.7, "x2max": 0.7, "x3min": -0.7, "x3max": 0.7}),
    ):
        cfg = deck(geometry__type=kind, geometry__bounds=bounds, geometry__cells={"nx1": 8, "nx2": 8, "nx3": 8, "nghost": 3})
        block = build(off(cfg)).blocks[0]
        r = dict(block.named_buffers())["coord.x1f"]
        assert float(r[-4] / r[3]) ** 2 > 1.1, (kind, r)
        said = message(build, cfg)
        assert KEY + " requires geometry/type cartesian, got " + kind in said, said
        assert "face areas that vary with height" in said, said
        print("refused  " + kind + ":", said)


def test_refuses_user_forcing():
    class Nothing(torch.nn.Module):
        def forward(self, inputs: Dict[str, torch.Tensor], dt: float, stage: int) -> Dict[str, torch.Tensor]:
            return {"hydro_du": torch.zeros_like(inputs["hydro_u"])}

    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        torch.jit.script(Nothing()).save(f.name)
        mesh, plain = build(deck()), build(off(deck()))
        plain.blocks[0].set_user_stage_forcings([f.name])
        said = message(mesh.blocks[0].set_user_stage_forcings, [f.name])
        assert KEY + " requires no user stage forcing" in said, said
        # attached first, the key turned on afterwards: at the solve
        plain.blocks[0].options.hydro().icorr().net_flux("donor")
        assert KEY + " requires" in message(step, plain)
        plain.blocks[0].options.hydro().icorr().net_flux("off")
    step(plain)
    print("refused  user stage forcing:", said)


def test_refuses_cuda_block():
    # refused before the move, so a CPU build shows it too
    said = message(build(deck()).blocks[0].to, torch.device("cuda"))
    assert KEY + " requires a CPU block" in said, said
    print("refused  move to CUDA:", said)
    opts = options(deck())
    opts.block().layout().device("cuda")  # as a CUDA backend sets it
    said = message(snapy.Mesh, opts)
    assert KEY + " requires a CPU block" in said, said
    print("refused  CUDA block:", said)
    build(deck()).blocks[0].to(torch.device("cpu"))


def test_refuses_chemistry():
    import kintera

    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump({k: yaml.safe_load(DECK)[k] for k in ("reference-state", "species")}, f)
        f.flush()
        kinetics = kintera.KineticsOptions.from_yaml(f.name)
    said = message(build(deck()).blocks[0].set_chemistry, kinetics)
    assert KEY + " requires no chemistry" in said, said
    build(off(deck())).blocks[0].set_chemistry(kinetics)
    print("refused  chemistry:", said)


def test_refuses_x1_blocks():
    cfg = deck(distribute={"layout": "cubed", "backend": "gloo", "nb1": 2, "nb2": 1, "nb3": 1, "blocks_per_process": 2})
    said = message(build, cfg)
    assert KEY + " requires one block in x1 (distribute/nb1 1), got nb1 2" in said, said
    print("refused  two blocks in x1:", said)


def test_refuses_embedded_boundary():
    # snapy's own requirements for a cut cell with a column solve
    plain = {"dynamics__flux-covariance": False, "dynamics__eb-background-temperature": 300.0}
    block = build(deck()).blocks[0]
    x, y, z = [block.module("coord").buffer(f"x{d}f") for d in (1, 2, 3)]
    phi = (x - 1250.0).expand(z.numel(), y.numel(), -1)
    g = snapy.EmbeddedBoundaryGeometry.from_level_set(phi, x, y, z)
    said = message(block.set_embedded_boundary, g)
    assert KEY + " requires no embedded boundary" in said, said
    print("refused  embedded boundary:", said)
    build(off(deck(**plain))).blocks[0].set_embedded_boundary(g)


def test_values():
    for value in ("on", True, "Donor", ""):
        said = message(options, deck(**{"integration__vic-net-flux": value}))
        assert KEY + " must be off, donor, flux-recon or recon" in said, said
    print("refused  value:", said)
    # 454's key: refused with this key on, whether or not snapy has it
    said = message(options, deck(**{"integration__vic-cancel-counterflow": True}))
    assert KEY + " requires integration/vic-cancel-counterflow false" in said, said
    print("refused  #454's key:", said)


def test_off_is_the_default():
    plain = off(deck())
    hydro = options(plain).block().hydro()
    assert hydro.icorr().net_flux() == "off" and hydro.icorr().test_only_closure_off() is False
    u = step(build(plain))
    for value in ("off", False):  # PyYAML writes off as false
        cfg = copy.deepcopy(plain)
        cfg["integration"]["vic-net-flux"] = value
        assert options(cfg).block().hydro().icorr().net_flux() == "off"
        assert torch.equal(step(build(cfg)), u)
    # off needs no scheme
    build(deck(**{"integration__implicit-scheme": 0, "integration__vic-net-flux": "off"}))


def test_closure_guard_without_the_key():
    said = message(build, deck(**{"integration__vic-net-flux": None}))
    assert "consistent-temperature requires integration/implicit-scheme 0" in said, said
    print("refused  closure with scheme 1, key off:", said)


def solves(mesh):
    """The most repeats of a net-flux solve since the step began: 0, none ran."""
    return int(dict(mesh.blocks[0].named_buffers())["hydro.icorr.net_flux_stats"][0])


def test_supported_decks_run():
    plain = step(build(off(deck())))
    for value in ("donor", "flux-recon", "recon"):
        cfg = deck(**{"integration__vic-net-flux": value})
        assert options(cfg).block().hydro().icorr().net_flux() == value
        mesh = build(cfg)
        u = step(mesh)
        # the key's own solve ran, not the present one
        assert solves(mesh) > 0 and u.isfinite().all() and not torch.equal(u, plain), value
    assert not any("net_flux" in name for name, _ in build(off(deck())).blocks[0].named_buffers())
    for name, entries in (
        ("custom ends", {"boundary-condition__external__x1-inner": "custom", "boundary-condition__external__x1-outer": "custom"}),
        ("both closures", {H: True, H + "-umin": 0.0}),
        ("no species", {"species": yaml.safe_load(DECK)["species"][:1]}),
        ("straka's settings", {"dynamics__reconstruct__vertical__scale": False, "dynamics__reconstruct__vertical__shock": False, "dynamics__reconstruct__horizontal": {"type": "weno5", "scale": False, "shock": False}, "dynamics__equation-of-state__limiter": False, "geometry__cells__nx2": 16, "boundary-condition__external__x2-inner": "reflecting", "boundary-condition__external__x2-outer": "reflecting"}),
        ("filter", {"dynamics__acoustic-filter": True, "geometry__cells__nx2": 16}),
    ):
        if name == "no species":
            mesh = build(deck(**entries))
            w = torch.zeros(5, 1, 1, 22, dtype=torch.float64)
            w[0], w[4] = 0.1, 1.0e5
            state = mesh.initialize([{"hydro_w": w}])[0]
            mesh.forward(state, 0.1, 0)
        else:
            mesh = build(deck(**entries))
            step(mesh)
        assert solves(mesh) > 0, name
    # one x1 cell: snapy refuses any column solve there before it starts
    one = deck(**{"geometry__cells__nx1": 1, "geometry__cells__nx2": 16})
    said = message(step, build(one))
    assert "implicit scheme requires nb1 = 1" in said and message(step, build(off(one))) == said, said


def test_options_changed_after_the_build():
    # the key turned on, or a setting changed, on a built block: refused at the
    # solve, never the present solve
    mesh = build(off(deck()))
    mesh.blocks[0].options.hydro().icorr().net_flux("donor")
    assert KEY + " requires" in message(step, mesh)
    mesh = build(deck())
    mesh.blocks[0].options.hydro().recon1().consistent_temperature(False)
    assert "consistent-temperature true" in message(step, mesh)
    mesh = build(deck(**{V + "-umin": 0.0}))
    icorr = mesh.blocks[0].options.hydro().icorr()
    icorr.test_only_closure_off(True)
    mesh.blocks[0].options.hydro().recon1().consistent_temperature(False)
    assert "must be set before the block is built" in message(step, mesh)


def test_switch_is_not_a_deck_setting():
    closed = {V: False}
    for section in ("integration", "dynamics", "dynamics__reconstruct__vertical", "dynamics__reconstruct__horizontal", None):
        for name in ("test-only-closure-off", "test_only_closure_off", "vic-net-flux-test-only", "closure-off"):
            path = name if section is None else section + "__" + name
            cfg = deck(**closed, **{path: True})
            said = message(build, cfg)
            # an unknown entry of a section, else no effect: the closure is asked for
            path = path.replace("__", "/")
            assert "unknown key '" + path + "'" in said or V.replace("__", "/") + " true" in said, (path, said)
            print(f"refused  deck {path}: {said[:110]}")
    for value in ("donor test-only", "test-only", "closure-off"):
        message(options, deck(**closed, **{"integration__vic-net-flux": value}))


def switched(**entries):
    """The closure-off block by the explicit call, after one stage."""
    opts = options(deck(**{V: False}, **entries))
    opts.block().hydro().icorr().test_only_closure_off(True)
    mesh = snapy.Mesh(opts)
    return step(mesh), solves(mesh)


def test_switch():
    u, ran = switched()
    assert ran > 0 and u.isfinite().all()
    # the gate stays 0 on this path too, and every other refusal holds
    assert "umin 0, got 0.01" in message(switched_build, {V + "-umin": 0.01})
    assert "type hllc" in message(switched_build, {"dynamics__riemann-solver__type": "lmars"})
    # with the closure on, or without the key, the switch is refused
    for cfg, phrase in ((deck(), "consistent-temperature false"), (off(deck()), KEY + " on")):
        opts = options(cfg)
        opts.block().hydro().icorr().test_only_closure_off(True)
        said = message(snapy.Mesh, opts)
        assert "TEST ONLY" in said and phrase in said, said
        print("refused  switch:", said)


def switched_build(entries):
    opts = options(deck(**{V: False, **entries}))
    opts.block().hydro().icorr().test_only_closure_off(True)
    snapy.Mesh(opts)


def test_switch_label():
    # the line goes to the C++ log, so it is read from another process
    def log(flag):
        return subprocess.run([sys.executable, os.path.abspath(__file__), flag], capture_output=True, text=True, check=True).stdout

    lines = [l for l in log("--switched").splitlines() if "TEST ONLY" in l]
    assert len(lines) == 1 and re.search(KEY + " donor runs without", lines[0]), lines
    print("label   :", lines[0])
    assert "TEST ONLY" not in log("--plain")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if "--switched" in sys.argv:
        switched()
    elif "--plain" in sys.argv:
        step(build(deck()))
    else:
        failed = []
        for name, test in list(globals().items()):
            if name.startswith("test_"):
                try:
                    test()
                    print("PASS", name, flush=True)
                except Exception as err:
                    failed.append(name)
                    print("FAIL", name, type(err).__name__, str(err).split("\n")[0][:400], flush=True)
        if failed:
            sys.exit("failed: " + ", ".join(failed))
        print("OK")
