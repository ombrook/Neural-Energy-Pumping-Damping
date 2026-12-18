"""Build plant + controller + closed loop from a config dict; rebuild from a checkpoint."""

import torch

from .closed_loop import ClosedLoop
from .controller import NEPDController
from .energies import LearnedQuadratic, Radial
from .plants import PLANTS, VHCEnergy


def build(cfg, device="cpu"):
    pc, cc = dict(cfg["plant"]), cfg["controller"]
    plant = PLANTS[pc.pop("name")](**pc)
    hp = dict(cc["hp"])
    kind = hp.pop("type")
    mech = cc.get("structure", "free") == "mechanical"
    assert not (mech and kind == "radial"), "structure: mechanical applies to mechanical plants only"
    xp_eq = tuple(plant.x_eq[:2])
    if kind == "vhc":
        osc = VHCEnergy(plant.spec, **hp)
    elif kind == "radial":
        osc = Radial(hp["Hp_star"], xp_eq)
    elif kind == "learned":
        osc = LearnedQuadratic(
            xp_eq=xp_eq,
            h_dim=cc.get("h_dim", 64),
            init=(cc.get("init") or {}).get("Hp"),
            mechanical=mech,
            const=bool({"Hp", "all"} & set(cc.get("constant") or [])),
            **hp,
        )
    else:
        raise ValueError(kind)
    ctrl = NEPDController(
        osc,
        plant.x_eq,
        cc.get("state_scale"),
        cc.get("h_dim", 64),
        cc.get("depth", 2),
        cc.get("pumping", "diagonal"),
        cc.get("j12", "affine"),
        cc.get("floors"),
        cc.get("init"),
        cc.get("structure", "free"),
        tuple(cc.get("constant") or ()),
        cc.get("j12_sign", 1.0),
    )
    cl = ClosedLoop(plant, ctrl, cfg.get("dx_max", 1e4)).to(device)
    return plant, ctrl, cl


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    plant, ctrl, cl = build(ck["cfg"], device)
    ctrl.load_state_dict(ck["model"])
    return plant, ctrl, cl, ck
