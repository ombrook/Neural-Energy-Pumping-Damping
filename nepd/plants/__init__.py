from .cartpole import CartPole
from .induction_motor import InductionMotor
from .pendubot import PendubotVHC, VHCEnergy

__all__ = ["PLANTS", "CartPole", "InductionMotor", "PendubotVHC", "VHCEnergy"]

PLANTS = {"cartpole": CartPole, "induction_motor": InductionMotor, "pendubot_vhc": PendubotVHC}
