"""Compose the RM65 and the converted Panda gripper into one articulation."""

import os
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

DATA = Path(__file__).resolve().parents[1] / "src/realman_arm_control/assets/data"
ARM = DATA / "robots/rm65_bi/usd/rm_65/rm_65.usda"
HAND = DATA / "grippers/panda_hand/hand.usda"
OUTPUT = ARM.with_name("rm_65_with_panda_hand.usda")

ROOT = "/rm_65_description"
LINK6 = ROOT + "/Geometry/base_link/Link1/Link2/Link3/Link4/Link5/Link6"
GRIPPER = LINK6 + "/PandaHand"
GRIPPER_BASE = GRIPPER + "/Geometry/hand"


def main() -> None:
    if not ARM.is_file() or not HAND.is_file():
        raise FileNotFoundError("The RM65 and converted Panda hand USDs must both exist.")

    stage = Usd.Stage.CreateNew(str(OUTPUT))
    robot = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    stage.SetDefaultPrim(robot)
    robot.GetReferences().AddReference("./" + ARM.name)

    gripper = UsdGeom.Xform.Define(stage, GRIPPER).GetPrim()
    gripper.GetReferences().AddReference(os.path.relpath(HAND, OUTPUT.parent))
    gripper.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physics")

    # The standalone hand's root is replaced by the existing RM65 root.
    stage.GetPrimAtPath(GRIPPER_BASE).RemoveAPI(UsdPhysics.ArticulationRootAPI)
    stage.GetPrimAtPath(GRIPPER_BASE).RemoveAppliedSchema("NewtonArticulationRootAPI")
    mount = UsdPhysics.FixedJoint.Define(stage, ROOT + "/Physics/panda_hand_mount_joint")
    mount.CreateBody0Rel().SetTargets([Sdf.Path(LINK6)])
    mount.CreateBody1Rel().SetTargets([Sdf.Path(GRIPPER_BASE)])

    stage.GetRootLayer().Save()
    print(f"Created {OUTPUT}")


if __name__ == "__main__":
    main()
