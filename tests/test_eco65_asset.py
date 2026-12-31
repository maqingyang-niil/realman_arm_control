"""Offline regression checks for the converted RealMan ECO65."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
from pxr import Usd, UsdPhysics

ASSET = Path(__file__).resolve().parents[1] / "src/realman_arm_control/assets/data/robots/eco65_bi"
LINK_MASSES = {"baselink": 1.065, "Link1": 1.508, "Link2": 2.023, "Link3": 1.886, "Link4": 0.570, "Link5": 0.641, "Link6": 0.107}


def test_eco65_with_hand():
    urdf = ET.parse(ASSET / "rm_eco65.urdf")
    stage = Usd.Stage.Open(str(ASSET / "usd/eco65_with_panda_hand.usda"))
    bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    assert {"hand", "left_finger", "right_finger"} <= bodies.keys()
    assert len(urdf.findall("link")) == 7
    assert sum(LINK_MASSES.values()) == pytest.approx(7.8)
    for link in urdf.findall("link"):
        name = link.get("name")
        mass = float(link.find("inertial/mass").get("value"))
        assert mass == pytest.approx(LINK_MASSES[name])
        assert UsdPhysics.MassAPI(bodies[name]).GetMassAttr().Get() == pytest.approx(mass)
        inertia = link.find("inertial/inertia")
        assert list(bodies[name].GetAttribute("newton:inertia").Get()) == pytest.approx(
            [float(inertia.get(key)) for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")], rel=1e-6
        )
    root = str(stage.GetDefaultPrim().GetPath())
    assert len(urdf.findall("joint")) == 6
    for joint in urdf.findall("joint"):
        converted = UsdPhysics.RevoluteJoint.Get(stage, root + "/Physics/" + joint.get("name"))
        limit = joint.find("limit")
        for key, attr in [("lower", converted.GetLowerLimitAttr()), ("upper", converted.GetUpperLimitAttr())]:
            assert math.radians(attr.Get()) == pytest.approx(float(limit.get(key)))
        drive = UsdPhysics.DriveAPI.Get(converted.GetPrim(), "angular")
        assert drive.GetMaxForceAttr().Get() == float(limit.get("effort"))
    mount = UsdPhysics.FixedJoint.Get(stage, root + "/Physics/panda_hand_mount_joint")
    assert mount.GetBody0Rel().GetTargets() == [bodies["Link6"].GetPath()]
    assert mount.GetBody1Rel().GetTargets() == [bodies["hand"].GetPath()]
