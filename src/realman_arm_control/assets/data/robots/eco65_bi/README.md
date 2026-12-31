# ECO65-B

The standard six-axis model (without the optional 6F or 6FB force sensor) comes from
[RealManRobot/ros2_rm_robot, humble](https://github.com/RealManRobot/ros2_rm_robot/tree/humble/rm_description).
The original urdf/rm_eco65.urdf (Git blob c928ac4fb14d8b4a514638e1be0182ad66ad9271)
was adapted to use the same link masses as the ECO65-B model in the local panda_eco65
project: 1.065, 1.508, 2.023, 1.886, 0.570, 0.641 and 0.107 kg, for a total
of 7.8 kg without the hand. The base mass is a residual estimate, not a measurement.
The original link frames, centers of mass and meshes are retained, and each inertia
tensor is scaled by its mass ratio (a uniform-density approximation, not an identified
inertia). The meshes are unchanged upstream copies. SHA256SUMS pins the adapted snapshot.
The Panda hand is a separate simulation accessory. The project gains and armature are
simulation defaults, not manufacturer settings. The task can override velocity limits.

Regenerate from the realman_arm_control project directory using urdf_usd_converter 0.3.2.

```bash
E=src/realman_arm_control/assets/data/robots/eco65_bi
(cd "$E" && sha256sum -c SHA256SUMS)
.venv/bin/urdf_usd_converter --no-physics-scene --package rm_description="$PWD/$E" "$E/rm_eco65.urdf" "$E/usd"
.venv/bin/python scripts/build_eco65_panda_hand_usd.py
```
