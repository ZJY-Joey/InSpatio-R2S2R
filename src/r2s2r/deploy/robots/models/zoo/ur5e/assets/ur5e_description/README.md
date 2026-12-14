# UR5e + DH AG95 Description

Follow the [local installation instructions](../../../README.md#rules) for the flattened
URDF (`urdf/ur5e.urdf`). For 3D rendering, obtain the meshes separately from the upstream
repositories below under their respective terms.

UR5e arm kinematic parameters:
- Source: https://github.com/UniversalRobots/Universal_Robots_ROS2_Description
- Branch checked: `rolling`
- Commit: `e2d047f87148396d7a5e3fddbe589c25a5b26578`
- Upstream mesh paths (not bundled here): `meshes/ur5e/visual`, `meshes/ur5e/collision`
- Copyright Universal Robots A/S and the `ur_description` contributors.
- [BSD-3-Clause](LICENSE) applies to the UR5e files at the pinned revision. The
  [upstream license section](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/blob/e2d047f87148396d7a5e3fddbe589c25a5b26578/README.md#license)
  limits the separate graphical documentation terms to meshes for UR8LONG, UR15, UR18, UR20 and UR30.

DH AG95 gripper kinematic parameters:
- Source: https://github.com/ian-chuang/dh_ag95_gripper_ros2
- Branch checked: `humble`
- Commit: `fc4f80fdfb3acae5626df4359aec1401cb71a9a3`
- Upstream mesh paths (not bundled here): `meshes/ag95/visual`, `meshes/ag95/collision`
- The [description package](https://github.com/ian-chuang/dh_ag95_gripper_ros2/blob/fc4f80fdfb3acae5626df4359aec1401cb71a9a3/dh_ag95_description/package.xml#L8)
  declares Apache-2.0. This package contains the [gripper macro](https://github.com/ian-chuang/dh_ag95_gripper_ros2/blob/fc4f80fdfb3acae5626df4359aec1401cb71a9a3/dh_ag95_description/urdf/dh_ag95_macro.xacro).
- The repository also has a [root MIT license](https://github.com/ian-chuang/dh_ag95_gripper_ros2/blob/fc4f80fdfb3acae5626df4359aec1401cb71a9a3/LICENSE).
  Check the terms for the specific files before redistributing a derived description or meshes.

The reference `urdf/ur5e.urdf` is flattened from the pinned Universal Robots YAML configs and AG95
xacro definitions.
