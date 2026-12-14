"""Small synthetic arms for exercising the PiPER adapter without station assets."""

from pathlib import Path
from xml.etree import ElementTree as ET


def write_test_urdf(folder: Path, *, visual: bool) -> Path:
    """Generate a toy chain with the adapter's joint names and two independent fingers."""
    robot = ET.Element("robot", name="test_arm")
    ET.SubElement(robot, "link", name="base_link")

    def connect(name, parent, child, kind="fixed", xyz="0 0 0"):
        ET.SubElement(robot, "link", name=child)
        joint = ET.SubElement(robot, "joint", name=name, type=kind)
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        ET.SubElement(joint, "origin", xyz=xyz)
        return joint

    parent = "base_link"
    for i, axis in enumerate(("0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "1 0 0"), 1):
        joint = connect(f"joint{i}", parent, f"link{i}", "revolute", "0.08 0 0.04")
        ET.SubElement(joint, "axis", xyz=axis)
        ET.SubElement(joint, "limit", lower="-3", upper="3", effort="10", velocity="5")
        parent = f"link{i}"

    if visual:
        connect("gripper_base_joint", "link6", "gripper_base")
    else:
        connect("flange_joint", "link6", "flange_link", xyz="0 0 0.0045")
        connect("gripper_base_joint", "flange_link", "gripper_base")
        connect("camera_joint", "gripper_base", "camera_link")
    for i, (lower, upper) in enumerate((("0", "0.035"), ("-0.035", "0")), 7):
        joint = connect(f"joint{i}", "gripper_base", f"finger{i}", "prismatic")
        ET.SubElement(joint, "axis", xyz="0 1 0")
        ET.SubElement(joint, "limit", lower=lower, upper=upper, effort="1", velocity="1")
    if visual:
        for link in robot.iter("link"):
            geometry = ET.SubElement(ET.SubElement(link, "visual"), "geometry")
            uri = f"package://piper_description/meshes/{link.attrib['name']}.STL"
            ET.SubElement(geometry, "mesh", filename=uri)

    filename = "piper_visual.urdf" if visual else "piper_description.urdf"
    path = folder / "piper_description" / "urdf" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        ET.ElementTree(robot).write(stream, encoding="utf-8")
    return path
