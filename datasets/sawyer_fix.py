"""
sawyer_fix.py: free robosuite's Sawyer shoulder joint.

The Sawyer's link 0 rests on its own base mount. MuJoCo only skips contacts between a body and its
direct parent, and the mount is not link 0's direct parent, so that contact is simulated. Its
friction locks the shoulder pan joint (right_j0 never moves): the arm cannot swing sideways and
misses targets on its right by 1-3 cm. Excluding the contact pair frees j0 (reach error <= 2 mm
over the whole table).

Use the mixin on any robosuite environment class (it must come first in the bases):

    class MyEnv(SawyerShoulderFix, ManipulationEnv): ...
"""
import xml.etree.ElementTree as ET

BASE_BODY, LINK0_BODY = "right_arm_base_link", "right_l0"


def unlock_sawyer_shoulder(model):
    """Add <exclude> for every Sawyer in a compiled-to-be MJCF model (no-op for other robots)."""
    bodies = {b.get("name") for b in model.worldbody.iter("body")}
    done = {(e.get("body1"), e.get("body2")) for e in model.contact.iter("exclude")}
    for name in bodies:
        if name and name.endswith(BASE_BODY):
            pair = (name, name[: -len(BASE_BODY)] + LINK0_BODY)
            if pair[1] in bodies and pair not in done:
                ET.SubElement(model.contact, "exclude", body1=pair[0], body2=pair[1])


class SawyerShoulderFix:
    # Hook in right before MuJoCo compiles the model: subclasses finish building self.model in
    # their own _load_model *after* calling super(), so _load_model would be too early.
    def _initialize_sim(self, xml_string=None):
        if xml_string is None:
            unlock_sawyer_shoulder(self.model)
        super()._initialize_sim(xml_string)
