"""Single-sided ramp and concentric steps for slides 11–12, all lengths in m."""
from math import radians, tan
from xml.etree import ElementTree as ET

from go2_rl.utils.config import load_config, project_path, positive_integer, finite_float


class Course:
    def __init__(self, kind):
        cfg = load_config("configs/tasks/single_terrain.yaml")
        if kind not in ("flat", "slope", "stairs"):
            raise ValueError(kind)
        self.kind = kind
        self.start = cfg["approach"]
        self.half = cfg[kind].get("summit_width", cfg["summit_width"])/2
        self.lane = cfg["lane_half_width"]
        self.hold = cfg["hold_seconds"]
        spec = cfg[kind]
        if kind == "stairs":
            self.count = positive_integer(spec["steps"], "steps")
            self.rise = finite_float(spec["rise"], "rise", minimum=0.001)
            self.tread = finite_float(spec["tread"], "tread", minimum=0.01)
            self.run = (self.count-1)*self.tread
            self.height = self.count*self.rise
        elif kind == "slope":
            self.run = finite_float(spec["run"], "run", minimum=0.01)
            self.count = positive_integer(spec["segments"], "segments")
            angle = spec["max_angle_deg"]
            if self.count < 2 or not 0 < angle < 45:
                raise ValueError("Expected at least two segments and a peak slope below 45 degrees")
            self.friction = finite_float(spec["sliding_friction"], "sliding_friction", minimum=0.01)
            self.dx = self.run / self.count
            self.profile = [0.]
            for i in range(self.count):
                gradient = tan(radians(angle * i / (self.count - 1)))
                self.profile.append(self.profile[-1] + self.dx * gradient)
            self.height = self.profile[-1]
        else:
            self.run = spec["distance"]-self.start
            self.height = 0.
        if not (self.start >= 0.5 and self.half > self.lane > 0 and self.hold > 0):
            raise ValueError("Invalid course dimensions")
        self.crest = self.start + self.run
        self.center = self.crest + self.half
        self.path = project_path(f"assets/robots/go2/scene_{kind}.xml")

    def elevation(self, x, y):
        if self.kind == "flat":
            return 0.
        if self.kind == "slope":
            if abs(y) > self.half or x < self.start or x > self.center + self.half:
                return 0.
            if x >= self.crest:
                return self.height
            u = (x-self.start)/self.dx
            i = min(int(u), self.count-1)
            return self.profile[i] + (u-i)*(self.profile[i+1]-self.profile[i])
        inward = self.half + self.run - max(abs(x-self.center), abs(y))
        if inward < 0:
            return 0.
        return self.rise * min(self.count, 1 + int((inward+1e-10)/self.tread))

    def xml(self):
        if self.kind == "flat":
            raise ValueError("Use the original flat MJCF")
        root = ET.parse(self.path.with_name("scene_flat.xml")).getroot()
        root.set("model", f"Go2 {self.kind}")
        root.find("statistic").attrib.update(center=f"{self.center} 0 {self.height/2}",
                                             extent=str(2*(self.half+self.run)))
        world = root.find("worldbody")
        if self.kind == "slope":
            # A single convex collision mesh would bridge over the concave ramp.
            end = self.run + 2 * self.half
            root.find("statistic").attrib.update(center=f"{self.start + end/2:g} 0 {self.height/2:g}",
                                                  extent=f"{end:g}")
            row = " ".join(f"{h/self.height:.12g}" for h in self.profile)
            ET.SubElement(root.find("asset"), "hfield", name="hill", nrow="9",
                          ncol=str(len(self.profile)), elevation=" ".join([row]*9),
                          size=f"{self.run/2} {self.half} {self.height} 0.02")
            # Override foot priority 1 only on this ramp and landing.
            surface = dict(priority="2", condim="6", friction=f"{self.friction} 0.02 0.01",
                           rgba="0.64 0.64 0.71 1")
            ET.SubElement(world, "geom", name="slope", type="hfield", hfield="hill",
                          pos=f"{self.start+self.run/2} 0 0", **surface)
            ET.SubElement(world, "geom", name="landing", type="box",
                          pos=f"{self.center} 0 {self.height/2}",
                          size=f"{self.half} {self.half} {self.height/2}", **surface)
        else:
            for i in range(self.count):
                r = self.half+self.run-i*self.tread
                ET.SubElement(world,"geom",name=f"step_{i+1}",type="box",
                              pos=f"{self.center:g} 0 {(i+0.5)*self.rise:.9g}",
                              size=f"{r:.9g} {r:.9g} {self.rise/2:.9g}",
                              rgba="0.61 0.61 0.68 1")
        ET.indent(root)
        return ET.tostring(root, encoding="unicode")+"\n"


if __name__ == "__main__":
    for name in ("slope","stairs"):
        course = Course(name)
        course.path.write_text(course.xml())
        print(course.path)


def stair_course(level):
    spec = load_config("configs/training_stairs.yaml")["levels"][level]
    course = Course("stairs")
    course.count = positive_integer(spec["steps"], "steps")
    course.rise = finite_float(spec["rise"], "rise", minimum=.001)
    course.height = course.count * course.rise
    course.run = (course.count-1) * course.tread
    course.crest = course.start + course.run
    course.center = course.crest + course.half
    course.path = course.path.with_name(f"scene_stairs_{round(100*course.rise):02d}cm.xml")
    return course
