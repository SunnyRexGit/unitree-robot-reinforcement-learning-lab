"""One continuous surface, with an elevated foundation beneath the stairs."""
from xml.etree import ElementTree as ET
from go2_rl.terrains.generator import Course, stair_course
from go2_rl.utils.config import load_config


class Route:
    kind = "route"

    def __init__(self):
        cfg = load_config("configs/training_route.yaml")["route"]
        self.ramp = Course("slope")
        self.ramp.start = cfg["approach"]
        self.ramp.crest = self.ramp.start + self.ramp.run
        self.ramp.center = self.ramp.crest + self.ramp.half
        stairs = stair_course(cfg["step_level"])
        self.count, self.rise, self.tread = stairs.count, stairs.rise, stairs.tread
        self.base_z = self.ramp.height
        self.height = self.base_z + stairs.height
        self.start = self.ramp.crest + cfg["landing"]
        self.crest = self.start + stairs.run
        self.end = self.crest + cfg["platform"]
        self.half, self.lane = self.ramp.half, self.ramp.lane
        self.center = self.end - self.half
        self.hold = cfg["hold_seconds"]
        self.path = stairs.path.with_name("scene_route.xml")

    def elevation(self, x, y):
        if abs(y) > self.half or x > self.end:
            return 0.
        if x < self.start:
            return self.ramp.elevation(x,y)
        return self.base_z + self.rise * min(self.count, 1 + int((x-self.start+1e-9)/self.tread))

    def xml(self):
        root = ET.fromstring(self.ramp.xml())
        root.set("model", "Go2 continuous route")
        root.find("statistic").attrib.update(center=f"{self.end/2} 0 {self.height/2}", extent=str(self.end))
        world = root.find("worldbody")
        world.find("geom[@name='landing']").attrib.update(
            pos=f"{(self.ramp.crest+self.end)/2} 0 {self.base_z/2}",
            size=f"{(self.end-self.ramp.crest)/2} {self.half} {self.base_z/2}")
        for i in range(self.count):
            left = self.start + i*self.tread
            ET.SubElement(world, "geom", type="box", name=f"step_{i+1}",
                          pos=f"{(left+self.end)/2} 0 {self.base_z+(i+.5)*self.rise}",
                          size=f"{(self.end-left)/2} {self.half} {self.rise/2}",
                          rgba="0.46 0.60 0.71 1" if i%2==0 else "0.62 0.75 0.84 1")
        ET.indent(root)
        return ET.tostring(root,encoding="unicode")+"\n"


if __name__ == "__main__":
    route = Route()
    route.path.write_text(route.xml())
    print(route.path, route.start, route.crest, route.height)
