"""Import this package to register the first flat Go2 Gymnasium task."""

from gymnasium.envs.registration import register, registry

from .go2_env import Go2Env

if "Go2Flat-v0" not in registry:
    register(id="Go2Flat-v0", entry_point="go2_rl.envs.go2_env:Go2Env")

__all__ = ["Go2Env"]

for terrain in ("flat", "slope", "stairs"):
    name = f"Go2{terrain.title()}Course-v0"
    if name not in registry:
        register(id=name, entry_point="go2_rl.envs.course:CourseEnv", kwargs={"terrain": terrain})
