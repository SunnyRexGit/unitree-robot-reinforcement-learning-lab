from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GO2W_XML = PROJECT_ROOT / "unitree_mujoco/unitree_robots/go2w/scene.xml"


def resolve_xml_path(raw_path: str | None) -> Path:
    """Resolve XML paths from any working directory."""

    if raw_path is None:
        return DEFAULT_GO2W_XML

    xml_path = Path(raw_path).expanduser()

    if xml_path.is_absolute() or xml_path.exists():
        return xml_path

    return PROJECT_ROOT / xml_path
