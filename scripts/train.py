"""Launch flat trot or slope training from the project virtual environment."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

if __name__ == "__main__":
    from go2_rl.utils.config import project_path
    project_path("runs").mkdir(exist_ok=True)
    from go2_rl.training.runner import main
    main()
