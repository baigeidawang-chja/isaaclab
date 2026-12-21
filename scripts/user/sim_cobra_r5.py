"""All R5 rollouts use the same R3 physics, observation and scoring path."""
import sys
from pathlib import Path
import cobra_r5_config as config

config.bind()
folder=Path(sys.argv[sys.argv.index("--out")+1])
cfg=config.read(folder/"launch.json")["cfg"]
config.select_layout(cfg.get("layout","primary"))
if cfg["kind"]=="ppo":
    import ppo_cobra_r5

    ppo_cobra_r5.install()
import sim_cobra_r3  # noqa: E402,F401
