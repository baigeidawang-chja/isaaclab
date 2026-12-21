"""All R6 rollouts use the same R3 physics, observation and scoring path."""
import sys
from pathlib import Path
import cobra_r6_config as config

config.bind()
folder=Path(sys.argv[sys.argv.index("--out")+1])
cfg=config.read(folder/"launch.json")["cfg"]
config.select_layout(cfg.get("layout","primary"))
if cfg["model"] not in (config.BASELINE,config.FIFTH,"fitA/trained.pt"):
    from policy_cobra_r6 import install
    install()
if not cfg.get("full"):
    from data_cobra_r6 import record_prefix
    record_prefix()
if cfg["kind"]=="ppo":
    import ppo_cobra_r6

    ppo_cobra_r6.install()
import sim_cobra_r3  # noqa: E402,F401
