"""R4 changes neither the reviewed R3 dispatch path nor the original scorer."""
import sys
from pathlib import Path
import cobra_r4_config as config

config.bind()
folder=Path(sys.argv[sys.argv.index("--out")+1])
if config.read(folder/"launch.json")["cfg"]["kind"]=="seam":
    config.EDGES[10]=config.SEAM

import sim_cobra_r3  # noqa: E402,F401
