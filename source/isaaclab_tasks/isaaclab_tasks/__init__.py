# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing task implementations for various robotic environments."""

import os
import toml

# Conveniences to other module directories via relative paths
ISAACLAB_TASKS_EXT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
"""Path to the extension source directory."""

ISAACLAB_TASKS_METADATA = toml.load(os.path.join(ISAACLAB_TASKS_EXT_DIR, "config", "extension.toml"))
"""Extension metadata dictionary parsed from the extension.toml file."""

# Configure the module-level variables
__version__ = ISAACLAB_TASKS_METADATA["package"]["version"]

##
# Register Gym environments.
##

from .utils import import_packages

# The blacklist is used to prevent importing configs from sub-packages
_BLACKLIST_PKGS = ["utils", ".mdp"]
# Import all configs in this package
import_packages(__name__, _BLACKLIST_PKGS)

# Register local user tasks that live under namespace-package folders and are
# not discovered reliably by the recursive package importer.
import isaaclab_tasks.user.dreamerv3.env  # noqa: F401, E402
import isaaclab_tasks.user.project.config.Car4WD  # noqa: F401, E402
import isaaclab_tasks.user.traction_protective_control.config.car4wd  # noqa: F401, E402
import isaaclab_tasks.user.traction_protective_control.cobra_flex  # noqa: F401, E402
