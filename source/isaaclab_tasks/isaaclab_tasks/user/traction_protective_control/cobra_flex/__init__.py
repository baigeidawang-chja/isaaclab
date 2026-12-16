"""Independent Cobra Flex differential-drive simulation and deployment interface.

No Car4WD asset, Ackermann controller, or motor current conversion is imported.
"""

import gymnasium as gym

gym.register(id="Isaac-CobraFlex-Patrol-Direct-v0", entry_point=__name__ + ".patrol_env:PatrolEnv",
             disable_env_checker=True, order_enforce=False)
