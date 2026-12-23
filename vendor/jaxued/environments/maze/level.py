# Derived from JaxUED by Samuel Coward (Apache-2.0; see package LICENSE).
# CCG retains the level data structure for generated mazes.
import chex
from flax import struct

@struct.dataclass
class Level:
    """This represents a level in the maze environment. The main features are the wall map, goal position, agent position and agent direction.
    """

    wall_map: chex.Array
    goal_pos: chex.Array
    agent_pos: chex.Array
    agent_dir: int
    width: int
    height: int
