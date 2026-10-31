import numpy as np
import pytest

from tgrisk.simulate import (
    SCORE_STATS,
    TRUST_LEVELS,
    SimulationConfig,
    simulate,
    transition_matrix,
)

