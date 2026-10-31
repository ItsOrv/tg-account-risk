import numpy as np
import pytest

from tgrisk.simulate import (
    SCORE_STATS,
    TRUST_LEVELS,
    SimulationConfig,
    simulate,
    transition_matrix,
)


def test_transition_matrix_is_row_stochastic():
    matrix = transition_matrix()
