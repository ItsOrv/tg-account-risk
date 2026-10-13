import numpy as np
import pandas as pd
import pytest

from tgrisk.features import FEATURE_COLUMNS, WindowSpec, build_dataset
from tgrisk.simulate import SimulationConfig, simulate


@pytest.fixture(scope="module")
def dataset():
