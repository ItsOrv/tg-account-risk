"""Command line entry point: tgrisk simulate | build | train."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .evaluate import evaluate
from .features import FEATURE_COLUMNS, WindowSpec, build_dataset
