"""Adversarial "shape zoo": composable generators of weird MLflow data for invariant tests."""
from .gen import Zoo, ZRun, build
from .sinks import write_mirror, write_mlflow
from .spec import AXES, SCALES, Scale, ZooSpec, random_spec, single_axis_specs

__all__ = ["AXES", "SCALES", "Scale", "Zoo", "ZRun", "ZooSpec", "build", "random_spec",
           "single_axis_specs", "write_mirror", "write_mlflow"]
