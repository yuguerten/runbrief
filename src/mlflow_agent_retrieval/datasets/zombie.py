"""Start a real MLP training run in this process and SIGKILL the process mid-training.

MLflow ends an active run as FINISHED from an ``atexit`` hook, so a run only stays RUNNING
when the process dies without cleanup (OOM killer, ``kill -9``, a laptop lid closing).
That is exactly what this does: it trains and logs normally until ``die_at_epoch`` and then
kills itself with SIGKILL, leaving a real zombie run behind.

    python -m mlflow_agent_retrieval.datasets.zombie '<json spec>'

The spec holds tracking_uri, experiment_id, task (regression|multiclass), cfg, data_seed,
name_seed, max_train, die_at_epoch, max_epochs, patience. The run id is printed first.
"""
from __future__ import annotations

import json
import os
import random
import signal
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import warnings  # noqa: E402

import mlflow  # noqa: E402

from . import data, mlp  # noqa: E402


def main(argv=None) -> None:
    spec = json.loads((argv or sys.argv[1:])[0])
    warnings.simplefilter("ignore")
    mlflow.set_tracking_uri(spec["tracking_uri"])
    if spec["task"] == "regression":
        sp = data.scaled(data.housing(spec["data_seed"], spec.get("max_train")))
    else:
        sp = data.digits(spec["data_seed"])
    random.seed(spec["name_seed"])
    run = mlflow.start_run(experiment_id=spec["experiment_id"])
    print(run.info.run_id, flush=True)
    mlp.log_params(spec["cfg"], spec.get("extra_params"))
    if spec.get("note"):
        mlflow.set_tag("mlflow.note.content", spec["note"])

    def die(ep: int) -> None:
        if ep >= spec["die_at_epoch"]:
            os.kill(os.getpid(), signal.SIGKILL)

    mlp.train(spec["task"], spec["cfg"], sp, max_epochs=spec["max_epochs"], patience=spec["patience"],
              budget_s=1e9, on_epoch=die)
    raise SystemExit("zombie run finished before die_at_epoch; lower it")


if __name__ == "__main__":
    main()
