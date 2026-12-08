"""Public OpenML result descriptions, normalized to one metric point per run."""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from urllib.request import urlopen
from xml.etree import ElementTree

from . import hub_logs as H

BASE = "https://www.openml.org"
TASKS = (31, 37, 59)
MAX_BYTES = 2 * 1024**2
NAMESPACES = {"oml": "http://openml.org/openml"}


def _cached(root: Path, name: str, url: str) -> bytes:
    path = root / name
    if path.exists():
        return path.read_bytes()
    with urlopen(url, timeout=15) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"{name} exceeds {MAX_BYTES} bytes")
    root.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    time.sleep(0.3)
    return data


def _json(root: Path, name: str, path: str) -> dict:
    return json.loads(_cached(root, name, f"{BASE}/api/v1/json/{path}"))


def _interleave(rows: list[dict]):
    groups = defaultdict(deque)
    for row in rows:
        groups[(row["uploader"], row["flow_id"])].append(row)
    while groups:
        for key in list(groups):
            group = groups[key]
            yield group.popleft()
            if not group:
                del groups[key]


def fetch(root: Path, tasks: tuple[int, ...], limit: int, log=print) -> None:
    for task in tasks:
        metadata = _json(root, f"task-{task}.json", f"task/{task}")["task"]
        source = next((d["data_set"] for d in metadata["input"] if d["name"] == "source_data"), {})
        dataset_id = int(source["data_set_id"])
        _json(root, f"data-{dataset_id}.json", f"data/{dataset_id}")
        rows = _json(root, f"runs-{task}.json", f"run/list/task/{task}/limit/100")["runs"]["run"]
        selected = []
        for row in _interleave(rows):
            if len(selected) >= limit:
                break
            run_id = int(row["run_id"])
            try:
                run = _json(root, f"run-{run_id}.json", f"run/{run_id}")["run"]
                files = run.get("output_data", {}).get("file", [])
                if isinstance(files, dict):
                    files = [files]
                description = next(f for f in files if f["name"] == "description")
                file_id = int(description["file_id"])
                raw = _cached(root, f"description-{run_id}.xml", f"{BASE}/data/download/{file_id}")
                if not parse_evaluations(raw):
                    continue
            except (OSError, StopIteration, KeyError, ValueError, ElementTree.ParseError) as error:
                log(f"skipped OpenML run {run_id}: {type(error).__name__}")
                continue
            selected.append(row)
        (root / f"selected-{task}.json").write_text(json.dumps(selected))
        log(f"OpenML task {task}: {len(selected)} public result descriptions")


def parse_evaluations(raw: bytes) -> dict[str, float]:
    """Prefer a published aggregate, otherwise average unique repeat/fold values."""
    if b"<!DOCTYPE" in raw.upper():
        raise ValueError("OpenML result descriptions may not declare a DTD")
    root = ElementTree.fromstring(raw)
    aggregate = {}
    folds = defaultdict(dict)
    for evaluation in root.findall(".//oml:output_data/oml:evaluation", NAMESPACES):
        name = evaluation.findtext("oml:name", namespaces=NAMESPACES)
        value = evaluation.findtext("oml:value", namespaces=NAMESPACES)
        if not name or not value:
            continue
        try:
            number = float(value)
        except ValueError:
            continue
        if not math.isfinite(number):
            continue
        if "fold" in evaluation.attrib:
            key = evaluation.get("repeat", "0"), evaluation.attrib["fold"]
            folds[name][key] = number
        elif "repeat" not in evaluation.attrib:
            aggregate[name] = number
    return {**{name: mean(values.values()) for name, values in folds.items()}, **aggregate}


def import_cached(client, root: Path, tasks: tuple[int, ...]):
    rows, metrics, sources = [], [], []
    for task in tasks:
        task_file = root / f"selected-{task}.json"
        if not task_file.exists():
            continue
        selected = json.loads(task_file.read_text())
        if not selected:
            continue
        first = json.loads((root / f"run-{selected[0]['run_id']}.json").read_text())["run"]
        dataset_id = int(first["input_data"]["dataset"]["did"])
        dataset = json.loads((root / f"data-{dataset_id}.json").read_text())["data_set_description"]
        name = f"openml/task-{task}-{dataset['name']}"
        spec = H.Spec(name, (), len(selected), "classification", ("predictive_accuracy",), "max")
        experiment_id = H.ensure_experiment(client, name, {"source": "openml", "openml.task": str(task)})
        sources.append((task, dataset_id, dataset["name"], dataset.get("licence", "unknown"), len(selected)))
        for item in selected:
            run_id = int(item["run_id"])
            info = json.loads((root / f"run-{run_id}.json").read_text())["run"]
            values = parse_evaluations((root / f"description-{run_id}.xml").read_bytes())
            wall = int(datetime.fromisoformat(item["upload_time"]).replace(tzinfo=timezone.utc).timestamp() * 1000)
            settings = info.get("parameter_setting", [])
            if isinstance(settings, dict):
                settings = [settings]
            params = {f"{p.get('component', 'flow')}.{p['name']}"[:250]: str(p["value"])[:500]
                      for p in settings if "name" in p and "value" in p}
            params["flow_id"] = str(item["flow_id"])
            tags = {"source.url": f"{BASE}/r/{run_id}", "source.license": "unknown",
                    "source.dataset_license": dataset.get("licence", "unknown"),
                    "openml.uploader_id": str(item["uploader"]), "openml.setup_id": str(item["setup_id"]),
                    "openml.flow": str(info.get("flow_name", ""))[:1000],
                    "source.metric_aggregation": "published aggregate or mean over published folds"}
            record = H.RunRecord(name, f"openml-{run_id}", params, tags,
                                 {key: [(0, value, wall)] for key, value in values.items()},
                                 wall, wall, {"log_format": "openml_description"})
            rid = H.write_run(client, experiment_id, record)
            row, series = H.ground_truth(record, spec)
            rows.append(dict(row, run_id=rid))
            metrics.extend(dict(m, run_id=rid) for m in series)
    return rows, metrics, sources
