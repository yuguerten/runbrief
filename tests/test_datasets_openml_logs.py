"""Offline checks for final-only scalar replay of public OpenML evaluations."""
from mlflow_agent_retrieval.datasets.openml_logs import parse_evaluations
import pytest


def test_published_aggregate_folds_and_unusable_values():
    raw = b"""<oml:run xmlns:oml="http://openml.org/openml"><oml:output_data>
      <oml:evaluation repeat="0" fold="0"><oml:name>predictive_accuracy</oml:name><oml:value>0.6</oml:value></oml:evaluation>
      <oml:evaluation repeat="0" fold="1"><oml:name>predictive_accuracy</oml:name><oml:value>0.8</oml:value></oml:evaluation>
      <oml:evaluation repeat="0" fold="0"><oml:name>kappa</oml:name><oml:value>0.4</oml:value></oml:evaluation>
      <oml:evaluation><oml:name>kappa</oml:name><oml:value>0.5</oml:value></oml:evaluation>
      <oml:evaluation><oml:name>bad</oml:name><oml:value>NaN</oml:value></oml:evaluation>
      <oml:evaluation><oml:name>extra</oml:name><oml:value>not numeric</oml:value></oml:evaluation>
    </oml:output_data></oml:run>"""
    assert parse_evaluations(raw) == {"predictive_accuracy": 0.7, "kappa": 0.5}


def test_dtd_is_rejected():
    with pytest.raises(ValueError, match="DTD"):
        parse_evaluations(b'<!DOCTYPE example [<!ENTITY x "a">]><example>&x;</example>')
