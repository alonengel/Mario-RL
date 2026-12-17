"""Sanity check of the evaluator: the empty edit must change nothing."""
from evalpit import evaluate

evaluate({}, "NULL (no edit)")
