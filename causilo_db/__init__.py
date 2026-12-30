"""Run Causilo on database tables: fill the blank cells of a column."""

from .core import CausiloDBError, PartialPredictionError, Prediction, infer_task, predict_frame
from .related import Related
from .sql import predict_table, read_table

__version__ = "0.4.1"
__all__ = ["CausiloDBError", "PartialPredictionError", "Prediction", "Related", "infer_task", "predict_frame", "predict_table", "read_table"]
