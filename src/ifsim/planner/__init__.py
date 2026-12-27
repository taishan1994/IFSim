"""Public deployment prediction and optimization API."""
from .evaluate import (GIB, Memory, Prediction, Incompatible, validate, memory,
                       kv_row_width, cache_conversion, predict)
from .optimization import search

Prediction.__module__=__name__
__all__=["predict","search","Prediction","Memory","Incompatible","GIB",
         "validate","memory","kv_row_width","cache_conversion"]
