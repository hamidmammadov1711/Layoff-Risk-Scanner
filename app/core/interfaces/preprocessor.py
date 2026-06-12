from typing import Any, Protocol

import numpy as np


class IPreprocessor(Protocol):
    def transform(self, features: dict[str, Any]) -> np.ndarray:
        ...

    @property
    def feature_names(self) -> list[str]:
        ...
