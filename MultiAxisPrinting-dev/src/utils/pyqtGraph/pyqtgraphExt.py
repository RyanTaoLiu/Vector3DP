from typing import Annotated, TypeVar
from pathlib import Path


class savePathAnnotated:
    path_type = 'savepath'
savePath = Annotated[Path, savePathAnnotated]
