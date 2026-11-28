from abc import ABC, abstractmethod
from pathlib import Path
import polars as pl


class BaseLoader(ABC):
    @abstractmethod
    def load(self, **kwargs) -> pl.DataFrame:
        """Lees data; de framework-pipeline valideert het WIM-contract."""
        raise NotImplementedError


class StudielinkLoader(BaseLoader):
    def load(self, path=None, **reader_options) -> pl.DataFrame:
        if path is None:
            raise ValueError("Een datapad is verplicht")
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        readers = {
            ".csv": pl.read_csv,
            ".xlsx": pl.read_excel,
            ".xls": pl.read_excel,
            ".parquet": pl.read_parquet,
        }
        reader = readers.get(path.suffix.lower())
        if reader is None:
            raise ValueError(f"Ongesteund bestandsformaat: {path.suffix}")
        return reader(path, **reader_options)


class WeeklyCountsLoader(StudielinkLoader):
    """Generieke bestandsloader; instellingsspecifieke normalisatie is custom."""
