from pathlib import Path
import yaml
from .profile import ForecastProfile


class ProfileLoader:
    def __init__(self, profiles_dir):
        self.profiles_dir = Path(profiles_dir)

    def load_profile(self, profile_name):
        path = self.profiles_dir / f"{profile_name}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"Profile niet gevonden: {path}")
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Profile YAML moet een mapping bevatten")
        return ForecastProfile.model_validate(config)
