from pathlib import Path
import os

BaseYear = os.environ.get("BaseYear", "2015_2024")

PROJECT_ROOT = Path(os.environ.get("AIRLINE_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))) / BaseYear