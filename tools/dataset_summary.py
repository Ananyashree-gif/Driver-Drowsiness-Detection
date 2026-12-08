"""Print + save a summary of the eye dataset (samples per class / group) -> reports/dataset_summary.json"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cnn_model import dataset as ds
from src.utils.config import project_path


def main():
    root = project_path("data/processed/eyes")
    samples = ds.scan_eye_dataset(root)
    s = ds.summarize(samples)
    if not samples:
        print("No eye images found in", root); return 1
    out = {"all": s}
    sp = project_path("data/processed/eyes_split.json")
    if sp.exists():
        out["split"] = ds.summarize_split(ds.load_split(sp))
    project_path("reports").mkdir(exist_ok=True)
    project_path("reports/dataset_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
