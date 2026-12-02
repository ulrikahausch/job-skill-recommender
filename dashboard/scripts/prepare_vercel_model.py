"""Fetch the saved dashboard model during a Vercel build."""

import csv
import io
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

MODEL_FILES = (
    "binary.npz", "groups.npz", "idf.npy", "jobs.csv", "job_titles.joblib", "model.json", "rules.csv",
    "skill_frequency.csv", "skill_graph.npz", "svd_components.npy",
    "svd_jobs.npy", "tfidf.npz",
)
JOB_COLUMNS = ("job_title", "company", "job_location", "job_skills")


def prepare_model(url: str, data_dir: Path) -> None:
    model_dir = data_dir / "skill_model"
    if all((model_dir / name).is_file() for name in MODEL_FILES):
        return

    if urlsplit(url).scheme != "https":
        raise ValueError("Set MODEL_ARCHIVE_URL to a signed HTTPS download link.")

    with tempfile.TemporaryFile() as download:
        try:
            with urlopen(url, timeout=60) as response:
                if urlsplit(response.geturl()).scheme != "https":
                    raise ValueError("The model download must stay on HTTPS.")
                shutil.copyfileobj(response, download)
        except OSError:
            raise ValueError("Could not download the model. Check that the signed link is valid.") from None

        download.seek(0)
        try:
            with tarfile.open(fileobj=download, mode="r:gz") as archive:
                members = [archive.getmember(f"skill_model/{name}") for name in MODEL_FILES]
                if any(not member.isfile() for member in members):
                    raise ValueError("The model archive must contain regular files.")
                with io.TextIOWrapper(archive.extractfile("skill_model/jobs.csv"), encoding="utf-8", newline="") as jobs:
                    columns = next(csv.reader(jobs), [])
                if not set(JOB_COLUMNS).issubset(columns):
                    raise ValueError("Rebuild the model archive with python -m scripts.package_dashboard_model.")
                archive.extractall(data_dir, members=members, filter="data")
        except (tarfile.TarError, KeyError, EOFError):
            raise ValueError("The download must be a gzip archive containing the saved skill_model/ files.") from None


if __name__ == "__main__":
    try:
        prepare_model(os.environ.get("MODEL_ARCHIVE_URL", ""), Path("data"))
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print("Saved model is ready in data/skill_model.")
