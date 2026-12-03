"""Build a deployable model archive with only the posting fields used by the dashboard."""

import csv
import io
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.prepare_vercel_model import JOB_COLUMNS, MODEL_FILES

DATA_DIR = Path("data")


def package_model() -> Path:
    source = DATA_DIR / "skill_model"
    output = DATA_DIR / "skill-model-dashboard.tar.gz"
    jobs = io.StringIO(newline="")
    with (source / "jobs.csv").open(encoding="utf-8", newline="") as full_jobs:
        rows = csv.DictReader(full_jobs)
        if not set(JOB_COLUMNS).issubset(rows.fieldnames or []):
            raise ValueError("The saved jobs.csv is missing fields needed for job matching.")
        writer = csv.DictWriter(jobs, fieldnames=JOB_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    contents = jobs.getvalue().encode("utf-8")

    with NamedTemporaryFile(dir=DATA_DIR, delete_on_close=False) as temporary:
        with tarfile.open(fileobj=temporary, mode="w:gz", compresslevel=3) as archive:
            for name in MODEL_FILES:
                if name != "jobs.csv":
                    archive.add(source / name, arcname=f"skill_model/{name}")
            member = tarfile.TarInfo("skill_model/jobs.csv")
            member.size = len(contents)
            archive.addfile(member, io.BytesIO(contents))
        temporary.close()
        Path(temporary.name).replace(output)
    return output


if __name__ == "__main__":
    print(package_model())
