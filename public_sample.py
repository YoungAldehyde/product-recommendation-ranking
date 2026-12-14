"""Optional public replication. Download into temporary storage, retain aggregates only."""

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile
import hashlib
import shutil
import subprocess
import sys

SOURCE = "https://www.kaggle.com/api/v1/datasets/download/retailrocket/ecommerce-dataset/events.csv"
MEMBER = "events.csv"
CREDIT = "Retailrocket and Roman Zykov · [Events](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Rebuilt the eligible catalog at each cutoff from prior events. This example report uses the same license."
ROOT = Path(__file__).resolve().parent


def main():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        archive = folder / "download.zip"
        digest = hashlib.sha256()
        with urlopen(SOURCE, timeout=90) as source, archive.open("wb") as output:
            if not source.geturl().startswith("https://"):
                raise ValueError("Use a secure source")
            while block := source.read(1024 * 512):
                if output.tell() + len(block) > 100 * 1024**2:
                    raise ValueError("Unexpected archive size")
                digest.update(block)
                output.write(block)
        with ZipFile(archive) as bundle:
            members = [m for m in bundle.infolist() if Path(m.filename).name == MEMBER]
            if len(members) != 1 or members[0].file_size > 350 * 1024**2:
                raise ValueError("Expected a single data file")
            with bundle.open(members[0]) as raw, (folder / MEMBER).open("wb") as out:
                shutil.copyfileobj(raw, out)
        subprocess.run(
            [sys.executable, str(ROOT / "run.py"), "--events", MEMBER],
            check=True,
            cwd=folder,
        )
        report = folder / "reports"
        dest = ROOT / "reports" / "public"
        dest.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(report / "chart.png", dest / "chart.png")
        content = (report / "results.md").read_text(encoding="utf8")
        trailer = f"\n## Source\n\n{CREDIT}\n\nArchive SHA-256 `{digest.hexdigest()}`\n"
        (dest / "results.md").write_text(content + trailer, encoding="utf8")


if __name__ == "__main__":
    main()
