"""Create a self-contained arXiv source archive from the four project folders."""

from __future__ import annotations

import argparse
import re
import shutil
import tarfile
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT = PROJECT_ROOT / "Manuscript"
REFERENCES = PROJECT_ROOT / "References"
FIGURES = PROJECT_ROOT / "Figures"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=MANUSCRIPT / "arxiv_source.tar.gz",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    main_text = (MANUSCRIPT / "main.tex").read_text(encoding="utf-8")
    figure_names = sorted(set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", main_text)))
    missing = [name for name in figure_names if not (FIGURES / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing manuscript figures: {missing}")

    with tempfile.TemporaryDirectory(prefix="transformer-arxiv-") as temporary:
        stage = Path(temporary) / "source"
        stage.mkdir()
        staged_text = main_text.replace(
            r"\graphicspath{{../Figures/}}", r"\graphicspath{{Figures/}}"
        ).replace(
            r"\bibliography{../References/references}", r"\bibliography{references}"
        )
        (stage / "main.tex").write_text(staged_text, encoding="utf-8")
        for name in ("macros.tex", "interact.cls", "tfs.bst"):
            shutil.copy2(MANUSCRIPT / name, stage / name)
        shutil.copy2(REFERENCES / "references.bib", stage / "references.bib")
        staged_figures = stage / "Figures"
        staged_figures.mkdir()
        for name in figure_names:
            shutil.copy2(FIGURES / name, staged_figures / name)

        temporary_archive = Path(temporary) / output.name
        with tarfile.open(temporary_archive, "w:gz") as archive:
            for path in sorted(stage.rglob("*")):
                archive.add(
                    path,
                    arcname=path.relative_to(stage),
                    recursive=False,
                )
        temporary_archive.replace(output)
    print(output)


if __name__ == "__main__":
    main()
