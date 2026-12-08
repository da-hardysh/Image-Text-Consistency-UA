"""Build the release ZIP for the supervisor: code, trained models, offline model cache and one-click launchers.

    .venv/bin/python scripts/make_release.py                     # -> ../magisterska-program-release.zip
    .venv/bin/python scripts/make_release.py --stage /tmp/stage  # also (or with --no-zip only) unpack into a folder

What goes in (everything under the top folder ``magisterska-program/``, ASCII names only):

* the code: semconsist/, webapp/ (with static/examples), scripts/, tests/, notebooks/, README.md (its folder tree
  adapted to the archive), pytest.ini, requirements.txt and requirements-lock.txt (exact versions);
* launchers and the instruction from release/ at the top level (START_WINDOWS.bat, START_MACOS.command,
  start_linux.sh, RUN_TESTS_WINDOWS.bat, run_tests.sh, 00_START_HERE.txt);
* the trained models the web app loads by default (semconsist.pipeline.ConsistencyChecker.load):
  outputs/checkpoints/path_A, path_B (SigLIP 2 path B), decision.joblib (fitted on these two paths),
  decision_zero_shot.joblib (fallback without trained paths) and explain_params.json;
* the pretrained networks in an offline Hugging Face cache without symlinks:
  models_cache/hub/models--<org>--<name>/refs/main + snapshots/<commit>/<files> for SigLIP 2 and NLLB-200
  (model.safetensors only, not the duplicate pytorch_model.bin), and models_cache/ultralytics/yolo11n.pt;
* experiment results: outputs/results (summaries, metric tables, figures, scored_pairs.parquet; the per-seed and
  CLIP sub-folders without their large parquet files). Logs are left out.

Absolute paths of this computer are rewritten to project-relative ones (run_all.json, explain_params.json,
scored_pairs.parquet), and the build fails if any shipped file still contains one.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import stat
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from semconsist import config  # noqa: E402  (sets HF_HOME to ROOT/models_cache)

TOP = "magisterska-program"
DEFAULT_OUT = ROOT.parent / "magisterska-program-release.zip"
RELEASE_DIR = ROOT / "release"
MANIFEST_ARC = "scripts/release_manifest.json"

CODE_DIRS = ("semconsist", "webapp", "scripts", "tests", "notebooks")
TOP_FILES = ("README.md", "pytest.ini", "requirements.txt", "requirements-lock.txt")
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".ipynb_checkpoints", ".venv", ".git"}
SKIP_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".log", ".tmp"}

# Trained models the site loads by default (see module docstring) - nothing else from outputs/checkpoints.
CHECKPOINT_DIRS = ("path_A", "path_B")
CHECKPOINT_FILES = ("decision.joblib", "decision_zero_shot.joblib", "explain_params.json")
CHECKPOINT_DIR_FILES = ("meta.json", "head.pt", "text_layers.pt")

# Files transformers reads for each network (AutoModel / AutoTokenizer / AutoImageProcessor, AutoModelForSeq2SeqLM).
HF_FILES = {
    config.PATH_A_MODEL: ("config.json", "model.safetensors", "preprocessor_config.json", "special_tokens_map.json",
                          "tokenizer.json", "tokenizer.model", "tokenizer_config.json"),
    config.MT_MODEL: ("config.json", "generation_config.json", "model.safetensors", "sentencepiece.bpe.model",
                      "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"),
}
YOLO_WEIGHTS = config.ROOT / "models_cache" / "ultralytics" / config.YOLO_MODEL

RESULT_SUFFIXES = {".md", ".csv", ".json", ".png"}
RESULT_SUBDIRS = ("figures", "seed_43", "seed_44", "path_b_clip")
RESULT_KEEP_PARQUET = {"scored_pairs.parquet"}  # top level only; ~4 MB, inputs of scripts/eval_reliability.py

EXECUTABLE = {".sh", ".command"}
CRLF = {".bat", ".cmd"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".csv", ".ini", ".sh", ".command", ".bat", ".ipynb", ".html",
                 ".css", ".js", ".cfg", ".toml", ".yaml", ".yml"}


@dataclass
class Entry:
    arc: str                  # path inside TOP/
    src: Path | None = None   # file on disk (copied as is)
    data: bytes | None = None  # or generated / rewritten content
    executable: bool = False

    def size(self) -> int:
        return len(self.data) if self.data is not None else self.src.stat().st_size

    def mtime(self) -> float:
        return self.src.stat().st_mtime if self.src is not None else time.time()


# ---------------------------------------------------------------------------- collecting

def _skip(path: Path) -> bool:
    return (path.name in SKIP_NAMES or path.suffix in SKIP_SUFFIXES or ".pyc." in path.name
            or any(part in SKIP_DIRS for part in path.parts))


def tree(rel_dir: str) -> list[Entry]:
    base = ROOT / rel_dir
    out = []
    for path in sorted(base.rglob("*")):
        if path.is_file() and not _skip(path.relative_to(ROOT)):
            out.append(Entry(path.relative_to(ROOT).as_posix(), src=path, executable=path.suffix in EXECUTABLE))
    return out


def relativize(text: str) -> str:
    """Absolute paths of this project -> project-relative POSIX paths."""
    root = str(ROOT)
    text = text.replace(root + "/", "").replace(root + "\\", "")
    return text.replace(root, ".")


# README.md of the release: the folder tree describes the archive (launchers at the top level, no release/,
# models included, no datasets). Every anchor must match exactly once, so a README edit cannot slip through.
README_RELEASE_EDITS = (
    ("├── release/                    запускачі й інструкція для архіву (START_*.bat/.command/.sh, "
     "00_START_HERE.txt)\n",
     "├── 00_START_HERE.txt           інструкція з запуску (почніть з неї)\n"
     "├── START_WINDOWS.bat, START_MACOS.command, start_linux.sh   запуск сайту подвійним кліком\n"
     "├── RUN_TESTS_WINDOWS.bat, run_tests.sh                      запуск тестів\n"),
    ("├── data/raw/                   завантажені датасети\n",
     "├── data/raw/                   завантажені датасети (в архів не входять)\n"),
    ("├── data/processed/             пари, переклади, ознаки фото\n",
     "├── data/processed/             пари, переклади, ознаки фото (в архіві немає; сайт кладе сюди кеш перекладів)\n"),
    ("├── models_cache/               ваги нейромереж (завантажуються автоматично)\n",
     "├── models_cache/               ваги нейромереж (в архіві вже є: SigLIP 2, NLLB-200, YOLO11n)\n"),
)


def release_readme() -> bytes:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for old, new in README_RELEASE_EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"README.md: the line to adapt for the release is not found exactly once: {old!r}")
        text = text.replace(old, new)
    return text.encode("utf-8")


def code_entries() -> list[Entry]:
    entries = []
    for d in CODE_DIRS:
        entries += [e for e in tree(d) if e.arc != MANIFEST_ARC]
    for name in TOP_FILES:
        if name == "README.md":
            entries.append(Entry(name, data=release_readme()))
        else:
            entries.append(Entry(name, src=ROOT / name))
    return entries


def release_entries() -> list[Entry]:
    """Launchers and the instruction (release/) at the top level, with the right line endings."""
    out = []
    for path in sorted(RELEASE_DIR.iterdir()):
        if not path.is_file() or _skip(path):
            continue
        raw = path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            raw = raw[3:]
        text = raw.decode("utf-8").replace("\r\n", "\n")
        if path.suffix in CRLF:  # cmd.exe needs CRLF; a BOM would break the first line
            data = text.replace("\n", "\r\n").encode("utf-8")
        elif path.suffix == ".txt":  # Notepad: BOM to detect UTF-8, CRLF for old versions
            data = b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode("utf-8")
        else:  # shell scripts: LF only
            data = text.encode("utf-8")
        out.append(Entry(path.name, data=data, executable=path.suffix in EXECUTABLE))
    return out


def checkpoint_entries() -> list[Entry]:
    ck = config.CHECKPOINTS
    out = []
    for d in CHECKPOINT_DIRS:
        meta = json.loads((ck / d / "meta.json").read_text(encoding="utf-8"))
        if not meta.get("complete"):
            raise SystemExit(f"{ck / d} is not a finished checkpoint")
        for name in CHECKPOINT_DIR_FILES:
            out.append(Entry(f"outputs/checkpoints/{d}/{name}", src=ck / d / name))
    for name in CHECKPOINT_FILES:
        path = ck / name
        if path.suffix == ".json":
            out.append(Entry(f"outputs/checkpoints/{name}", data=relativize(path.read_text(encoding="utf-8")).encode()))
        else:
            out.append(Entry(f"outputs/checkpoints/{name}", src=path))
    return out


def hf_entries() -> list[Entry]:
    """Offline HF cache: refs/main + one snapshot with real files (no blobs, no symlinks)."""
    hub = Path(os.environ.get("HF_HOME", ROOT / "models_cache")) / "hub"
    out = []
    for model_id, files in HF_FILES.items():
        repo = hub / f"models--{model_id.replace('/', '--')}"
        commit = (repo / "refs" / "main").read_text().strip()
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise SystemExit(f"Unexpected refs/main in {repo}: {commit!r}")
        snapshots = [repo / "snapshots" / commit] + sorted(p for p in (repo / "snapshots").iterdir()
                                                             if p.name != commit)
        arc_repo = f"models_cache/hub/{repo.name}"
        out.append(Entry(f"{arc_repo}/refs/main", data=commit.encode()))
        for name in files:
            # model.safetensors of NLLB-200 lives in the safetensors-conversion snapshot (refs/pr/45); it is
            # placed into the main snapshot so that transformers finds it offline.
            src = next((s / name for s in snapshots if (s / name).exists()), None)
            if src is None:
                raise SystemExit(f"{model_id}: {name} is not in the local cache")
            out.append(Entry(f"{arc_repo}/snapshots/{commit}/{name}", src=src.resolve()))
    if not YOLO_WEIGHTS.exists():
        raise SystemExit(f"YOLO weights missing: {YOLO_WEIGHTS}")
    out.append(Entry(f"models_cache/ultralytics/{YOLO_WEIGHTS.name}", src=YOLO_WEIGHTS))
    return out


def scored_pairs_bytes(path: Path) -> bytes:
    """scored_pairs.parquet with project-relative image paths."""
    import pandas as pd

    df = pd.read_parquet(path)
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) in ("str", "string"):
            df[col] = df[col].map(lambda v: relativize(v) if isinstance(v, str) else v)
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def result_entries() -> list[Entry]:
    res = config.RESULTS
    out = []
    for path in sorted(res.iterdir()):
        if not path.is_file() or _skip(path):
            continue
        arc = f"outputs/results/{path.name}"
        if path.name in RESULT_KEEP_PARQUET:
            out.append(Entry(arc, data=scored_pairs_bytes(path)))
        elif path.suffix in RESULT_SUFFIXES:
            text_like = path.suffix in TEXT_SUFFIXES
            out.append(Entry(arc, data=relativize(path.read_text(encoding="utf-8")).encode()) if text_like
                       else Entry(arc, src=path))
    for sub in RESULT_SUBDIRS:
        for path in sorted((res / sub).rglob("*")):
            if path.is_file() and not _skip(path) and path.suffix in RESULT_SUFFIXES:
                arc = f"outputs/results/{path.relative_to(res).as_posix()}"
                out.append(Entry(arc, data=relativize(path.read_text(encoding="utf-8")).encode())
                           if path.suffix in TEXT_SUFFIXES else Entry(arc, src=path))
    return out


def collect() -> list[Entry]:
    entries = code_entries() + release_entries() + checkpoint_entries() + hf_entries() + result_entries()
    seen = {}
    for e in entries:
        if e.arc in seen:
            raise SystemExit(f"Duplicate path in the release: {e.arc}")
        seen[e.arc] = e
    # scripts/launcher.py checks these sizes before the start (an incomplete unzip, e.g. too long paths on Windows).
    sized = sorted((e for e in entries if e.arc.startswith(("models_cache/", "outputs/checkpoints/"))),
                   key=lambda e: e.arc)
    manifest = {"note": "Sizes of the model files of the release, checked by scripts/launcher.py.",
                "models": {e.arc: e.size() for e in sized if e.arc.startswith("models_cache/")},
                "checkpoints": {e.arc: e.size() for e in sized if e.arc.startswith("outputs/checkpoints/")}}
    entries.append(Entry(MANIFEST_ARC, data=json.dumps(manifest, indent=1, ensure_ascii=True).encode()))
    first = {"00_START_HERE.txt": 0}
    return sorted(entries, key=lambda e: (first.get(e.arc, 1), e.arc))


# ---------------------------------------------------------------------------- checks

def check(entries: list[Entry]) -> None:
    problems = []
    users = "Users"  # spelled out so that this file does not flag itself
    needles = {str(ROOT).encode(), str(Path.home()).encode(), f"/{users}/".encode(), f"C:\\{users}\\".encode()}
    for e in entries:
        if not e.arc.isascii() or "\\" in e.arc:
            problems.append(f"non-ASCII or backslash name: {e.arc}")
        if e.size() > 4 * 1024 ** 3 - 1:
            problems.append(f"file over 4 GB: {e.arc}")
        is_text = Path(e.arc).suffix in TEXT_SUFFIXES or e.arc.endswith(".parquet")
        if is_text and e.size() < 50_000_000:
            blob = e.data if e.data is not None else e.src.read_bytes()
            hits = [n.decode() for n in needles if n in blob]
            if hits:
                problems.append(f"absolute path of this computer ({hits[0]}) in {e.arc}")
    if problems:
        raise SystemExit("Release check failed:\n  " + "\n  ".join(problems))


# ---------------------------------------------------------------------------- writing

def zip_info(e: Entry) -> zipfile.ZipInfo:
    t = time.localtime(max(e.mtime(), 315532800))  # zip dates start in 1980
    info = zipfile.ZipInfo(f"{TOP}/{e.arc}", date_time=t[:6])
    info.create_system = 3  # Unix: macOS / Linux unzip tools then apply the permission bits below
    info.external_attr = ((0o100755 if e.executable else 0o100644) & 0xFFFF) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def write_zip(entries: list[Entry], out: Path) -> None:
    tmp = out.with_name(out.name + ".partial")
    total = sum(e.size() for e in entries)
    done = 0
    t0 = time.time()
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for e in entries:
            info = zip_info(e)
            if e.data is not None:
                zf.writestr(info, e.data)
            else:
                big = e.size() >= zipfile.ZIP64_LIMIT
                with e.src.open("rb") as fin, zf.open(info, "w", force_zip64=big) as fout:
                    shutil.copyfileobj(fin, fout, 16 * 1024 * 1024)
            done += e.size()
            if e.size() > 100_000_000:
                print(f"  {done / 1e9:5.2f}/{total / 1e9:.2f} GB  {e.arc}  ({time.time() - t0:.0f} s)", flush=True)
    tmp.replace(out)


def write_stage(entries: list[Entry], stage: Path, link: bool) -> None:
    """Materialize the release as a folder (for testing); big files are hard-linked when ``link``."""
    top = stage / TOP
    if top.exists():
        shutil.rmtree(top)
    for e in entries:
        dst = top / e.arc
        dst.parent.mkdir(parents=True, exist_ok=True)
        if e.data is not None:
            dst.write_bytes(e.data)
        elif link and e.size() > 10_000_000:
            os.link(e.src, dst)
        else:
            shutil.copyfile(e.src, dst)
        if e.data is not None or not (link and e.size() > 10_000_000):
            dst.chmod(0o755 if e.executable else 0o644)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"ZIP file (default {DEFAULT_OUT})")
    parser.add_argument("--stage", type=Path, help="also write the release as a folder here (for testing)")
    parser.add_argument("--no-zip", action="store_true", help="do not write the ZIP (use with --stage)")
    parser.add_argument("--link", action="store_true", help="hard-link big files into --stage instead of copying")
    args = parser.parse_args(argv)
    if not RELEASE_DIR.is_dir():
        raise SystemExit("make_release.py працює лише в робочій копії проєкту (потрібні тека release/ із "
                         "запускачами й локальний кеш моделей); у копії з архіву він не потрібен.")

    entries = collect()
    check(entries)
    total = sum(e.size() for e in entries)
    print(f"{len(entries)} files, {total / 1e9:.2f} GB uncompressed")
    if args.stage:
        write_stage(entries, args.stage, args.link)
        print(f"Staged: {args.stage / TOP}")
    if not args.no_zip:
        write_zip(entries, args.out)
        print(f"ZIP: {args.out} ({args.out.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
