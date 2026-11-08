"""Bundle code, fixed data, previews and check reports for another computer."""
import argparse
import hashlib
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=ROOT.parent/f"{ROOT.name}_portable.tar.gz")
    args=ap.parse_args()
    target=args.output.resolve()
    if target==ROOT or ROOT in target.parents:
        raise ValueError("Place the archive outside the source folder")
    if target.exists():
        raise FileExistsError(target)
    excluded={"__pycache__",".venv","runs",".git"}
    files=[p for p in sorted(ROOT.rglob("*")) if p.is_file() and not any(x in excluded for x in p.relative_to(ROOT).parts)
           and not p.name.endswith(".pyc") and p.name!=".DS_Store"]
    with tarfile.open(target,"w:gz",compresslevel=1) as archive:
        for path in files:
            archive.add(path,arcname=(Path(ROOT.name)/path.relative_to(ROOT)).as_posix(),recursive=False)
    digest=hashlib.sha256()
    with target.open("rb") as fh:
        for block in iter(lambda:fh.read(1024*1024),b""):
            digest.update(block)
    target.with_name(target.name+".sha256").write_text(f"{digest.hexdigest()}  {target.name}\n")
    print(f"{target}: {target.stat().st_size/1024**2:.1f} MiB; {len(files)} files; SHA256={digest.hexdigest()}")


if __name__=="__main__":
    main()
