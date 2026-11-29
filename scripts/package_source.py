"""Build a source-only ZIP without using the contents of the local work tree as a manifest."""
from argparse import ArgumentParser
from pathlib import Path
from tomllib import loads
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


FILES = (
    ".gitignore", ".gitattributes", ".python-version", "README.md", "pyproject.toml", "uv.lock",
    "docs/architecture.md", "docs/development.md", "docs/media-timing-repro.md",
    "docs/performance.md", "docs/quality.md", "docs/workflow.md",
    "examples/README.md", "examples/kl-divergence/README.md", "examples/kl-divergence/download.json",
    "examples/covering-10-points/README.md", "examples/covering-10-points/download.json",
    "scripts/package_source.py",
    "runtimes/tts/.python-version", "runtimes/tts/pyproject.toml", "runtimes/tts/uv.lock",
)


def package_source(source: Path, output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    paths = set(FILES)
    for directory, pattern in (("videodub", "*.py"), ("tests", "test_*.py")):
        paths.update(path.relative_to(source).as_posix() for path in (source / directory).glob(pattern))
    if (source / "LICENSE").exists() or (source / "LICENSE").is_symlink():
        paths.add("LICENSE")
    paths = sorted(paths)
    for name in paths:
        path = source / name
        if any(item.is_symlink() for item in (path, *path.parents) if item.is_relative_to(source)):
            raise ValueError(f"refusing to package a symbolic link: {name}")
    for name in ["videodub/__main__.py", "tests/test_cli.py", *paths]:
        if not (source / name).is_file():
            raise ValueError(f"required source file is missing: {name}")
    project = loads((source / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    prefix = f"{project['name']}-{project['version']}"
    if not prefix or not all(c.isascii() and (c.isalnum() or c in ".-_") for c in prefix):
        raise ValueError("invalid package name or version for the archive")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x") as archive:
        for name in paths:
            info = ZipInfo(f"{prefix}/{name}")
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (source / name).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="path to a new ZIP file")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        package_source(args.source.absolute(), args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"package_source: {exc}\n")
    print(args.output)


if __name__ == "__main__":
    main()
