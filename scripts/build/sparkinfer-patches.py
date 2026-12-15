#!/usr/bin/env python3
"""Apply CUTEAFD's locked SparkInfer patch series to a checkout or staged tree.

The SparkInfer pin in third_party/sparkinfer.lock.json is an upstream base
revision plus an optional ordered patch series under third_party/patches/.
source_tree_sha256 is the digest of the patched tree, so the patched working
tree verifies exactly like an unpatched pin did. This helper restores that tree
on a fresh submodule checkout or a metadata-free staged copy; it refuses a dirty
checkout and fails if the applied result does not equal the locked digest.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

VERIFIER_PATH = Path(__file__).with_name("verify-sparkinfer-source.py")


def _load_verifier():
    spec = importlib.util.spec_from_file_location(
        "cuteafd_verify_sparkinfer_source", VERIFIER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load SparkInfer verifier: {VERIFIER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(source: Path, *args: str) -> None:
    command = [
        "git",
        "-c",
        f"safe.directory={source.resolve()}",
        "-C",
        os.fspath(source),
        *args,
    ]
    # Never discover a repository above the SparkInfer tree: a metadata-free
    # staging copy can sit inside another checkout, and git apply resolves patch
    # paths from the enclosing repository root when one is found.
    env = dict(os.environ)
    env["GIT_CEILING_DIRECTORIES"] = os.fspath(source.resolve().parent)
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{' '.join(command)} failed: {detail}")


def apply(source: Path, lock_path: Path) -> bool:
    """Make `source` match the lock. Returns True when patches were applied."""

    verifier = _load_verifier()
    source = source.resolve()
    lock_path = lock_path.resolve()
    verifier._verify_package_identity(source)
    lock = verifier._load_lock(lock_path)
    patches = verifier.locked_patches(lock)
    if patches:
        verifier.verify_patches(lock_path, lock)
    actual = verifier.source_tree_sha256(source)
    is_git = (source / ".git").exists()
    if actual == lock["source_tree_sha256"]:
        if is_git:
            # A matching digest is not enough for a Git checkout: also enforce
            # the locked base revision, origin, and patch recipe.
            verifier.verify(source, lock_path)
        return False
    if not patches:
        raise verifier.VerificationError(
            "SparkInfer source content does not match the lock and the lock lists no patches: "
            f"expected {lock['source_tree_sha256']}, found {actual}"
        )
    if is_git:
        revision = verifier._run_git(source, "rev-parse", "HEAD")
        if revision != lock["revision"]:
            raise verifier.VerificationError(
                "SparkInfer checkout revision does not match the lock: "
                f"expected {lock['revision']}, found {revision}"
            )
        repository = verifier._run_git(source, "remote", "get-url", "origin")
        if verifier._normalized_repository(repository) != verifier._normalized_repository(
            str(lock["repository"])
        ):
            raise verifier.VerificationError(
                "SparkInfer origin does not match the lock: "
                f"expected {lock['repository']}, found {repository}"
            )
        status = verifier._run_git(source, "status", "--porcelain", "--untracked-files=all")
        if status:
            raise verifier.VerificationError(
                "SparkInfer checkout has tracked or untracked source changes before patching:\n"
                + status
            )
    for entry in patches:
        patch_path = lock_path.parent / entry["path"]
        if not patch_path.is_file():
            raise verifier.VerificationError(f"SparkInfer patch is missing: {patch_path}")
        _git(source, "apply", "--check", "--whitespace=nowarn", os.fspath(patch_path))
        _git(source, "apply", "--whitespace=nowarn", os.fspath(patch_path))
    applied = verifier.source_tree_sha256(source)
    if applied != lock["source_tree_sha256"]:
        raise verifier.VerificationError(
            "applied SparkInfer patch series does not reproduce the locked tree: "
            f"expected {lock['source_tree_sha256']}, found {applied}"
        )
    return True


def _git_output(source: Path, *args: str) -> bytes:
    command = [
        "git",
        "-c",
        f"safe.directory={source.resolve()}",
        "-C",
        os.fspath(source),
        *args,
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"{' '.join(command)} failed: {detail}")
    return result.stdout


def regenerate(source: Path, lock_path: Path, patch_path: Path | None) -> tuple[str, str]:
    """Record the current checkout's diff from HEAD as the locked patch series."""

    verifier = _load_verifier()
    source = source.resolve()
    lock_path = lock_path.resolve()
    if not (source / ".git").exists():
        raise RuntimeError(f"cannot regenerate patches without Git metadata: {source}")
    verifier._verify_package_identity(source)
    lock = verifier._load_lock(lock_path)
    revision = verifier._run_git(source, "rev-parse", "HEAD")
    if revision != lock["revision"]:
        raise verifier.VerificationError(
            "SparkInfer checkout revision does not match the lock base revision: "
            f"expected {lock['revision']}, found {revision}"
        )
    repository = verifier._run_git(source, "remote", "get-url", "origin")
    if verifier._normalized_repository(repository) != verifier._normalized_repository(
        str(lock["repository"])
    ):
        raise verifier.VerificationError(
            "SparkInfer origin does not match the lock: "
            f"expected {lock['repository']}, found {repository}"
        )
    existing = verifier.locked_patches(lock)
    if patch_path is None:
        if len(existing) != 1:
            raise RuntimeError(
                "regenerate needs --patch when the lock has no single patch entry"
            )
        patch_path = lock_path.parent / existing[0]["path"]
    elif not patch_path.is_absolute():
        patch_path = lock_path.parent / patch_path
    patch_path = patch_path.resolve()
    try:
        relative_patch = patch_path.relative_to(lock_path.parent).as_posix()
    except ValueError as exc:
        raise RuntimeError(
            f"patch file must live under the lock directory {lock_path.parent}: {patch_path}"
        ) from exc

    tracked = set(
        name
        for name in _git_output(source, "ls-files", "-z").decode("utf-8").split("\0")
        if name
    )
    untracked = []
    for path in sorted(source.rglob("*"), key=lambda p: p.relative_to(source).as_posix()):
        relative = path.relative_to(source)
        if verifier._ignored(relative) or not path.is_file() or path.is_symlink():
            continue
        name = relative.as_posix()
        if name not in tracked:
            untracked.append(name)
    pieces = [_git_output(source, "diff", "--binary", "HEAD")]
    for name in untracked:
        command_env = dict(os.environ)
        command_env["GIT_CEILING_DIRECTORIES"] = os.fspath(source.parent)
        result = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={source}",
                "-C",
                os.fspath(source),
                "diff",
                "--no-index",
                "--",
                "/dev/null",
                name,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=command_env,
        )
        if result.returncode not in (0, 1):
            raise RuntimeError(result.stderr.decode("utf-8", "replace").strip())
        if result.stdout:
            pieces.append(result.stdout)
    data = b"".join(pieces)
    if not data:
        raise RuntimeError("SparkInfer checkout has no changes from its locked base revision")
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = patch_path.with_name(patch_path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(patch_path)
    digest = hashlib.sha256(data).hexdigest()
    tree_digest = verifier.source_tree_sha256(source)
    lock["source_tree_sha256"] = tree_digest
    lock["patches"] = [{"path": relative_patch, "sha256": digest}]
    lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    verifier.verify(source, lock_path)
    return tree_digest, digest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("apply", "check", "regenerate"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument(
        "--patch",
        type=Path,
        help="regenerate only: patch path relative to the lock directory (default: the existing entry)",
    )
    args = parser.parse_args()
    try:
        if args.action == "check":
            verifier = _load_verifier()
            verifier.verify(args.source, args.lock)
            print(f"verified {args.source.resolve()}")
            return 0
        if args.action == "regenerate":
            tree_digest, patch_digest = regenerate(args.source, args.lock, args.patch)
            print(
                f"wrote {args.lock.resolve()} source_tree_sha256={tree_digest} "
                f"patch_sha256={patch_digest}"
            )
            return 0
        changed = apply(args.source, args.lock)
        state = "applied locked patch series" if changed else "already matches the lock"
        print(f"{args.source.resolve()}: {state}")
        return 0
    except Exception as exc:  # report a concise failure for shell callers
        parser_name = Path(__file__).name
        print(f"{parser_name}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
