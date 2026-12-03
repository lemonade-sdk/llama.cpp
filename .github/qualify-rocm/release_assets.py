#!/usr/bin/env python3
"""
Which release assets make up each backend family, and whether a family is complete.

A family is a set of archives that only makes sense together, and it ships as a
complete set or not at all, so a consumer never finds half of one. Families are
independent of each other:

  cuda-<sm>      one per CUDA sm target: Linux x64, Linux arm64 and Windows x64.
  rocm-<ver>     one per ROCm version: the Windows zip and the Linux tarball. A
                 consumer downloads exactly one ROCm version, so a gap in 7.14 is
                 no reason to withhold a good 10.0; what must stay together is
                 the Windows + Linux pair within a version.
  openvino-22    the Ubuntu 22.04 OpenVINO build.
  openvino-24    the Ubuntu 24.04 OpenVINO build. The two target different glibc
                 versions, so a gap in one is no reason to withhold the other.
  cpu            the Windows CPU build.

The rules live here, in one place, because two jobs need them:

  check-dir      the release job: drop every incomplete family from the folder
                 of renamed artifacts before anything is uploaded. Exits non-zero
                 only when nothing at all is left to publish. Outputs missing,
                 summary, dropped (the families dropped) and cuda_missing (the
                 platforms each dropped CUDA sm is missing on, for the release
                 notes).
  check-release  the resolve-upstream job, on a release run: does the release for
                 this tag already hold every family (and checksums.txt, and with
                 --body-file its notes)? With --checksums-file it only warns
                 where checksums.txt does not list each archive with GitHub's
                 digest of it: checksums.txt is never replaced, so that is no
                 gap. If there is no gap, the run has nothing to add and skips
                 the whole build. If only every ROCm version is there, it skips
                 the ROCm builds and their qualification, and rebuilds the rest.
                 The release job also runs it after the upload, so it fails
                 only for families the release really lacks, and uploads
                 checksums.txt when that is the only gap. Outputs complete,
                 rocm_complete, gaps (the incomplete families) and
                 rocm_archives (the ROCm archives the release holds).

Keep the lists in step with the build matrices in release.yml (ROCM_VERSIONS and
CUDA_SMS are passed in from there).

Usage:
    python3 release_assets.py check-dir --dir release --tag b12866 \
        --cuda-sms sm_75,sm_80,sm_all --rocm-versions 7.14,10.0,10.1,10.2
    python3 release_assets.py check-release --assets-json assets.json --tag b12866 \
        --cuda-sms sm_75,sm_80,sm_all --rocm-versions 7.14,10.0,10.1,10.2 \
        --checksums-file checksums.txt --body-file body.md
"""

import argparse
import fnmatch
import json
import os
import sys

ARCHIVE_SUFFIXES = (".zip", ".tar.gz", ".tar.xz", ".7z")
# release_notes.py starts the notes with it; a release whose notes were never written has only the summary.
NOTES_MARKER = "<details open>"
CUDA_PLATFORMS = [("Linux x64", "ubuntu-cuda-{sm}-x64.tar.xz"),
                  ("Linux arm64", "ubuntu-cuda-{sm}-arm64.tar.xz"),
                  ("Windows x64", "windows-cuda-{sm}-x64.7z")]


def families(tag, cuda_sms, rocm_versions):
    """{family: {"required": [glob, ...], "drop": glob}}; "drop" covers every file of the family."""
    p = f"llama-{tag}"
    out = {}
    for sm in cuda_sms:
        out[f"cuda-{sm}"] = {"required": [f"{p}-{name.format(sm=sm)}" for _, name in CUDA_PLATFORMS],
                             "drop": f"{p}-*-cuda-{sm}-*"}
    for version in rocm_versions:
        out[f"rocm-{version}"] = {"required": [f"{p}-bin-ubuntu-rocm-{version}-x64.tar.gz",
                                               f"{p}-bin-win-rocm-{version}-x64.zip"],
                                  "drop": f"{p}-bin-*rocm-{version}-*"}
    for ubuntu in ("22", "24"):
        out[f"openvino-{ubuntu}"] = {"required": [f"{p}-bin-ubuntu-{ubuntu}-openvino-*-x64.tar.gz"],
                                     "drop": f"{p}-bin-ubuntu-{ubuntu}-openvino-*"}
    out["cpu"] = {"required": [f"{p}-bin-win-cpu-x64.zip"], "drop": f"{p}-bin-win-cpu-*"}
    return out


def matches(names, pattern):
    return [n for n in names if fnmatch.fnmatchcase(n, pattern)]


def missing_by_family(names, fams):
    return {family: [pat for pat in fam["required"] if not matches(names, pat)]
            for family, fam in fams.items()}


def cuda_missing(names, tag, cuda_sms):
    return "".join(f"{sm}={platform};" for sm in cuda_sms for platform, name in CUDA_PLATFORMS
                   if f"llama-{tag}-{name.format(sm=sm)}" not in names)


def write_outputs(**values):
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            for key, value in values.items():
                handle.write(f"{key}={value}\n")


def check_dir(args, fams):
    names = sorted(os.listdir(args.dir))
    missing, summary, dropped = 0, [], []
    gaps = missing_by_family(names, fams)
    for family, patterns in gaps.items():
        for pattern in patterns:
            print(f"::error::[{family}] Missing artifact: {args.dir}/{pattern}")
    for family, patterns in gaps.items():
        if not patterns:
            continue
        print(f"::warning::{family} family is incomplete ({len(patterns)} artifact(s) missing) "
              f"- not uploading any {family} artifact.")
        for name in matches(names, fams[family]["drop"]):
            os.remove(os.path.join(args.dir, name))
            print(f"removed {name}")
        missing += len(patterns)
        summary.append(f"{family}: {len(patterns)} missing, family dropped")
        dropped.append(family)

    write_outputs(missing=missing, summary=", ".join(summary), dropped=" ".join(dropped),
                  cuda_missing=cuda_missing(names, args.tag, args.cuda_sms))
    left = [n for n in os.listdir(args.dir) if n.endswith(ARCHIVE_SUFFIXES)]
    # Never create or update a release with nothing to publish.
    if not left:
        print(f"::error::No release artifacts left in {args.dir}; refusing to publish nothing.")
        sys.exit(1)
    if missing:
        print(f"{missing} artifact(s) missing ({', '.join(summary)}); continuing to publish the "
              f"{len(left)} artifact(s) from complete families. The job still fails below for any of them the release lacks.")
    else:
        print(f"All expected artifacts present. Found {len(left)} artifact(s) ready to upload.")


def read_assets(args):
    """The uploaded assets' names, and with --assets-json GitHub's digest of each."""
    if not args.assets_json:
        with open(args.names_file, encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()], None
    with open(args.assets_json, encoding="utf-8") as handle:
        assets = [a for a in json.load(handle)["assets"] if a.get("state") == "uploaded"]
    return [a["name"] for a in assets], {a["name"]: a.get("digest") or "" for a in assets}


def checksums_problems(digests, path):
    """What checksums.txt gets wrong: it lists each archive with GitHub's digest of it, and nothing else."""
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except (OSError, UnicodeDecodeError):
        return ["could not be read"]
    problems, listed = [], {}
    for line in lines:
        parts = line.split()
        if len(parts) != 2:
            if parts:
                problems.append(f"has a malformed line: {line.strip()}")
            continue
        name = parts[1].lstrip("*")
        if name in listed:
            problems.append(f"lists {name} twice")
        listed[name] = parts[0].lower()
    archives = {n: d for n, d in digests.items() if n.endswith(ARCHIVE_SUFFIXES)}
    problems += [f"does not list {n}" for n in sorted(archives) if n not in listed]
    problems += [f"lists {n}, which the release does not hold" for n in sorted(listed) if n not in archives]
    # An archive GitHub has no digest for can only be checked by name.
    problems += [f"has the wrong digest for {n}" for n, d in sorted(archives.items())
                 if n in listed and d.startswith("sha256:") and listed[n] != d[len("sha256:"):].lower()]
    return problems


def check_release(args, fams):
    names, digests = read_assets(args)
    gaps = {f: m for f, m in missing_by_family(names, fams).items() if m}
    if "checksums.txt" not in names:
        gaps["checksums"] = ["checksums.txt"]
    elif args.checksums_file:
        # Only a warning: checksums.txt is never replaced, so no rebuild could fix it.
        for problem in checksums_problems(digests, args.checksums_file):
            print(f"::warning::checksums.txt {problem}")
    if args.body_file:
        with open(args.body_file, encoding="utf-8") as handle:
            if NOTES_MARKER not in handle.read():
                gaps["notes"] = ["release notes"]
    for family, patterns in gaps.items():
        print(f"[{family}] not yet published: {', '.join(patterns)}")
    rocm_complete = not any(family.startswith("rocm-") for family in gaps)
    write_outputs(complete="false" if gaps else "true",
                  rocm_complete="true" if rocm_complete else "false",
                  gaps=" ".join(gaps),
                  rocm_archives=" ".join(sorted(n for n in names
                                                if n.endswith(ARCHIVE_SUFFIXES) and "-rocm-" in n)))
    print("The release already holds every family." if not gaps else "The release is incomplete.")
    if gaps and rocm_complete:
        print("Every ROCm version is already published, so no ROCm archive is built.")


def split(value):
    return [v for v in value.replace(" ", "").split(",") if v]


def main():
    parser = argparse.ArgumentParser(description="Check which backend families are complete")
    parser.add_argument("mode", choices=["check-dir", "check-release"])
    parser.add_argument("--tag", required=True, help="the release tag in the asset names, e.g. b12866")
    parser.add_argument("--cuda-sms", required=True, help="e.g. sm_75,sm_80,sm_all")
    parser.add_argument("--rocm-versions", required=True,
                        help="X.Y, e.g. 7.14,10.0,10.1,10.2; empty checks no ROCm version")
    parser.add_argument("--dir", help="check-dir: folder of renamed artifacts")
    parser.add_argument("--names-file", help="check-release: asset names, one per line")
    parser.add_argument("--assets-json", help="check-release, instead of --names-file: the output of "
                                              "'gh release view --json assets', which also gives each digest")
    parser.add_argument("--checksums-file", help="check-release with --assets-json: the release's checksums.txt; "
                                                 "without it, it is only checked to be there")
    parser.add_argument("--body-file", help="check-release: the release's notes; without it they are not checked")
    args = parser.parse_args()
    args.cuda_sms = split(args.cuda_sms)
    if args.mode == "check-dir" and not args.dir:
        parser.error("check-dir needs --dir")
    if args.mode == "check-release" and bool(args.names_file) == bool(args.assets_json):
        parser.error("check-release needs one of --names-file and --assets-json")
    if args.checksums_file and not args.assets_json:
        parser.error("--checksums-file needs --assets-json")
    fams = families(args.tag, args.cuda_sms, split(args.rocm_versions))
    (check_dir if args.mode == "check-dir" else check_release)(args, fams)


if __name__ == "__main__":
    main()
