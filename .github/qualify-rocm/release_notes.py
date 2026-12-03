#!/usr/bin/env python3
"""
Write the release notes from the assets actually attached to the release, so a
family that was withheld gets no link and is listed under "Not in this release".

Layout: the summary in an open <details> block, a table per Linux architecture
(package, the oldest Ubuntu it starts on, download links), a list for Windows,
the note that ROCm packages need a separately installed ROCm runtime, and what
is not in this release.

The notes are written AFTER the upload, from the release's real asset list,
rather than from the files this run meant to upload. A run may be filling the
gaps of an earlier, incomplete run of the same tag, so the release can hold
files this run did not build; and a ROCm version is only linked when both its
Windows and Linux archives are attached, because it ships as a pair or not at
all. A CUDA sm target ships on all three platforms or not at all.

Usage:
    python3 release_notes.py --tag b12866 --repo lemonade-sdk/llama.cpp \
        --assets-file release-assets.txt --rocm-versions 7.14,10.0,10.1,10.2 \
        --cuda-sms sm_75,sm_80,sm_all --cuda-missing "sm_80=Linux arm64;" \
        --summary "..." --output release-notes.md
"""

import argparse
import re

# Lowest Ubuntu each Linux package starts on, set by the glibc and libstdc++ of the
# runner image its build job uses. Update these if a job moves to another image.
ROCM_RUNS_ON = "Ubuntu 24.04 or newer"
CUDA_RUNS_ON = "Ubuntu 22.04 or newer"
# Lowest driver branch for the CUDA 13.x runtime the CUDA builds bundle. Update it with the CUDA major version.
CUDA_DRIVER = "NVIDIA driver 580 or newer"
# Both OpenVINO builds start on 24.04. Each is labelled with the Ubuntu it is meant for,
# so a 24.04 user picks the build made against OpenVINO's own Ubuntu 24.04 runtime.
OPENVINO_FOR = {"22": "Ubuntu 22.04", "24": "Ubuntu 24.04 or newer"}
# Every run's ROCm qualification results, including the versions a release does not hold.
ROCM_DASHBOARD = "https://lemonade-sdk.github.io/rocm-readiness/"


def render(tag, repo, names, rocm_versions, cuda_sms, cuda_missing, summary):
    names = sorted(names)
    attached = set(names)
    t = re.escape(tag)
    url = lambda name: f"https://github.com/{repo}/releases/download/{tag}/{name}"  # noqa: E731
    md = lambda label, name: f"[{label}]({url(name)})"  # noqa: E731
    rocm = lambda os_name, v: (f"llama-{tag}-bin-win-rocm-{v}-x64.zip" if os_name == "win"  # noqa: E731
                               else f"llama-{tag}-bin-ubuntu-rocm-{v}-x64.tar.gz")
    cpu = f"llama-{tag}-bin-win-cpu-x64.zip"

    def cuda_links(prefix, suffix):
        found = [m for m in (re.fullmatch(rf"llama-{t}-{prefix}-cuda-sm_(\d+|all)-{suffix}", n) for n in names) if m]
        found.sort(key=lambda m: (m.group(1) == "all", 0 if m.group(1) == "all" else int(m.group(1))))
        return [md(f"sm_{m.group(1)}", m.group(0)) for m in found]

    openvino = [m for m in (re.fullmatch(rf"llama-{t}-bin-ubuntu-(\d+)-openvino-(.+)-x64\.tar\.gz", n)
                            for n in names) if m]
    openvino.sort(key=lambda m: int(m.group(1)))

    # A ROCm version is linked only as a complete Windows + Linux pair.
    paired = [v for v in rocm_versions if rocm("ubuntu", v) in attached and rocm("win", v) in attached]

    # Linux CUDA links sit inside a table cell, where a bare | would start a new column, so they are joined with an escaped one.
    linux_x64 = [[f"ROCm {v}", ROCM_RUNS_ON, md("download", rocm("ubuntu", v))] for v in paired]
    linux_x64 += [[f"OpenVINO {m.group(2)}", OPENVINO_FOR.get(m.group(1), f"Ubuntu {m.group(1)}.04 or newer"),
                   md("download", m.group(0))] for m in openvino]
    links = cuda_links("ubuntu", r"x64\.tar\.xz")
    if links:
        linux_x64.append(["CUDA", f"{CUDA_RUNS_ON}, {CUDA_DRIVER}", " \\| ".join(links)])
    links = cuda_links("ubuntu", r"arm64\.tar\.xz")
    linux_arm64 = [["CUDA", f"{CUDA_RUNS_ON}, {CUDA_DRIVER}", " \\| ".join(links)]] if links else []

    def table(title, rows):
        if not rows:
            return []
        return [f"**{title}**", "", "| Package | Runs on | Download |", "|---|---|---|",
                *[f"| {' | '.join(r)} |" for r in rows], ""]

    windows_cuda = cuda_links("windows", r"x64\.7z")
    windows_rocm = [md(v, rocm("win", v)) for v in paired]
    windows = []
    if cpu in attached:
        windows.append(f"- CPU: {md('download', cpu)}")
    if windows_rocm:
        windows.append(f"- ROCm: {' | '.join(windows_rocm)}")
    if windows_cuda:
        windows.append(f"- CUDA ({CUDA_DRIVER}): {' | '.join(windows_cuda)}")

    # Anything the release normally carries but does not hold.
    missing_on = {}
    for entry in filter(None, cuda_missing.split(";")):
        sm, platform = entry.split("=", 1)
        missing_on.setdefault(sm, []).append(platform)

    def cuda_dropped(sm):
        on = missing_on.get(sm, [])
        if on and len(on) < 3:
            return f"- CUDA {sm}: did not build on {' and '.join(on)}, so it is not released on any platform."
        return f"- CUDA {sm}: did not build on any platform."

    missing = [f"- ROCm {v}: did not build, or did not pass the release checks. The "
               f"[ROCm qualification dashboard]({ROCM_DASHBOARD}) lists the failing checks."
               for v in rocm_versions if v not in paired]
    missing += [cuda_dropped(sm) for sm in cuda_sms if not any(f"-cuda-{sm}-" in n for n in names)]
    missing += [f"- OpenVINO for {label}: did not build, or did not pass its package checks."
                for ubuntu, label in OPENVINO_FOR.items() if not any(m.group(1) == ubuntu for m in openvino)]
    if cpu not in attached:
        missing.append("- Windows CPU: did not build.")

    body = ["<details open>", "", summary, "", "</details>", "",
            *table("Linux x64", linux_x64), *table("Linux arm64", linux_arm64),
            *(["**Windows x64**", *windows, ""] if windows else [])]
    if paired:
        body += [f"ROCm packages need the ROCm runtime of the same version, installed "
                 f"separately: see [Using the ROCm builds](https://github.com/{repo}"
                 f"#using-the-rocm-builds). [Lemonade](https://github.com/lemonade-sdk/lemonade) "
                 f"installs it automatically.", ""]
    if missing:
        body += ["**Not in this release**", *missing]
    return "\n".join(body).rstrip() + "\n"


def split(value):
    return [v for v in value.replace(" ", "").split(",") if v]


def main():
    parser = argparse.ArgumentParser(description="Render release notes")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--assets-file", required=True, help="the release's asset names, one per line")
    parser.add_argument("--rocm-versions", required=True, help="X.Y, e.g. 7.14,10.0,10.1,10.2")
    parser.add_argument("--cuda-sms", required=True, help="e.g. sm_75,sm_80,sm_all")
    parser.add_argument("--cuda-missing", default="",
                        help="'<sm>=<platform>;' for each CUDA build that did not build, from release_assets.py check-dir")
    parser.add_argument("--summary", default="")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.assets_file, encoding="utf-8") as handle:
        names = [line.strip() for line in handle if line.strip()]
    body = render(args.tag, args.repo, names, split(args.rocm_versions), split(args.cuda_sms),
                  args.cuda_missing, args.summary)
    with open(args.output, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(body)
    print(body)


if __name__ == "__main__":
    main()
