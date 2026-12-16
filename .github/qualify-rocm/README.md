# ROCm build qualification

Verification of the ROCm archives this repository publishes. Driven from
`.github/workflows/release.yml`, but every script here can be run by hand
against a downloaded release asset, which is the easiest way to understand what
any of them does.

Test ids are numbered from T0.1 and T1.1 in the order the checks run.

## Why this exists

A broken ROCm build does not look broken.

llama.cpp loads its GPU support as a separate plug-in at run time, and treats a
plug-in that fails to load as a non-event: the release builds skip it without
writing anything to the log and carry on using the CPU. So a build whose GPU
support is completely broken still starts, still answers every request, and
still returns correct answers. It is simply slower, with no error anywhere.

The same quietness applies further up. If the compiler produces GPU code for
only some of the gfx targets it was asked to cover, nothing reports an error — the
output file is still created, with the expected name and a plausible size.

Both of those ship green unless something deliberately looks inside the
archive. That is what this suite is for.

## What the archives contain

| | Windows (`llama-<tag>-bin-win-rocm-<ver>-x64.zip`) | Linux (`llama-<tag>-bin-ubuntu-rocm-<ver>-x64.tar.gz`) |
|---|---|---|
| Layout | flat | everything under `llama-<tag>/` |
| GPU code | `ggml-hip.dll`, a plug-in ggml loads at run time | `libggml-hip.so`, the same |
| CPU code | `ggml-cpu-*.dll`, one per CPU generation | `libggml-cpu-*.so`, the same |
| HIP runtime | bundled: `amdhip64_7.dll`, `amd_comgr.dll`, `rocm_kpack.dll` | not bundled |
| ROCm math libraries (hipBLAS, hipBLASLt, rocBLAS) | not bundled | not bundled |

The math libraries come from the user's ROCm install
(`rocm[libraries,device-<gfx>]`), which Lemonade sets up automatically. Without
them the GPU plug-in does not load and llama-server runs on the CPU, on both
operating systems.

The Windows HIP runtime is bundled because Windows searches a program's own
folder for DLLs before System32, so the bundled copy wins over the
`amdhip64_7.dll` the AMD display driver puts in System32, which can be a
different version. The build job copies the three files from the ROCm it built
with; T0.10 checks they match the ROCm a user installs, and T1.6 that they are
the ones the running server loaded.

## Tiers

| Tier | Runs on | Blocks a release? |
|---|---|---|
| Tier 0 — static checks | standard GitHub runners (`ubuntu-24.04`, `windows-2025`) | yes, affected ROCm version only |
| Tier 1 — GPU inference | self-hosted Strix Halo (gfx1151) machines, Windows and Linux | yes, affected ROCm version only |

Both tiers run on every pull request and manual run, and on every release run
that builds ROCm; a release run whose release already holds every ROCm version
builds and qualifies none (see [Release runs with nothing new](#release-runs-with-nothing-new)).
The one exception is that Tier 1 is skipped for a pull request opened from a
fork, so code from outside this repository never runs on the self-hosted
machines.

Each tier runs one job per published archive — two operating systems by four
ROCm versions — so a failure is reported against the exact archive it affects.

Each ROCm version is treated as an independent product. A consumer downloads
exactly one of them, so a failure in one version removes only that version's
Windows and Linux pair; the other versions, and every non-ROCm backend, publish
as normal. The release job then exits non-zero so the gap is noticed.

A version ships only when, for both of its archives, Tier 0 and Tier 1 both
reported and neither failed, and the final-archive check (T0.11) passed. A Tier 1
that never reported — the GPU runner was offline, or ROCm failed to install —
blocks the version rather than letting it ship untested. A `warn` never blocks.
The release job waits for Tier 1, so while the GPU runners are offline the whole
release waits too.

On a pull request nothing is published at all, so there is no aggregate step to
pass judgement. Each job therefore fails on its own as soon as a check fails —
otherwise a pull request would report success no matter what the checks found.

### Tier 0 — `tier0_static.py`, `check_post_merge.py`

Runs against the archive as it will be published, not against the build
directory, because most of what it looks for only exists once the files have
been packaged.

| ID | Check | Blocks release |
|---|---|---|
| T0.1 | the binaries a user needs are all present, and on Windows the bundled HIP runtime | yes |
| T0.2 | the GPU backend exists on both operating systems, is big enough to hold GPU code, and on Windows is under the 2 GiB Windows will load | yes |
| T0.3 | the GPU backend really contains code for every gfx target the build asked for | yes |
| T0.4 | the CPU backend variants are present | yes |
| T0.5 | every library the archive needs is either inside it, part of the OS, or a ROCm library | yes |
| T0.6 | the archive still runs on the oldest Linux release we support | yes |
| T0.7 | no build-machine folder left in the Linux binaries' library search path (RUNPATH/RPATH): only `$ORIGIN` | yes |
| T0.8 | `llama-server` still accepts the flags Lemonade launches it with | yes |
| T0.9 | the ROCm libraries the archive needs exist in the ROCm a user installs | yes |
| T0.10 | the bundled HIP runtime is byte-identical to that ROCm version's own copy (Windows; Linux bundles none) | yes |
| T0.11 | the finished archive reads back intact and is the one the build job produced and the qualify jobs tested | yes |

An archive that cannot be extracted fails T0.1 and skips every other check, and
still gets a report.

T0.11 comes from `check_post_merge.py`, which runs in the release job on the
archives about to be uploaded. It compares each archive's SHA-256 with the one
its build job recorded, so the bytes that ship are the bytes every other check
and Tier 1 ran on. The release job never repacks or merges an archive.

### Tier 1 — `tier1_gpu.py`

Starts `llama-server` from the archive with the flags Lemonade uses, loads a
small model (Qwen3-0.6B, pinned to one revision and checked against its
SHA-256), and talks to it over HTTP. The ROCm it runs against is a user-style
install, with nothing staged next to the server beyond what the archive ships.

| ID | Check | Blocks release |
|---|---|---|
| T1.1 | the server starts on a free port and reports itself healthy | yes |
| T1.2 | the GPU actually did the work | yes |
| T1.3 | the reply is non-empty, valid text of a sensible length, with a proper stop reason | yes |
| T1.4 | the same question asked twice with randomness off gives the same answer | no |
| T1.5 | the model reasoned, answered, and stopped cleanly | no |
| T1.6 | the running server loaded the bundled HIP runtime from the archive and every other ROCm library from the user's ROCm install | yes |
| T1.7 | the GPU llama-server found is the gfx target this runner validates | yes |

**T1.2 is the one that matters.** Every other check in this tier passes
perfectly well when the GPU was never used at all — the answers are simply
slower. How it avoids being fooled is described below.

T1.6 catches a HIP runtime from somewhere else — the display driver's copy in
System32, a system ROCm under `/opt/rocm` — mixed with the archive's ROCm.

T1.7 is what makes a record say `hardware_validated`. Only gfx1151 has test
hardware today; the target comes from the workflow, so adding a runner with
another GPU is one more Tier 1 leg, not a change to the scripts.

T1.4 and T1.5 are recorded but never block a release. Both describe how one
model behaves on one day rather than whether the build is correct, and both
can differ for reasons that are not defects.

## How some of this works

### Counting the gfx targets inside the backend

`binfmt.py` searches the GPU backend file for the short text labels the
compiler writes next to each gfx target's code, rather than asking an AMD tool to
list them.

The reason is that the GPU code lives in a named block inside the file, and
Windows shortens those names to eight characters once a program is linked — so
a block Linux calls `.hip_fatbin` is called `.hip_fat` there. Any tool asked to
find the block by name comes back empty on Windows. Searching the file's bytes
does not care what the block is called, so one implementation covers both
operating systems and needs no AMD tooling installed, which in turn means the
check can run on an ordinary runner against the archive we actually ship.

The builds compress their GPU code (`--offload-compress`), which hides those
labels, so `binfmt.py` first decompresses each compressed group (marked `CCOB`)
and reads the labels from its header. A group it cannot read fails the check.
zstd decompression needs Python 3.14, so Tier 0 runs on 3.14.

Two deliberate behaviours:

- Finding **no** gfx targets at all is a failure, not a pass. A check that can
  silently come up empty is worse than no check.
- The number of entries per target is reported, not just which targets are
  present. The compiler writes one entry per source file, so in a healthy build
  every target has the same count; a target with a lower count was built into
  only part of the project, which a present/absent check would miss.

The expected list is each build job's own `gpu_targets`, carried in the
`qualify-meta-<os>-rocm-<ver>.json` it uploads next to the archive, so each
archive is audited against exactly what it was compiled for.

### Proving the GPU was used

Two things make this harder than it looks, and both have to be handled or T1.2
reports the wrong answer.

**The server says almost nothing by default.** Left alone, `llama-server`
prints a handful of lines — it loaded a model, it is listening — and none of
the device or memory detail the checks need. That is why Tier 1 launches it
with `-lv 4`, and puts it before `-ngl`: llama-server finds its GPUs while it
reads `-ngl`, so the `Device 0: …, gfx1151 (0x1151)` line T1.7 reads is only
printed if the log level was raised before that. Without the flag T1.2 finds
no evidence and fails a perfectly good build.

**The obvious evidence is not evidence.** llama.cpp prints a line like:

```
load_tensors: offloaded 29/29 layers to GPU
```

This comes from what `-ngl` *asked for*, and the line appears word for word on a machine with no GPU at all — where the very next lines then report every buffer as `CPU`. A check that accepted it would pass on exactly the silent fallback it exists to catch.

So T1.2 requires both of these lines, each naming a ROCm device, which cannot
appear unless one was found and used:

```
llama_prepare_model_devices: using device ROCm0 (...) - 12345 MiB free
load_tensors:        ROCm0 model buffer size =   357.09 MiB
```

The device line alone is not enough: it is printed for every device llama.cpp
selects, before it decides where the model's layers go. The model buffer must be
larger than 0.00 MiB, because llama.cpp's memory-fit dry run, which allocates
nothing, reports a 0.00 MiB buffer when logging is verbose enough to show it
(`-lv 5` or higher).

The `offloaded N/N` line is still recorded, as context for whoever reads the
report, but it never decides the outcome.

### Which ROCm the checks verify against

The archives do not contain ROCm's math libraries. A user installs them
separately, and llama.cpp loads them at run time. So "are this archive's
libraries available?" depends entirely on what the user installed.

Checking against the ROCm used to *build* the archive would always pass — those
are the exact files it was compiled against. `install_rocm.py` therefore
installs the components an end user gets (the kernels for their GPU) rather
than the components a build needs (compilers), and T0.9, T0.10 and Tier 1 all
verify against that. Everything goes into a throwaway virtual environment under
the runner's temporary directory; nothing is installed system-wide.

### Which Linux versions the archive runs on

Every Linux program records the newest version of the system C library it
relied on, and refuses to start on a machine with an older one. Newer Linux
releases ship newer versions of that library, so building on a newer Linux
silently narrows who can run the result — nothing warns about it at build time.

T0.6 reads that number out of the archive and compares it against
`SUPPORTED_GLIBC` in `tier0_static.py`, which is set to what the oldest Linux
release we support provides (Ubuntu 24.04, glibc 2.39). The check passes today
and would fail if the build job's runner image moved to a newer Linux without
that decision being made deliberately.

### Release runs with nothing new

The release tag is `b<upstream commit count>`, so it only changes when upstream
llama.cpp changes; a change to this repository alone keeps the tag and ships
with the next upstream commit. A release run (the schedule, or a manual run with
`create_release`) first checks whether the release for its tag already holds
every backend family, its notes, and `checksums.txt`; if it does, the whole run
is skipped, and only a `last_check` of `"unchanged"` is written to the feed. If
only every ROCm version is there — say a CUDA build failed the run before — the
run rebuilds the other families but builds and qualifies no ROCm archive, and
again only `last_check` changes in the feed. If a ROCm version is missing — say
ROCm 10.2 was withheld — the run rebuilds and re-qualifies every ROCm version,
and uploads only the archives that are missing; its feed rows for the versions
already in the release say `already_published`. A run that does not release (a
pull request, or a manual run without `create_release`) always builds and
qualifies everything. A family this run dropped, or a ROCm version that did not
re-qualify, fails the release job only when the release does not already hold
it from an earlier run.

A run only adds to a release: an asset already in it is never replaced or
deleted, because Lemonade may already be pinned to its digest. Only an upload
that never completed is removed. Each archive's qualification record is
uploaded just before the archive, and only with it, so a withheld archive gets
no record in the release; the feed has every run's records, pass or fail. A
record an earlier run already attached is kept, with a warning, even when this
run ships its archive. `checksums.txt` lists each archive with GitHub's own
SHA-256 digest of it. It is uploaded once, by the run after which the release
holds every backend family, and never replaced. A release without it counts as
incomplete; one that does not match its archives only gets a warning, because
no run could fix it. The release notes are written last, from the assets the
release really holds, even when the upload failed part way, and link a ROCm
version only when both of its archives are there. A release whose notes were
never written, which has only the one-line summary, counts as incomplete, so
the next release run writes them. Two release runs on the same tag take turns,
but GitHub keeps only one waiting: a third cancels the waiting run's release
job, which then uploads nothing; its feed rows are still published.

## Running by hand

Everything here works against a downloaded release asset on a normal machine,
which is the quickest way to check a CI result yourself.

```bash
# Static checks on a downloaded release asset.
# install_rocm.py needs Python 3.12 or 3.13 (as in CI); tier0_static.py needs 3.14 to read the compressed GPU code.
python3.12 .github/qualify-rocm/install_rocm.py --version 10.1.0 --arch gfx1151
python3.14 .github/qualify-rocm/tier0_static.py \
    --archive llama-bNNNNN-bin-ubuntu-rocm-10.1-x64.tar.gz \
    --os ubuntu --rocm-version 10.1 \
    --gpu-targets "gfx900;gfx906;...;gfx1201" --run-binaries \
    --rocm-dirs "<dirs printed by install_rocm.py>" \
    --output tier0.json

# Combine reports into one record per archive and decide what may ship
python3 .github/qualify-rocm/aggregate.py \
    --fragments-dir ./fragments --tag bNNNNN \
    --records-dir ./qualification --fail-on-no-promote
```

To run the GPU checks on a machine with a supported AMD GPU, install a
user-style ROCm first — it goes into a throwaway folder and changes nothing
system-wide — then point the inference check at the archive. The model is
downloaded and verified automatically if it is not already cached.

```bash
python3 .github/qualify-rocm/install_rocm.py --version 10.1.0 --arch gfx1151
# install_rocm.py prints the runtime directories; pass them through --rocm-dirs,
# or let the workflow's exported ROCM_RUNTIME_DIRS be picked up automatically.

python3 .github/qualify-rocm/tier1_gpu.py \
    --archive llama-bNNNNN-bin-win-rocm-10.1-x64.zip \
    --rocm-version 10.1 --rocm-dirs "<dirs printed above>" \
    --output tier1.json
```

`--rocm-dirs` takes the directories joined with `;` on Windows and `:` on Linux.

Running that twice — once with those directories and once pointing at an empty
one — is a useful sanity check on T1.2 itself: it should pass the first time
and fail the second.

Each run writes a `qualification-<archive>.json` record, which is attached to
the release together with the archive when the archive ships, unless an earlier
run already attached one of that name; the feed always has this run's. It lists
which gfx targets the archive contains code for, which of them were actually
tested on hardware, and the result of every check — so questions like "was this
gfx target ever verified in that build?" stay answerable long after the CI logs
have expired.

## Published feed

The release job's records are also published, pass or fail, to the
`qualification-data` branch by `publish_qualification.py`, so a dashboard can
follow the history of every run without reading each release. An archive whose
build failed gets a placeholder row, so a missing archive shows up as a failure
rather than a gap, and a release run with nothing new to build is recorded too.
The layout and every field are described in [FEED.md](FEED.md).

## Files

| File | Role |
|---|---|
| `tier0_static.py` | Tier 0 checks T0.1–T0.10 |
| `check_post_merge.py` | T0.11, in the release job |
| `tier1_gpu.py` | Tier 1 checks T1.1–T1.7 |
| `install_rocm.py` | installs a user-style ROCm runtime for Tier 0 and Tier 1 |
| `binfmt.py` | reads gfx targets, imports, RUNPATH and glibc out of ELF and PE files |
| `report.py` | the fragment and record format every tier writes |
| `aggregate.py` | merges fragments per archive and decides which ROCm versions ship |
| `release_assets.py` | which assets make up each backend family; used to drop incomplete families and to skip what a release already holds |
| `release_notes.py` | renders the release notes from the attached assets |
| `publish_qualification.py` | writes the `qualification-data` feed |

## Out of scope

- **Performance.** Tracked downstream against these same artifacts; a second
  set of numbers here would split the history.
- **Answer quality.** T1.3 covers "the output is well-formed", which is what
  catches a backend producing nonsense. Judging whether an answer is *good* is
  a separate problem needing a different kind of test.
- **Bit-for-bit reproducibility.** T1.4 looks at this but does not enforce it.
  A GPU adds numbers in whatever order its threads finish, so results can
  differ in the last decimal place between runs. That only changes the reply
  when two candidate words are nearly tied, and when it does it is usually
  harmless. Treating it as a release gate would block good builds.
- **Other gfx targets on hardware.** Every compiled target is checked for
  presence (T0.3), but only gfx1151 is run. Records say so explicitly rather
  than implying the rest were tested too.
