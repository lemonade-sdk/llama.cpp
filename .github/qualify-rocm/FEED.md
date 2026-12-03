# Qualification feed — published contract

Every release run publishes its ROCm qualification records to the
**`qualification-data`** branch of this repository, in a fixed layout an
external dashboard can poll. This file is that contract. A copy is kept on the
branch as `qualification/SCHEMA.md`, refreshed on every publish, so the data and
its description never drift apart. Treat it as versioned (`schema_version`).

The layout and field names are shared with the other lemonade-sdk ROCm
qualification feeds, so one dashboard
(https://lemonade-sdk.github.io/rocm-readiness/, repository
lemonade-sdk/rocm-readiness) reads all of them.

## Why a branch and not the releases

A shipped archive's record is also attached to the release, but that copy
cannot serve a dashboard:

- A release only holds what shipped. The dashboard needs every run, including
  the ones whose ROCm archives were withheld.
- Reading history out of releases means one API call per release, and the
  Releases API allows only 60 unauthenticated requests an hour.

A file on a branch is one plain HTTP GET with no authentication and no rate
limit. The branch is only the transport; the contract below would hold
unchanged if the files moved to GitHub Pages, a bucket or a database.

The branch is created by the first run that publishes; nothing has to be set up
by hand.

## Layout

```
qualification/
  index.json                    # the feed: one compact row per archive per run
  reports/<build_id>.json       # the full record for that row (drill-down)
  latest/<os>-rocm-<ver>.json   # the newest full record for each archive
  SCHEMA.md                     # a copy of this file
```

Public raw base URL (no authentication, about 5 minutes of CDN caching):

```
https://raw.githubusercontent.com/lemonade-sdk/llama.cpp/qualification-data/qualification/
```

The dashboard's one regular fetch is `.../qualification/index.json`.

## One row per archive

A release run builds eight ROCm archives — Windows and Linux for each of ROCm
7.14, 10.0, 10.1 and 10.2 (`ROCM_VERSIONS` in `release.yml`) — and each is
qualified on its own. Each one gets its own row, because an archive is what a
user downloads and what a bug report names. Rows from the same run share
`run_id`; group on it to show a run as a whole.

Every archive the run was meant to build gets a row, including one whose build
failed (see [Placeholder rows](#placeholder-rows)). A run that built any ROCm
archive therefore always has eight rows.

## `build_id` and re-runs

```
build_id = "<run_id>-<os>-rocm-<rocm_version>"             e.g. 46415036645-win-rocm-10.1
build_id = "<run_id>.<attempt>-<os>-rocm-<rocm_version>"   e.g. 46415036645.2-win-rocm-10.1
```

The second form is used only for a re-run that built a different tag than the
newest rows already in the feed for that run (see below).

Unique per archive per run. Publishing is an upsert keyed on `build_id`. A
re-run of a run keeps its `run_id`, so it replaces that run's rows and its
`reports/` files instead of adding new ones; the latest attempt's values win,
except one: when an earlier attempt of the run already shipped an archive for
the same tag and the re-run did not upload it again (it cannot replace a
published asset), the earlier attempt's row and report are kept, because they
describe the bytes users actually download. This needs the earlier attempt's
own feed publish to have succeeded; if it did not, the re-run's row is
published with `published: false`.

"Re-run all jobs" resolves upstream again, so if upstream moved in the
meantime the re-run builds a different tag (and, if it passes, a new release).
Its rows then use `<run_id>.<attempt>-…` instead of replacing the rows of the
tag the earlier attempt built, so both stay in `index.json`. The comparison is
with the newest earlier attempt's rows: a later attempt that built the same tag
replaces them, and one that built yet another tag gets `<run_id>.<attempt>-…`
rows of its own. "Re-run failed jobs" keeps the earlier attempt's resolved
commit, so it never changes the tag. `run_attempt` records which attempt
published the rows. A new run has a new `run_id` and adds new rows.

## Which runs appear

Release runs of `.github/workflows/release.yml`: the scheduled runs (every 12
hours), and manual runs with `create_release` ticked. Pass or
fail, every one of them is published. The records normally come from the
`release` job; if it stopped before writing them, or a newer run on the same
tag cancelled it while it waited, `publish-qualification` builds them from the
Tier 0 and Tier 1 reports instead.

A release run whose release tag already holds every ROCm version builds no ROCm
archive (see [`last_check`](#last_check)). It adds no rows, but it does update
`last_check`, so "nothing changed upstream" can be told apart from "the
scheduled run did not happen". That covers a release that is complete, and one
that is missing only non-ROCm archives (say a CUDA build failed), its notes, or
`checksums.txt`: the run then rebuilds only the other families.

Not in the feed:

- **Pull requests**, and manual runs without `create_release`.
- **A run that was cancelled.**
- **A run whose `resolve-upstream` job failed.** No llama.cpp commit was
  pinned, so nothing was built.

## Example `index.json`

```jsonc
{
  "schema_version": 3,
  "repo": "lemonade-sdk/llama.cpp",
  "updated_at": "2026-12-01T17:13:47Z",       // the most recent generated_at of any row
  "last_check": {                               // what the most recent run decided
    "status": "built",                          // built | unchanged
    "tag": "b12866",
    "upstream_sha": "29c720eaf72fcf8e4e61a56a88b994d92668261d",
    "run_id": "46415036645",
    "run_attempt": 1,
    "run_url": "https://github.com/lemonade-sdk/llama.cpp/actions/runs/46415036645",
    "event": "schedule",
    "checked_at": "2026-12-01T17:14:02Z"
  },
  "builds": [                                   // newest run (highest run_id) first
    // ... the other rows of run 46415036645 ...

    // A placeholder: this archive's build failed, so there was nothing to check.
    {
      "build_id": "46415036645-win-rocm-10.2",
      "tag": "b12866",                          // llama.cpp build number; set even though nothing shipped
      "upstream_sha": "29c720eaf72fcf8e4e61a56a88b994d92668261d",
      "artifact": "llama-b12866-bin-win-rocm-10.2-x64.zip",   // the name it would have had
      "os": "win",
      "rocm_version": "10.2",
      "gfx_target": null,
      "hardware_validated": false,
      "gfx": { "requested": 0, "present": 0, "missing": [] },  // no archive, so nothing was audited
      "generated_at": "2026-12-01T17:13:47Z",
      "run_id": "46415036645",
      "run_attempt": 1,
      "run_url": "https://github.com/lemonade-sdk/llama.cpp/actions/runs/46415036645",
      "event": "schedule",
      "build_result": "fail",                   // the windows-rocm (10.2.0) job failed
      "tests": { "passed": 0, "failed": 0, "warned": 0, "skipped": 0, "missing": 17, "not_applicable": 1, "total": 18 },
      "qualified": false,
      "version_qualified": false,
      "published": false,
      "already_published": false,
      "overall": "fail",
      "tier0": "missing",                       // should have run, but there was no archive
      "tier1": "missing",
      "blocked_by": ["build failed"],
      "blocking_tests": [],
      "results": {
        "T0.1": "missing", "T0.2": "missing", "T0.3": "missing", "T0.4": "missing",
        "T0.5": "missing", "T0.6": "missing", "T0.7": "missing", "T0.8": "missing",
        "T0.9": "missing", "T0.10": "missing", "T0.11": "not_applicable",
        "T1.1": "missing", "T1.2": "missing", "T1.3": "missing", "T1.4": "missing",
        "T1.5": "missing", "T1.6": "missing", "T1.7": "missing"
      },
      "report_url": "reports/46415036645-win-rocm-10.2.json"
    },

    // The Linux archive of the same version, from the same run: it passed every
    // check it got, but did not ship, because its Windows counterpart above never built.
    {
      "build_id": "46415036645-ubuntu-rocm-10.2",
      "tag": "b12866",
      "upstream_sha": "29c720eaf72fcf8e4e61a56a88b994d92668261d",
      "artifact": "llama-b12866-bin-ubuntu-rocm-10.2-x64.tar.gz",
      "os": "ubuntu",
      "rocm_version": "10.2",
      "gfx_target": "gfx1151",
      "hardware_validated": true,
      "gfx": { "requested": 29, "present": 29, "missing": [] },
      "generated_at": "2026-12-01T17:13:47Z",
      "run_id": "46415036645",
      "run_attempt": 1,
      "run_url": "https://github.com/lemonade-sdk/llama.cpp/actions/runs/46415036645",
      "event": "schedule",
      "build_result": "pass",
      "tests": { "passed": 16, "failed": 0, "warned": 0, "skipped": 1, "missing": 0, "not_applicable": 1, "total": 18 },
      "qualified": false,                       // dropped before the final-archive check, which the
                                                // release job requires, so it was never cleared to ship
      "version_qualified": false,               // its Windows counterpart has no record
      "published": false,                       // so ROCm 10.2 was withheld from b12866
      "already_published": false,
      "overall": "fail",
      "tier0": "pass",
      "tier1": "pass",
      "blocked_by": ["T0.11 missing"],
      "blocking_tests": [],
      "results": {
        "T0.1": "pass", "T0.2": "pass", "T0.3": "pass", "T0.4": "pass",
        "T0.5": "pass", "T0.6": "pass", "T0.7": "pass", "T0.8": "pass",
        "T0.9": "pass", "T0.10": "skip",
        "T0.11": "not_applicable",              // dropped before the final-archive check
        "T1.1": "pass", "T1.2": "pass", "T1.3": "pass", "T1.4": "pass",
        "T1.5": "pass", "T1.6": "pass", "T1.7": "pass"
      },
      "report_url": "reports/46415036645-ubuntu-rocm-10.2.json"
    },

    // ... the rows of earlier runs ...

    // An archive that passed and shipped in release b12850.
    {
      "build_id": "46350022101-win-rocm-10.1",
      "tag": "b12850",                          // llama.cpp build number = the release tag
      "upstream_sha": "36a0e2ffc0b352b774f8d71c43668b75b3061ef5",
      "artifact": "llama-b12850-bin-win-rocm-10.1-x64.zip",
      "os": "win",                              // win | ubuntu
      "rocm_version": "10.1",                   // currently 7.14 | 10.0 | 10.1 | 10.2
      "gfx_target": "gfx1151",                  // the one gfx target Tier 1 ran on; null when Tier 1 did not run
      "hardware_validated": true,               // Tier 1 confirmed it ran on a gfx_target GPU (T1.7)
      "gfx": { "requested": 22, "present": 22, "missing": [] },
      "generated_at": "2026-11-30T05:47:31Z",   // ISO-8601 UTC, when this row's record was written
      "run_id": "46350022101",
      "run_attempt": 1,                         // the attempt that published this row
      "run_url": "https://github.com/lemonade-sdk/llama.cpp/actions/runs/46350022101",
      "event": "schedule",                      // schedule | workflow_dispatch
      "build_result": "pass",                   // pass | fail | cancelled | skipped | unknown
      "tests": { "passed": 15, "failed": 0, "warned": 1, "skipped": 2, "missing": 0, "not_applicable": 0, "total": 18 },
      "qualified": true,                        // passed every gating check required of it: Tier 0,
                                                // Tier 1 and T0.11. Not whether it shipped.
      "version_qualified": true,                // both archives of ROCm 10.1 exist and qualified
      "published": true,                        // this run attached it to release b12850
      "already_published": false,               // true: an earlier run had already attached it
      "overall": "warn",                        // pass | warn | fail; fail exactly when qualified is false
      "tier0": "warn",                          // pass | warn | fail | missing
      "tier1": "pass",                          // pass | warn | fail | missing
      "blocked_by": [],                         // why it did not qualify, e.g. ["tier1 missing"]
      "blocking_tests": [],                     // the gating tests that failed, e.g. ["T1.2"]
      "results": {
        "T0.1": "warn", "T0.2": "pass", "T0.3": "pass", "T0.4": "pass",
        "T0.5": "pass", "T0.6": "skip", "T0.7": "skip", "T0.8": "pass",
        "T0.9": "pass", "T0.10": "pass", "T0.11": "pass",
        "T1.1": "pass", "T1.2": "pass", "T1.3": "pass", "T1.4": "pass",
        "T1.5": "pass", "T1.6": "pass", "T1.7": "pass"
      },
      "report_url": "reports/46350022101-win-rocm-10.1.json"
    }
  ]
}
```

### Field notes

- **`results`** has one entry per test: T0.1–T0.11 and T1.1–T1.7, as listed
  in [README.md](README.md). A test id added to the suite later appears here as
  soon as it runs, so the failure-frequency and heatmap views can be built from
  `index.json` alone. Removing or renumbering a test changes existing keys, so
  it comes with a `schema_version` bump. The values:
  - `pass`: the check ran and passed.
  - `fail`: the check ran and found a problem. It blocks the archive only if
    the test is gating; T1.4 and T1.5 never block.
  - `warn`: the check ran and found something worth recording that does not
    block, e.g. upstream test programs shipped in the archive (T0.1).
  - `skip`: the check ran but could not apply, e.g. T0.6 and T0.7 on Windows
    (Linux-only checks), and T0.10 on Linux, which bundles no ROCm.
  - `missing`: the check should have run for this archive and did not. A
    missing Tier 0, Tier 1 or T0.11 blocks the archive (see `qualified`).
  - `not_applicable`: the check was never going to run for this archive.
    T0.11 checks the final archive inside the release job, and only runs on
    archives still in the release at that point. An archive dropped before
    then — because the other archive of its ROCm version was missing — or
    never built has it `not_applicable`.
- **`tests`** counts the values in `results`, so
  `passed + failed + warned + skipped + missing + not_applicable == total`
  always holds. Use `qualified`, not the counts, to decide pass or fail.
- **`qualified`** is the verdict for this one archive: Tier 0 ran and no gating
  Tier 0 check failed, Tier 1 ran and no gating Tier 1 check failed, and the
  release job's final-archive check (T0.11) passed. A `warn` does not block,
  and non-gating tests never affect it. It does not say whether the archive
  shipped (`published`).
- **`version_qualified`** is `true` when both archives of this ROCm version —
  Windows **and** Linux — exist and qualified. A version ships only as a pair,
  so an archive can have `qualified: true` and `version_qualified: false`
  because its counterpart failed a check or never built. `null` means the run
  recorded no decision.
- **`published`** says whether this run attached this archive to the release
  `tag`. It can be `false` even when `version_qualified` is `true`: an upload
  can fail, and a run filling the gaps of an incomplete release never replaces
  an archive that release already holds. `published` describes what this run
  shipped, not what the release holds today.
- **`already_published`** is `true` when an earlier run had already attached an
  archive of the same name to the release `tag`, so this run did not upload its
  own, also when its release job stopped before uploading anything; `published`
  is then `false`. The release holds the earlier run's bytes, which that run's
  own row (with `published: true`) describes.
- **`overall`** is `fail` exactly when `qualified` is `false`. Otherwise it is
  the worst result of the gating tests that ran: `warn` if any of them warned,
  else `pass`.
- **`tier0` / `tier1`** are each tier's result: `pass`, `warn` or `fail` when
  the tier ran, and `missing` when it did not. The release job files T0.11
  under Tier 0, but T0.11 alone does not make `tier0` count as run.
- **`tag`** is the llama.cpp build number this run pinned, `b<upstream commit
  count>`, which is also the release tag. Every row of a run has it, whether or
  not anything shipped.
- **`build_result`** is how the archive's build job (`ubuntu-24-rocm` or
  `windows-rocm`) ended: `pass`, `fail` (including a timeout), `cancelled`,
  `skipped`, or `unknown` when the run's job list could not be read. Each
  build ends on its own: one ROCm version failing does not cancel the others.
- **`run_attempt`** is the attempt of the run that published the row. Rows of
  one run normally share it; a row kept from an earlier attempt that shipped
  its archive keeps that attempt's number. For the run's latest attempt, read
  `last_check.run_attempt`.
- **`generated_at`** is when the row's record was written. A re-run writes it
  again, later than any run that started after it, so order runs by `run_id`
  (rows are already newest-run-first) rather than by `generated_at`.
- **`blocked_by`** gives the reasons the archive did not qualify. It is empty
  when it qualified. The values:
  - `tier0=fail`: a gating Tier 0 check failed;
  - `tier0 missing`: no Tier 0 report;
  - `tier1=fail`: a gating Tier 1 check failed;
  - `tier1 missing`: no Tier 1 report, e.g. the GPU runner was offline;
  - `T0.11 missing`: the release job's final-archive check did not run on it;
  - on placeholder rows only: `build failed`, `build cancelled`, `build skipped`
    or `no report`.
- **`blocking_tests`** lists the gating tests that failed; empty when none did.
- **`gfx`** summarises the check that every gfx target was compiled into the
  GPU backend (T0.3): how many were requested, how many are present, and the
  names of any that are missing.
- **`gfx_target`** is the gfx target Tier 1 ran on, and `null` when Tier 1 did
  not run. **`hardware_validated`** is `true` only when Tier 1 confirmed the GPU
  it ran on is that target (T1.7). Every other target in `gfx.requested` was
  only checked for presence, never run. Don't present those as tested.
- **`report_url`** is relative to the base URL; it holds every check's
  `status`, `gating`, `error` and `details`.

### Placeholder rows

An archive with no record at all gets a placeholder row. This happens when its
build failed, so there was nothing to check, or when no check reported on it.
In a placeholder row:

- every test is `missing` except T0.11, which is `not_applicable` (or
  `missing` in the rare case the archive reached the release job's final-archive
  check but the check itself could not run, e.g. its metadata was lost);
  `tier0` and `tier1` are `missing`; `qualified`, `version_qualified` and
  `published` are `false`; `already_published` is `true` only when an earlier
  run had already put that archive in the release; and `overall` is `fail`;
- `blocked_by` follows `build_result`: `build failed`, `build cancelled`,
  `build skipped`, or `no report` when the build passed or its result is
  `unknown`;
- `gfx` is all zero and empty: there is no binary, and the target list lives in
  the build job;
- `gfx_target` is `null` and `hardware_validated` is `false`; `tag` and
  `artifact` are the ones the archive would have had.

The first row of the [`index.json`](#example-indexjson) example is a placeholder.

### `last_check`

A top-level object, written before `builds`, not a row: what the most recent
release run decided.

- **`status`** is `built` when the run built and qualified ROCm archives (its
  rows are in `builds`), and `unchanged` when a release run found the release
  for its tag already holding every ROCm version and built no ROCm archive. The
  tag only changes when upstream llama.cpp changes, so a run of `unchanged`
  checks means nothing new has landed upstream.
- **`tag`** and **`upstream_sha`** are what that run resolved — for an
  `unchanged` run, the release that already held every ROCm version.
- **`run_id`**, **`run_attempt`**, **`run_url`**, **`event`** identify the run;
  **`checked_at`** is when it published.

Like `latest/`, `last_check` never moves back: re-running an older run leaves a
newer run's `last_check` in place.

The freshest row in `builds` can therefore be days old while `last_check` is
from this morning; that is the normal state when upstream is quiet.

## `reports/<build_id>.json`

The `qualification-<archive>.json` record exactly as `aggregate.py` wrote it (`kind: "qualification_record"`):
- the `build` metadata (archive, `os`, `rocm_version`, `llamacpp_tag`,
  `upstream_sha`, `gfx_target`, `hardware_validated` and the run),
- `overall`,
- `promoted`,
- `promotion.blocked_by` (why this archive did not qualify) and
  `promotion.version_blocked_by` (why its ROCm version was withheld because of
  the other archive, e.g. `["win: tier1=fail"]` or `["win: no report"]`, so an
  archive that passed its own checks but did not ship still says why),
- raw `counts`,
- the `gfx` audit, and
- `tiers` with every test.

The release holds a record next to each archive it shipped, normally attached
by the run that uploaded the archive. When an earlier run had already attached
that record, the release keeps the earlier one, so the record here is the one
that describes this row. A withheld archive's record is only here.
The record's own `build.build_id` (`<artifact>@<run_id>`) differs from the feed's `build_id`; use the feed's.

For a placeholder row it is a placeholder (`kind: "qualification_placeholder"`) with the same top-level fields:
- `build` metadata,
- `overall: "fail"`,
- `promoted: false`,
- `promotion.blocked_by`,
- `build_result` (in the feed's vocabulary),
- the empty `gfx` block,
- zero `counts` and
- empty `tiers`.

## `latest/<os>-rocm-<ver>.json`

The newest full record for one archive (for example `latest/win-rocm-10.1.json`),
for status tiles that want the current state without scanning the index. A
placeholder is written here too, so a tile shows a failing build instead of the
last good one. It is replaced only by a record from the same run or a newer one
(a higher `run_id`), so re-running an old run cannot move it backwards.

## Versioning and growth

Bump `schema_version` on any breaking change to `index.json` or the row shape,
or when an existing value changes meaning. Removing or renumbering a test
changes existing keys, so it comes with a `schema_version` bump. Adding a field
is not breaking. The dashboard should read `schema_version` and show a notice,
rather than break, on a version it does not know.

The `schema_version` inside each record under `reports/` and `latest/` is a
separate number. It versions the record written by `aggregate.py` (`report.py`
sets it), not `index.json`, so the two do not have to match and change
independently.

A feed written by an older `schema_version` is not mixed with newer rows: the
first publish of a new version starts a fresh `index.json`, `reports/` and
`latest/`. The old files stay in the branch's git history. A publish whose
`schema_version` is older than the feed's writes nothing and fails.

`index.json` grows by eight rows per run that builds ROCm archives, about
sixteen a day from the two scheduled runs, and by nothing on a run whose release already held every ROCm
version. That is comfortable to poll for a long time, especially compressed. If
it ever is not, older rows will move into per-month files under a new
`schema_version`.
