# montager

Turn your family's photo folders and old scanned albums into a print-ready mosaic where every tile is a
portrait of the people you chose, recognised on your own machine and never uploaded.

For example: a photo of your children, rebuilt from every photo of you and your partner, including the
prints in the albums from before phones.

![A cartoon picture of two children rebuilt from 1,536 cartoon portraits of their parents, with a close-up showing individual tiles](docs/sample.jpg)

*A made-up example: the tiles here are cartoon drawings, not photos, laid out and rendered by montager
itself (`scripts/make_sample.py`). With real photos, each tile is a snapshot of one of the people you
chose.*

- **People, not just pixels.** Local face recognition picks out each chosen person's photos and crops
  every tile around their faces, so up close the tiles read as people.
- **Scanned albums count.** A scanned scrapbook page holding ten prints becomes ten tiles, one per
  recognised face.
- **Each photo once.** A global assignment uses each photo at most once. With too few photos, repeats
  are kept a set distance apart.
- **The faces in the target are protected.** Matching is weighted towards the faces in the target
  photo. A light tint and colour shift keep them recognisable without washing the tiles out.
- **Print and screen.** It makes a 300 dpi sRGB TIFF and JPEG, an actual-size test-print crop and a
  manifest of every tile. An offline deep-zoom viewer shows each tile's source photo when you click it.
- **Private by design.** Everything, including face recognition, runs on your machine. Nothing is
  uploaded.

```
montager ingest     # unzip downloads, fingerprint files, check counts
montager prep       # decode, dedupe, recognise faces, crop tiles, contact sheets
montager targets    # optional: rank photos that show all target_people, to pick a target
montager preview    # low-res mosaics at several tints, with a face close-up
montager render     # 300 dpi TIFF + JPEG, test-print crop, manifest
montager viewer     # offline deep-zoom viewer
montager verify     # check the outputs and report
```

Each stage caches its work under `data/work/` and is safe to rerun. Changing a setting and re-rendering
takes seconds to minutes; the expensive face scan runs once.

## Install

Needs Python 3.10+ and libvips (`brew install vips` or `apt install libvips`).

```
pip install -e .            # or: uv pip install -e .
scripts/get_models.sh       # downloads the two face models into models/ and checks their hashes
cp config.example.yaml config.yaml
```

Then run `montager -c config.yaml <command>`, or `python -m montager.cli -c config.yaml <command>`.

## What it needs

- **No GPU.** Face recognition runs on the processor, through OpenCV. A graphics card is neither
  needed nor used.
- **Memory.** The face scan runs several worker processes at once, and each can peak above 1 GB on
  large scans. By default `prep` and `targets` start one worker per CPU, keeping one free, with no
  more than one per 2 GB of memory and at most 16. `--workers N` overrides that; lower it if the
  machine runs short of memory. Everything after the scan runs in one process and stayed under 1 GB
  in the run below.
- **Disk.** Room for your photos twice over if you start from zips (`ingest` unzips them and keeps the
  zips), plus about 1 GB for caches, the print files and the viewer.
- **Time.** The face scan and the viewer are the slow steps, and each runs once. Trying new settings
  with `preview` or `render` takes seconds.

montager has been run on one machine so far, so there is no tested minimum. That run was on a 24-core
desktop (Intel Core i9-14900KF, 64 GB of memory, NVMe disk, Ubuntu) that was busy with other work,
using 8 workers. The library was 3,664 photos, 559 of them scanned album pages, and the result was a
60×40 mosaic for a 36×24 in print.

| Step | Time | Peak memory |
|---|---|---|
| `prep`: face scan | 5 min | 10 GB |
| `prep`: album pages and tile cropping | 10 min | 11 GB |
| `preview` (three tints) | 8 s | 0.4 GB |
| `render` | 10 s | 0.8 GB |
| `viewer` | 12 min | 0.9 GB |
| `verify` | under 1 s | under 0.1 GB |

A machine with fewer cores or less memory runs fewer workers, so its scan takes longer and uses less
memory.

## Inputs

montager reads folders of photos; it does not connect to any photo service. Under `data_dir`:

| Folder | What goes in it |
|---|---|
| `raw/<key>/` | One folder per person in `people:`. It should be **mostly that person's photos**: prep learns each face from the photos only that person's folder holds. Any photo service's face grouping, or your own sorting, will do. |
| `raw/<key>/` for `sources:` | Optional extra folders, such as a shared album. Who is in each photo is decided by face recognition alone. |
| `zips/<key>/*.zip` | Optional. `ingest` unzips these into `raw/<key>/`. It never modifies them, and it keeps the original file times. |
| `manual/` | Optional. Anything you want considered whatever the face check says, such as scanned prints. |
| `raw/target/` | The photo to recreate (`target:` in the config). |

Originals are never modified; all work happens on copies.

`ingest` fingerprints every file by content, so the same photo in two folders is one photo labelled
with both people. If you give `album_count`, it reports a short download.

**Scanned album pages.** If your scans are whole album pages, with several prints on each, list a
file-name pattern under `prep.pages`. Those files are scanned at full resolution, and every
recognised face (or a couple standing together) becomes its own tile.

## Workflow

1. **Reference faces.** Run `montager prep --refs-only`, then look at `work/refs/refs_<key>.jpg`. Each
   sheet shows the face prep thinks belongs to that person. If they are right, create
   `work/refs/confirmed.json` (for example `echo '{"ok": true}' > data/work/refs/confirmed.json`).
2. **Tiles.** Run `montager prep`. Check `work/prep_report.txt` (counts by person and decade, and
   reasons for rejection), `work/sheets/accepted.jpg` and `work/sheets/rejects.jpg`. Wrong people,
   ID documents and similar go under `prep.exclude`; rerunning is cheap.
3. **Target.** Use your own photo, or list the people in it under `target_people` (each with a folder
   of their photos under `sources:`) and run `montager targets`. It ranks photos showing all of them
   by face size, sharpness, contrast and background clutter, and writes `work/targets/shortlist.jpg`.
4. **Look.** `montager preview` renders the whole mosaic plus a close-up of the faces at several tints
   (`--tints 0,0.15,0.25`, `--shift 0.5`, `--grid 48x32` to compare a coarser grid). Pick settings
   and put them in the config.
5. **Print.** `montager render`, then `montager viewer` and `montager verify`. Print
   `out/print/test_print_6x6in.jpg` at actual size first, to judge how legible the tiles are.

## How matching works

- Each tile and each grid cell gets a signature: the average colour of a 4×4 grid in CIELAB, plus an
  8×8 brightness pattern for shape.
- The cost of a tile in a cell is the colour distance plus a weighted shape term. Cells over the target's
  faces count `face_region` times more, and photos with several of the people get a small bonus.
- `scipy.optimize.linear_sum_assignment` solves the whole grid at once, which is exact when every photo
  is used at most once. With fewer photos than cells, each photo gets extra copies whose cost rises
  with each reuse. A heuristic repair pass then swaps tiles until every repeat is at least
  `min_repeat_distance` cells apart. Pins are honoured.
- Rendering moves each tile's average colour part of the way towards its cell (`color_shift`), then
  blends a little of the target over it (`tint`, at most 40%).

## Tuning the look

- `tint` (0 to 0.40): higher makes the faces easier to read, but the tiles look more washed out.
- `color_shift` (0 to 1): keeps each tile's detail while matching its overall colour. It usually lets
  you use less tint.
- `tone_match`: affects matching only. It stretches the target's brightness to the range your tiles
  cover.
- `grid` / `reuse`: with fewer good photos than cells, compare a coarser grid (`preview --grid`)
  against limited reuse.
- `weights.face_region`: raise it if the faces in the target are not coming through.

## Viewer

`montager viewer` builds `out/viewer/`. Open `index.html` straight from disk; it needs no server and
no network. Clicking a tile shows its source photo and date. It uses OpenSeadragon 5.0.1, vendored in
`vendor/openseadragon/` under its BSD licence.

## Privacy

- Nothing is uploaded. Photos, face data, caches and outputs live under `data_dir`, and git ignores
  them, along with your `config.yaml` (which holds names and exclusions).
- Face embeddings are stored only in `work/prep/` (plus reference faces in `work/refs/`). Delete
  those folders to remove them.
- Face embeddings count as biometric data under laws such as the GDPR and Illinois' BIPA. Use montager
  on photos of people who are happy for you to, and don't share your `data_dir`.
- An AI assistant driving montager is a separate matter: anything it opens is sent to its provider.
  See the appendix on running it with an AI assistant.

## Tests

`pip install -e .[test] && pytest` covers cropping, deduplication, album-page face grouping, assignment
(uniqueness, repeat distance, pins) and features. Face recognition and rendering are checked with the
contact sheets and `montager verify`.

## How it compares

Most of the matching ideas here are well established. The newer part is the people-focused pipeline
around them:

- **Already established, and credited:**
  - optimal assignment with a linear-sum solver, as in [phomo](https://github.com/loiccoyle/phomo);
  - allowing repeats by duplicating candidates at a rising cost, proposed in
    [danielballan/photomosaic#16](https://github.com/danielballan/photomosaic/issues/16);
  - a minimum distance between repeated tiles, as in AndreaMosaic, Metapixel and Foto-Mosaik-Edda;
  - blending the target over the tiles, as in Metapixel and others;
  - deep-zoom viewers with click-to-source, offered by several tools.
- **Less common:**
  - choosing tiles by recognising specific people locally, learned from one folder per person and
    confirmed on a contact sheet, with no photo-service account;
  - tagging tiles by who is in them;
  - cutting one tile per recognised face (or couple) from scanned album pages;
  - ranking candidate target photos;
  - checking the print output, with an actual-size test crop and a `verify` report.

montager contains no code from other mosaic projects.

## Credits and licences

- Face detection: [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT).
- Face recognition: [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) (Apache-2.0).
  Both come from OpenCV Zoo, are run with OpenCV, and are downloaded by `scripts/get_models.sh`, not
  bundled.
- Deep zoom: [OpenSeadragon](https://openseadragon.github.io/) (BSD-3-Clause), vendored.
- montager itself: MIT, see `LICENSE`.

## Appendix: collecting photos from Google Photos

Google's Library API can no longer read an existing library, and the Picker API has no people search, so
montager starts from downloads you make in the normal web interface. This is what worked:

1. **Create album → Select people & pets**, then choose one person. This makes an auto-updating album
   of everything Google has grouped as that person. Wait until its item count stops growing (backfill
   can take a few minutes), and note the count as `album_count`.
2. Point your browser's download folder at `data/zips/` (or a symlink to it) so big zips never fill a
   small disk.
3. Download in batches of a few hundred: tick the first item, scroll, **shift-click** the last, check
   the "N selected" count and press **Shift+D**. "Download all" on a large album can sit on
   "Preparing…" indefinitely. Leave long videos unselected; they are useless as tiles. Record how many
   you left out as `skipped`.
4. File each finished zip under `zips/<key>/`. `scripts/file_zip.sh data/zips A batch01 412` waits for
   the next finished download, tests it, checks it holds 412 files and moves it into place.
5. Shared albums download the same way. Put them under `sources:`.
6. Scanned scrapbook pages tend to sit in a child's face group rather than a parent's, because small
   faces on a busy page are rarely grouped. Download the groups they are in and use `prep.pages`.

## Appendix: running it with an AI assistant

Much of the work is slow and mechanical: batch downloads, a long face scan, reports to read and
settings to compare. An AI assistant that can run commands on your computer can do that part while you
make the decisions. Claude Code and the Claude desktop app are examples; any assistant that can use a
terminal should work, and one that can also drive your browser can do the downloads in the appendix
above.

**What the assistant sees leaves your machine.** montager still uploads nothing, but a cloud assistant
sends its provider whatever it opens:

- Text reports (`prep_report.txt`, the `verify` report) hold counts and file names, not pictures.
- If it opens a contact sheet, a preview or a photo, that image is sent.
- If it drives your browser, it works from screenshots of your photo library.

Decide which of these you accept and say so in the prompt. The sample below keeps images to yourself.

```
I want to make a photomosaic with montager. Read README.md in this folder first.

Target: <a photo of whom, and its path, or "help me find one with montager targets">
Tiles: photos of <person A> and <person B>, in <folders, or zips I have already downloaded>
Print: <36x24 in, landscape>
Data folder: <a path on a disk with plenty of room>

Steps:
1. Install montager, run scripts/get_models.sh, copy config.example.yaml to config.yaml and fill it in.
2. Run `montager ingest` and tell me whether the counts match.
3. Run `montager prep --refs-only`, then stop. I will check the reference sheets myself.
4. When I confirm, run `montager prep`, summarise work/prep_report.txt and tell me which sheets to
   look at. Add what I ask you to exclude to prep.exclude and rerun.
5. Run `montager preview` at tints 0, 0.15 and 0.25, and tell me where the files are.
6. When I have chosen settings, run render, viewer and verify, and tell me what verify reports.

Rules:
- Never modify, move or delete my original photos.
- Do not open any image yourself. Read only the text reports, and give me paths to look at.
- Stop and ask whenever a step needs my judgement.
- Do not upload anything, and do not commit config.yaml or anything under the data folder.
```

To let the assistant judge the sheets and previews as well, or do the Google Photos downloads, remove
the "Do not open any image" rule and add those steps. That is quicker, but it means those images go to
the assistant's provider.
