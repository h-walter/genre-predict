# genre-predict

Predicts a track's genre from its audio, locally. It names a broad genre
(house, techno, trance, drum & bass, hip hop… 15 in all) and, when sure enough,
a subgenre (30). Built for [TuneOx](https://github.com/h-walter/tuneox), a DJ
library manager, but standalone.

On 590 Beatport tracks it never trained on, it fills in a broad genre for 71 %
of them and is right 88 % of the time it does; the right genre is in its top
three 94 % of the time. Techno vs house is its weak spot. Full results and what
was tried: [RESEARCH.md](RESEARCH.md).

## How it works

Only the sound: no title, artist, tags or filename. 10 s windows every 5 s,
minus the third with the least bass, go through a fine-tuned
[CLAP](https://huggingface.co/laion/clap-htsat-unfused) audio encoder (Apache-2.0)
beside 117 rhythm and level features. It scores 30 subgenres; a broad genre's
score is the sum of its subgenres' (`scripts/tree.py`). Exported to ONNX it is
32 MB (8-bit) and takes about 19 ms per window on a laptop CPU.

## Setup

Python 3.12 and ffmpeg.

```bash
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
```

Scripts run from the repo root and write their data beside them (`clips/`,
`mels/`, `emb/`, `models/`, `gs/`), all ignored by git.

## Rebuilding the model

| Step | Script |
| --- | --- |
| List Creative Commons netlabel releases on archive.org | `ia_catalogue.py ia/catalogue.jsonl` |
| Count FMA and MTG-Jamendo genres (download their metadata first) | `count.py` |
| One balanced list of sources, tags → one genre | `manifest.py` (uses `labels.py`) |
| Fetch 30 s clips, at most 10 per artist per genre | `fetch.py` → `clips/`, `clips.csv` |
| Spectrograms and rhythm features | `mels.py list.txt`, `rhythm.py list.txt emb/rhythm.npz` |
| Fine-tune on everything | `finetune.py models/ft_all.pt 5 8 all` |
| Beatport test set (GiantSteps; test only) | `gs_fetch.py`, `gs_prep.py` |
| Score | `final.py models/ft_all.pt` |
| Export to ONNX, then 8-bit | `export.py`, `quant.py` |
| Predict for your own files | `predict.py list.txt out.csv` |

## Your own genres

Fine genres are each DJ's own, so they're learned from the tracks you've tagged.
`sections.py <stick or library root> emb/mine.npz` encodes your tracks once
(needs rekordbox analysis for the beat grid); then

```bash
venv/bin/python scripts/personal.py suggest.csv tags.csv emb/mine.npz
```

with `tags.csv` as `file,genre` (empty genre = untagged) writes three
suggestions for each untagged track, least sure first. Tag or correct a few of
those and run it again: it retrains in about a second. `EVAL=1` scores it on
your tags instead. On one DJ's 8 genres: right 31 %, in the top three 61 %.

`clips.csv` lists every training clip's source, id, genre, artist and licence,
for credit and to rebuild the set; the audio itself isn't redistributed.
`sections.py` and `mine_cv.py` are the song-structure experiment (8-bar sections
on rekordbox's beat grid, read with `anlz.py`).

## Licences

Code: GPL-3.0. The training clips are Creative Commons, but many are
non-commercial or no-derivatives, and MTG-Jamendo is for non-commercial
research, so whether trained weights can be shipped is unsettled. No weights
are published here yet.
