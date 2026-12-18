# Genre prediction from audio

A local model that names a track's broad genre (15) and, when sure enough, its
subgenre (30). Measured 2026-12-17. Not wired into TuneOx yet. Scripts are in
`scripts/`; audio, features and model weights stay local (see README).

## Result

Tested on Beatport clips with the shop's own genres (GiantSteps tempo and key
sets), never used for training. Cut-offs were fixed on one half; the other
half was scored once (590 tracks, nearly all dance music):

| | Final half |
| --- | --- |
| Broad genre right, every track | 78.8 % |
| Right one in the top three | 93.9 % |
| Filled in (confidence ≥ 0.47) | 71 % of tracks, 88.3 % right (± 3.1) |
| Subgenre right, every track | 50.6 % |
| Subgenre given (confidence ≥ 0.48) | 38 % of tracks, 74.3 % right |

Beatport genres that fit two of ours (minimal, glitch hop, hard dance, hardcore
/ hard techno, indie dance / nu disco, pop-rock) count as right for either;
electronica and DJ tools are left out.

Weak: **techno is right on 39 %** (mostly called House; techno is in the top three
98 % of the time over both halves). Chill-out, hip hop, reggae and pop had 3–12
test tracks each and did badly. Non-dance genres were only checked against the
noisy training tags, on an earlier pilot.

## How it works

1. Mono 48 kHz audio, 10 s windows every 5 s. Drop the third with the least
   bass (30–140 Hz) and average the model over up to 12 of the rest.
2. Log-mel input to the audio encoder of `laion/clap-htsat-unfused`
   (Apache-2.0, 27.6 M parameters), fine-tuned for 6 epochs.
3. Rhythm features beside it: onset autocorrelation at 60–200 BPM in three
   bands plus level statistics, from the bassiest 30 s.
4. 30 subgenre probabilities; a broad genre's score is the sum of its
   subgenres' (`scripts/tree.py`).

ONNX export: 114 MB, about 29 ms per window on an M3 Max CPU, same output as
PyTorch. The 8-bit version (`genre_int8.onnx`) is 32 MB and 19 ms per window; its top
subgenre matches on 98.75 % of 400 windows (the accuracy table wasn't rerun with it).

## What mattered

Broad genre right on Beatport clips, simple classifier on the unchanged encoder:

| Audio used (1,091 tracks, early training set) | Right |
| --- | --- |
| Before the drop only | 44.5 % |
| Either side of the drop | 54.1 % |
| After the drop only | 58.8 % |
| A blind 30 s | 58.6 % |
| Whole clip | 65.4 % |
| Whole clip minus the third with least bass | 67.5 % |

The drop rows hear less audio (10–20 s) than the others. On the choice half
(553 tracks): full training set 71.6 %, plus rhythm 78.1 %, fine-tuned 81.0 %.
Leaving out the Jamendo dance clips cost 15 points.

Three retrains aimed at techno (2026-12-18), same data and seed otherwise, scored
on the final half with cut-offs re-chosen on the choice half:

| Change | Right when filled in | Techno right |
| --- | --- | --- |
| None (shipped model) | 88.3 % | 39 % |
| Train only on each clip's two bassiest 10 s sections | 87.9 % | 39 % |
| Drop the 461 Jamendo/FMA clips tagged plain "Techno" | 87.9 % | 16 % |
| Add 706 netlabel techno clips (archive.org, 1,207 techno in all) | 87.6 % | 41 % |

Section choice in training doesn't matter (only a fifth of training clips have
a section 6 dB+ thinner in the bass). The hobbyist "Techno" tags are loose but
still the model's main source of techno: without them Beatport techno goes to
House even more. More than doubling the techno with netlabel releases didn't
move it either. Across both halves, 28 of 93 Beatport techno tracks come out as plain House
and 13 as Deep House, only 2 as Tech House, so it isn't a borderline call. A likely cause is the House side:
most training "House" is Jamendo, where the tag covers almost any four-on-the-floor
electronic track, so House works as a catch-all. Fixing that needs labels someone
trusts (a DJ's own library or corrections), not more scraped tags. The final half
has now been scored several times, so small differences between these rows are
noise; a fresh test set is needed before choosing between them.

`laion/larger_clap_music` on Hugging Face is unusable as published: its input
batch-norm statistics are unset, so embeddings are close to noise.

### Song structure (2026-12-18)

Does it help to cut a track into 8-bar sections on its beat grid and give the
model the song's layout? Tested on 199 full tracks from one DJ's stick with
their own genre tags (8 genres with 12+ tracks: Hard House, Hard Techno,
Ghettotech, House, Techno, Trance, Hardstyle, Tech House; chance 12 %). Beat
grids and phrases come from rekordbox's ANLZ files (`PQTZ`, `PSSI`), read as
TuneOx's `crates/tuneox-pioneer/src/anlz.rs` does (`scripts/anlz.py`). Each version learns the DJ's genres
from the fine-tuned encoder's embeddings, whole artists held out, 3 × 5 folds:

| Input | Right |
| --- | --- |
| Blind 10 s windows, averaged (current way) | 28.0 % |
| 8-bar sections on the grid, averaged | 30.7 % |
| Sections + layout (phrase shares and lengths, breakdowns, intro, BPM) + drop and breakdown sections summarised apart | 30.0 % |
| A small transformer reading the sections in order | 23.5 % |
| Layout and band levels only, no sound | 22.8 % |

Rerun on 300 tracks (adding the DJ's rekordbox library: tags read from the
files, beat grids and phrases from rekordbox's local ANLZ files, whose `PPTH`
holds only `?/<file name>`, so tracks are matched through `djmdContent`
`AnalysisDataPath`):

| Input | 199 tracks | 300 tracks |
| --- | --- | --- |
| Blind windows (current way) | 28.0 % | 29.4 % |
| The current model's 30 genre scores | 27.1 % | 30.4 % |
| 8-bar sections on the grid | 30.7 % | 30.1 % |
| Sections + layout + drop/breakdown summaries | 30.0 % | 28.6 % |
| Sections in order (transformer) | 23.5 % | 25.4 % |
| Layout and band levels only | 22.8 % | 26.3 % |

With more tracks the beat-cut gain disappears: every way of feeding the audio
scores about the same, and structure and order add nothing. Layout alone is
above chance, but the sound already carries it. The ceiling here is the labels
and their number (~25–60 a genre, eight neighbouring 125–160 BPM genres), not
the input format. Hard Techno is the worst (9 %), mostly called Trance or
Hard House; Hardstyle and Tech House are the best (50–60 %).

### Other open models (2026-12-18)

Same 289 tracks and folds as above (one DJ's tags, 8 genres, chance 12 %),
the same simple classifier on each model's features, plus Discogs-EffNet's own
answer restricted to those 8 styles (Discogs names them identically; Ghettotech
is "Ghetto"):

| Model | Right |
| --- | --- |
| Ours (fine-tuned CLAP + rhythm), retrained on the DJ's genres | 29.0 % |
| [Discogs-EffNet](https://essentia.upf.edu/models.html) features, retrained | 26.9 % |
| Discogs-EffNet's 400 style scores, retrained | 23.5 % |
| [Beatport EDM classifier](https://github.com/mir-aidj/EDM-subgenre-classifier) features, retrained | 23.6 % |
| Ours + Discogs-EffNet features | 28.4 % |
| Discogs-EffNet as it comes | 25.3 % |

None beats ours, and combining adds nothing. Out of the box, Discogs-EffNet
calls most hard dance "Techno" (Hard Techno 12 %, Hard House 15 %, Tech House
4 %); the Beatport classifier calls almost everything above 140 BPM
"hard-dance". Discogs-EffNet models are CC BY-NC-SA, so they could not ship
anyway (`scripts/discogs.py`).

The Beatport classifier (MIT) as published is broken: its prediction script
feeds raw power mels, and scores 9 % on GiantSteps Beatport clips (44 clips, 11
of its genres). Log-scaled mels, as its training data must have been, bring it
to 45 %. Its saved model is a legacy pickle that also holds an unused GRU;
`scripts/edm.py` reads it with an unpickler that refuses every class but the
expected torch layers and copies the weights into the repo's model class.

## Training data and licences

11,870 clips of 30 s (12,576 with the netlabel techno top-up, not in the shipped model), at most 10 per artist per genre: archive.org netlabel
releases whose tags agree on one genre, FMA and MTG-Jamendo. All are Creative
Commons, but **many are non-commercial or no-derivatives**, and MTG-Jamendo is
offered for non-commercial research. Whether weights trained on them may ship in
a GPL app is unsettled; decide that before releasing the model. The clips
themselves must not be redistributed. MAEST, MERT and MuQ weights are
non-commercial, so they weren't used.
