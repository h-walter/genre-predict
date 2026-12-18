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

## What limits accuracy (2026-12-18)

`scripts/levers.py`, output in PLAN.md: public-data learning curve is flat
(broad genre on Beatport 70.7 % → 76.3 % → 75.7 % at 10 / 50 / 100 % of
artists, frozen encoder); on a DJ's 8 genres accuracy rises ~3 points per
doubling of tagged tracks (23.6 % at ~7 a genre, 29.1 % at ~28; top three
57 % → 61 %); training on every 8-bar section gives 31.4 % vs 29.0 %. The
next steps are in [PLAN.md](PLAN.md).

## Discogs as a label source (2026-12-18)

Discogs' monthly releases dump (2026-12-01, CC0, 10.6 GB) streamed to its
5,048,551 electronic releases (`scripts/discogs_dump.py`).

**Relabelling the training set.** 1,409 of the 3,350 netlabel releases in
training match a Discogs release by catalogue number, confirmed by a track
title or by artist and label (`scripts/discogs_match.py`); 980 have one clear
genre, and the old tag agrees on 77 %. Relabelling those (586 clips) and
retraining: broad right when filled in 88.6 % (was 87.6 %), techno 39 % (41 %).
No change: the netlabel tags were already mostly right; the loose ones are
Jamendo's, which Discogs can't match.

**More netlabel audio per style.** Across all 61,508 Creative Commons netlabel
releases, 11,345 match Discogs, mostly ambient, experimental and IDM. Hard
House 3, Hardstyle 8, Ghetto 11, Hard Techno 42, House 277 (32 with one clear
genre). Club genres of this kind come out on commercial labels; free audio for
them barely exists.

**Offline lookup of a DJ's tracks** (artist + title against the dump, nothing
sent anywhere; `scripts/discogs_lookup.py`): 73 of 289 found (25 %; edits,
bootlegs and new releases are missing). Where found, the DJ's genre is among
the Discogs styles 45 % of the time: Discogs files most hard techno, hardstyle
and ghettotech under "Techno". Store genres and a DJ's genres are different
taxonomies.

## Personal classifier (2026-12-18)

`scripts/personal.py`: a logistic regression on every 8-bar section of the
DJ's tagged tracks (section embedding from the shared model + the track's
rhythm features), averaged per track. Retrains from scratch in about a second
on 355 tracks, so a correction is an edited tag and a rerun. Writes three
suggestions for every untagged track, least sure first.

Artists held out, 8 genres, 289 tracks: right 30.8 %, in top 3 61.0 %. Adding
the shared model's 30 scores as features: 29.5 % (no help). All 12 genres with
at least 5 tracks (355 tracks): 26.6 %, top 3 54.4 %.

Its certainty means little: on the 41 % of tracks where its top score is at
least 0.5 it is right 35.5 %, barely above 30.8 % overall. So it should
suggest, never fill in.

Asking about the least-sure tracks first (`scripts/ask_sim.py`, 10 splits,
starting from two tracks a genre, 10 more per round): 33.2 % at 126 tagged
tracks vs 29.9 % picking at random, and above the 29.8 % from tagging all 226.
The gain is a few points; the order still pays because the confusing tracks
it leaves for last also hurt training.
