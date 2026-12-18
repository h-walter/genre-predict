# Plan: raising accuracy

Written 2026-12-18 from the measurements in `levers.txt` (`scripts/levers.py`)
and the results in [RESEARCH.md](RESEARCH.md).

## What limits it now

| Question | Measured | Meaning |
| --- | --- | --- |
| More of the same public data? | Broad genre on Beatport: 70.7 % with 10 % of training artists, 76.3 % with half, 75.7 % with all | Flat. More scraped clips won't help. |
| More of a DJ's own tags? | 8 genres: 23.6 % at ~7 tracks a genre, 29.1 % at ~28 (top three: 57 % → 61 %) | Still rising, slowly: roughly +3 points per doubling. |
| A different encoder? | Ours 29.0 %, Discogs-EffNet 26.9 %, Beatport classifier 23.6 %; combined 28.4 % | No. They all hear the same things. |
| Song structure? | Sections, layout, order: no gain at 300 tracks | No. |
| Train on every 8-bar section? | 31.4 % vs 29.0 % | Small, free gain. |
| Artist's other tracks / label tag? | Artist: 31 % of tracks, right 55 %. Label tag on 9 % of files | Weak from file tags alone. |

**The bottleneck is labels, not input or model.** Three signs: every encoder
lands in the same place; public data plateaus while its labels are loose
(training "House" is a catch-all); and fine genres are fuzzy even for people.
Discogs and Beatport agree on a track's genre only
[63 % of the time, 81 % within the family](https://github.com/EyalDelarea/flackey/issues/146)
(small informal check), and the best published audio-only result on 30 Beatport
EDM subgenres is [60.6 % with 2,500 tracks a genre](https://arxiv.org/abs/2110.08862).

## Realistic targets

| Level | Now | Target |
| --- | --- | --- |
| Broad (15) | 79 % every track; 88 % on the 71 % it fills in | 92 % on 80 % |
| Fine (a DJ's 8 hard-dance genres) | 29 %, top three 61 % | ~45 %, top three ~80 %, rising as the DJ tags more |

Sound alone tops out around 60 % on fine genres even with thousands of tracks
a genre, because the labels themselves disagree that often. A store lookup
doesn't close the gap for this DJ: Discogs lists a quarter of their tracks and
agrees with their genre on under half of those
([Vibechek](https://github.com/captinjack99/Vibechek)'s 73 % with lookup is on
its own test set, whose genres may be closer to the stores').

## Steps, in order

Revised after step one (results in RESEARCH.md, "Discogs as a label source"):
relabelling from Discogs changed nothing, free audio for hard house,
hardstyle or ghettotech barely exists, and Discogs agrees with a DJ's own
genres only 45 % of the time on the quarter of tracks it lists. Fine genres are
the DJ's own taxonomy, so they have to be learned from the DJ.

1. ~~Relabel the training set from Discogs.~~ Done: no gain (88.6 % vs 87.6 %
   filled-in broad, techno 39 %).
2. **Learn each DJ's genres from their own library.** Built: `scripts/personal.py`
   (30.8 %, top three 61 %; its certainty doesn't mark right answers, so it
   suggests and never fills in; asking least-sure first: +3 points). A per-user head on the
   shared encoder, trained on the tracks they have tagged and retrained in
   seconds on each correction; ask about the least certain tracks first. Train
   on every 8-bar section (+2.4). Show the top three (61 % vs 29 %).
3. **Broad genre stays the shared model** (88 % right on 71 % of tracks), and
   seeds the per-user head where a DJ has few tags.
4. **Offline Discogs lookup as a hint, not an answer.** The CC0 dump gives a
   lookup with nothing sent anywhere; on a match, show its styles beside the
   suggestion and feed them to the per-user head as features. Covers ~25 % of
   a DJ's tracks; worth measuring as a feature once step 2 exists.
5. **A fresh test set** of tracks the DJ tags after the head is trained, scored
   once.

Not worth doing now: more scraped clips, bigger or other encoders, song
structure, non-commercial models (MAEST, MERT, Discogs-EffNet).

## Licences to settle before shipping weights

Discogs' monthly data dumps are CC0 (fine for labels); its API has separate terms. Training audio stays Creative Commons
netlabel/FMA/Jamendo, with the same open question about non-commercial clips.
