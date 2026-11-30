# Milestone 5 public-data validation

The benchmark used DopplerTrace v0.4.0 with its existing detector settings. The DLR run used the speed of sound measured by the dataset authors. No thresholds were fitted on the evaluation subset. The results measure review indicators, edit localization, and availability of usable acoustic candidates. Authenticity assessments remain inconclusive.

## Controlled edits on field recordings

ESC-50 contains labeled excerpts from public Freesound recordings. The study selected one excerpt per category and fold across 12 categories, keeping each original source ID only once. These 60 published excerpts are nominal controls. Their earlier recording and editing history is unknown. [ESC-50 repository and attribution](https://github.com/karolpiczak/ESC-50)

Each five-second excerpt supplied an untouched case and three paired variants. The variants replaced the interval from 2.50 to 4.50 seconds with audio from a different recording of the same category, duplicated earlier audio from the same excerpt, or mixed in another excerpt at −12 dB relative RMS. This produced 240 WAV cases. The 48 additional MP3 cases used the same four variants for fold 5, transcoded to 64 kbps with a gain factor of 0.8. Published filenames, parent and donor IDs, file hashes, and exact ground-truth intervals are in the case results.

An alert is any review indicator. An edit is localized if one reported interval reaches at least 0.20 intersection over union with the known edit. Blind scoring excludes reference-derived findings. Reference-assisted scoring includes blind findings and findings from the supplied, aligned original. A reference alignment failure remains in the denominator. The metric files include category-cluster bootstrap intervals where there is variation and at least two groups.

| WAV case | Blind alerted | With reference alerted | Blind localized | With reference localized |
| --- | ---: | ---: | ---: | ---: |
| Published excerpt | 2/60 | 2/60 | — | — |
| Replacement | 23/60 | 58/60 | 21/60 | 57/60 |
| Copy–move | 57/60 | 60/60 | 57/60 | 60/60 |
| Overlay at −12 dB | 4/60 | 52/60 | 3/60 | 51/60 |

Across the 180 injected WAV edits, 81 localized blind and 168 localized with a reference. At the stricter 0.50 overlap threshold, those counts were 59 and 168. The published WAV controls produced two indicators in five minutes of audio, or 0.40 per minute. On the same 12 parent recordings used for the transcode, reference-assisted overlay localization fell from 9/12 for WAV to 5/12 for the MP3-plus-gain condition. The transcode combines codec and gain changes. WAV reference controls used the same original as the reference. The MP3 controls used a different encoding of that original.

## Externally generated environmental edits

FakeSound publishes ten-second clips with segments generated using audio inpainting. The study selected 12 distinct underlying AudioCaps sources from each of the easy, hard, and zero-shot evaluation annotations. Selection used a fixed hash order and matched the release WAV basename to the published edit interval. The positive interval and filename agree on the manipulation label despite a conflict in the release's description of numeric labels. The downloadable archive supplies the edited audio for these cases. [FakeSound paper](https://arxiv.org/abs/2406.08052) · [Published audio archive](https://huggingface.co/datasets/ZeyuXie/FakeSound) · [Released annotations](https://github.com/FakeSoundData/FakeSound)

| Split | Blind alerted | Blind localized |
| --- | ---: | ---: |
| Easy | 3/12 | 3/12 |
| Hard | 1/12 | 0/12 |
| Zero-shot | 4/12 | 0/12 |
| Total | 8/36 | 3/36 |

The published positives provide an alert sensitivity of 22.2% and edit localization of 8.3% in this subset. At an overlap threshold of 0.50, none of the 36 edit intervals localized. Specificity and precision require genuine controls drawn from the same collection. The ESC-50 controls have a different source distribution.

## Acoustic candidates in airport field recordings

The AeroSonicDB benchmark used 18 aircraft-audible clips and 18 background clips from the publisher’s test split, spanning seven recording sessions per class. Selection used a fixed hash order and distributed examples across sessions, with at most one clip per aircraft and per five-minute site group within each class. For aircraft-audible clips the benchmark analyzed the middle ten seconds of the labeled event. For background clips it analyzed the entire ten-second recording. [AeroSonicDB YPAD-0523](https://doi.org/10.5281/zenodo.10215080)

| Published label | Tonal candidate | Doppler-like candidate |
| --- | ---: | ---: |
| Aircraft audible | 18/18 | 14/18 |
| Background | 1/18 | 0/18 |

The 14/18 Doppler-like candidate rate had a session-cluster bootstrap interval of 47% to 100%. The 36 cases measure how often the source-agnostic detector surfaces candidates under these recording conditions. Aircraft attribution and flight-track matching remain unmeasured in this subset.

## Physical verification on a real flyover

DLR RECORD 139 contains pressure recordings from 231 microphones, with three published trajectory position and velocity anchors for a single Airbus A320 flyover. The benchmark selected the three microphones nearest the array origin before running the analysis. A piecewise Hermite interpolation supplies the intermediate positions needed by the engine. The coordinates are embedded in a fictitious WGS84 frame that preserves the geometry. No position or time outside the published anchors is inferred. The reference sample times were treated as source times because their differences agree more closely with the published position and velocity data under that interpretation. [DLR RECORD 139](https://doi.org/10.5281/zenodo.20494053)

Each microphone was analyzed over the full seven seconds and over the 2.57–4.95 s arrival window supported by the trajectory anchors. The supported window was also evaluated with the recording clock shifted by +0.75 s. The full recordings produced **zero compatible flight shapes**. Two microphones yielded insufficient candidate evidence or overlap. The best assessable comparison on the third had 96.9% coverage and a 10.84 Hz trajectory RMSE, which the engine reported as a shape mismatch. All three cropped analyses lacked a usable comparison, including their shifted-clock controls. The three microphones are repeated observations of one flight. These data give a real failure case without establishing a population recall or clock sensitivity rate.

## Reproduction and outputs

The corpus files remain in the ignored local `.benchmark-data` directory. This research run used the publisher licenses. ESC-50 and AeroSonicDB have non-commercial terms. DLR RECORD 139 is CC BY 4.0. The FakeSound release on Hugging Face lists Apache 2.0. The benchmark exports contain measurements and hashes. Corpus audio is kept in the local cache.

```powershell
./.venv/Scripts/python.exe -m pip install -r requirements-benchmark.txt
./.venv/Scripts/python.exe -m benchmark.download esc50 dlr
./.venv/Scripts/python.exe -m benchmark.fakesound --fetch
./.venv/Scripts/python.exe -m benchmark.aerosonic --fetch
./.venv/Scripts/python.exe -m benchmark.esc50
./.venv/Scripts/python.exe -m benchmark.dlr
```

FakeSound and AeroSonicDB can also be rerun offline from the cache by omitting `--fetch`. The scripts write per-case and aggregate JSON to `results/milestone-5`, along with the ESC-50 alert-rate plot and annotated DLR plots. ESC-50 and FakeSound use pinned releases. Zenodo file and archive-member integrity checks are applied during download. The report retains versions of the engine, numeric libraries, FFmpeg, and the analysis settings.

## Conclusions and remaining coverage

DopplerTrace is useful for reviewing controlled duplicates and reference-assisted edits in this pilot. Blind detection of externally generated environmental edits was weak, and the DLR run demonstrated that a genuine flyover can fail the current narrowband matcher. Deployment-grade measurements still require more independently synchronized flyovers with alternative tracks, independently clocked non-aircraft events, and authentic and manipulated audio–video pairs with known provenance. Those would measure association and cross-modal accuracy beyond the signals tested here.
