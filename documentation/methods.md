# Methods and validation

## Media and calibration

FFmpeg probes the container and decodes a selected audio stream and channel to 16 kHz float PCM. The report records SHA-256 hashes for source bytes and analysis PCM, the selected stream and channel, analysis settings, and software versions. Use the same recording, flight inputs, configuration, and software environment to reproduce a report. Exact receiver details and the absolute recording clock are separate private inputs. Report time coordinates are seconds from the first decoded sample. FFmpeg stream metadata provides a limited timing check for audio–video input. [FFprobe documentation](https://ffmpeg.org/ffprobe.html)

The default STFT uses a periodic Hann window, a 4,096-point FFT, and a 512-sample hop. The resulting window duration is 256 ms, frequency bin spacing is 3.90625 Hz, and time spacing is 32 ms. Analysis uses full windows where possible. Input shorter than a window gets one zero-padded frame. Doubling positive-frequency magnitudes and dividing by the window sum makes a bin-centered sinusoid of peak amplitude 0.25 read about −12.04 dBFS. DC and Nyquist receive no one-sided doubling. Off-bin tones are subject to scalloping, and dBFS references digital full scale. The browser and plotted exports pool time and frequency bins by maximum for display. [Librosa STFT documentation](https://librosa.org/doc/0.11.0/generated/librosa.stft.html)

## Candidates and physical models

The detector looks for prominent local maxima in the 70–4,000 Hz band. It interpolates each peak using neighboring bins in log magnitude and links peaks with drift-gated one-to-one assignment across frames. It reports sustained tracks with at least 70% frame coverage, ranks tracks by prominence and persistence, and records both the total qualifying count and the capped number returned. Tracks have unclassified source attribution and can include multiple harmonics of one event.

For a source moving in a line at speed $v$ past a fixed receiver at closest range $d$, the source range at emission time $t_e$ relative to closest approach is $r(t_e)=\sqrt{d^2 + v^2 t_e^2}$. The listening clock is $t_a=t_e+r(t_e)/c$. A stable emitter at frequency $f_0$ is heard at $f_a=f_0/(1+(dr/dt_e)/c)$. The model inverts this relationship for arrival time. Fit parameters are emitted frequency, speed as a fraction of sound speed, closest-approach arrival time, and the timescale $d/v$.

A descending track must have a large enough edge-to-edge shift before fitting. The robust bounded fit is scored in hertz against the entire ridge. For a Doppler-like label, it must improve over both a stationary and a linear chirp baseline, meet a residual limit, and have observations spanning enough of the modeled transition. The numerical results remain model estimates. A synthesized curve, rotating machinery, or a changing emission frequency can resemble a physical flyby. [SciPy bounded robust fitting](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)

## Historical aircraft comparison

An OpenSky export provides geometric altitude and uses `lastposupdate` for the position timestamp. The importer discards grounded or unusable rows and skips fixes older than 15 s or more than one snapshot second in the future. Repeated identical fixes are counted once. A timestamp with conflicting locations is discarded for an OpenSky export. Input-quality counts and the SHA-256 of the original export are recorded in the report. Raw aircraft identifiers are replaced by report-scoped labels. [OpenSky state vector schema and retention](https://openskynetwork.github.io/opensky-api/trino.html#state-vectors)

The matcher converts WGS84 coordinates to Earth-centered, Earth-fixed Cartesian coordinates and interpolates the receiver-relative trajectory with piecewise cubics. It calculates slant range and radial speed from that interpolated geometry and inverts the arrival-time equation before predicting frequency. A tracking gap over 15 s or an implausible inter-fix speed splits a trajectory. The matcher bounds the interpolated speed below 95% of the configured sound speed to preserve a monotone arrival-time equation. Samples must have a slant range between 1 m and 25 km. A shape comparison requires at least 12 samples and 90% observed ridge coverage.

The fit adjusts one emitted-frequency scale. The receiver and speed of sound stay fixed. A declared clock uncertainty is assessed at five offsets without searching for a best clock. The report separates stable agreement, clock-sensitive agreement, shape mismatch, and insufficient coverage. These labels describe the tested offsets. Agreement at the sampled offsets leaves intermediate offsets untested. Multiple agreeing ridges can be harmonics of one event. A compatible curve can also arise from more than one candidate aircraft. Existing research implementations use related cues for geolocation. [Audio Fly-over Geolocation](https://github.com/AlanBacker/audio-flyover-geolocation) · [Doppler Locate](https://github.com/digitalis-p/doppler-locate)

## Environmental event timing

The detector takes the 65th-percentile STFT level in up to eight frequency bands, measures positive changes over about 64 ms, and uses the median across bands. Candidate peaks must exceed a fixed floor and a median-absolute-deviation threshold. This favors broadband attacks and reduces the influence of isolated moving tones. Times are estimated using the centers of the compared windows. For the default STFT, half the window plus half the comparison lag gives a 160 ms timing allowance. [Librosa spectral-flux reference](https://librosa.org/doc/0.11.0/generated/librosa.onset.onset_strength.html)

The expected arrival window combines the event time uncertainty, the recording clock uncertainty, and detector timing allowance. A window must fall inside the detector's coverage and be at most 3 s wide. Timing agreement requires exactly one onset in the window and no other eligible event window sharing that onset. Competing onsets or shared windows produce an ambiguity. An eligible window with no onset records a missing observation. Onset strength and the time residual are descriptive measurements. A timing match does not establish sound identity, and absence of an onset gives limited evidence about the source.

## Provenance observations

- **Background spectral transition.** This compares stable band-power distributions on the two sides of a time boundary using Jensen–Shannon distance. Its per-band baseline uses the median FFT-bin level to reduce the effect of isolated moving tones. It can flag intentional edits and genuine changes in the acoustic scene.
- **Background level step.** The same scan uses the lower quartile of levels over two windows of about 720 ms on each side. A review indicator requires a median change of at least 9 dB across bands, median band-to-band deviation at most 3 dB, and stable windows on each side. A shared gain or scene change can yield the same pattern. Review intervals cover the adjacent context around the candidate.
- **Audio–video stream offset.** Start differences of at least 0.25 s and end differences of at least 0.5 s are recorded when metadata can support the comparison. Padding, edit lists, encoder delay, and trims can affect these offsets.
- **Insufficient evidence.** A clean result, an unclassified tone, or a missing flight record supplies no positive evidence of authenticity. Confidence is marked uncalibrated. Visual frames, lip motion, microphone device signatures, and analysis of non-tonal environmental source types remain beyond this implementation.

## Repeated audio

The detector compares approximately 1.15-second patches of eight log-band energy traces. It centers each band within the patch before comparing temporal patterns. Activity and variability gates exclude flat patches. A bounded shortlist of separated pairs goes through sample-level waveform comparison at 4 kHz after resampling and mild pre-emphasis. Verification uses normalized cross-correlation in a local search around the candidate position, requires a score of at least 0.86, and rejects similarly strong alternative lags. It approximates the shared interval by extending it in 160 ms chunks at the same lag. The report gives both intervals and the verifying seed's correlation. Loops in music, reused effects, and repeated playback can produce this pattern. The method favors time-preserving duplicates. Pitch-shifted, time-stretched, and fully novel synthesized material can escape it. [SciPy cross-correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate.html) · [SciPy polyphase resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)

## Trusted audio reference

Supply a separately preserved version of the same capture and a nominal time offset. The matcher searches ±64 ms around the nominal offset and requires at least two distinctive, non-overlapping one-second matches with a consistent lag. Insufficient overlap, absent shared anchors, and competing alignments have separate outcomes. A full replacement can leave the compared recordings without anchors, which limits attribution.

After alignment, the matcher measures zero-mean waveform correlation in non-overlapping 0.5 s windows. The low-similarity criterion is a correlation at or below 0.45, or detectable activity in just one version. For strongly correlated windows, the gain-adjusted residual is the unexplained energy fraction after a linear gain fit. Its background threshold is at least 10 dB above the lower quartile of residual levels from strongly shared windows and at least −32 dB relative to the target window's energy. A region is reported after 1.5 s of consecutive windows in either review category. Anchors, window scores, and shared audio near each region are available in JSON. The method assumes a fixed offset and comparable mixes. Codec changes, gain dynamics, and other legitimate processing can affect the measures. The residual shows a difference in the aligned recordings. Attribution to a specific ambient source or synthesis process requires separate evidence.

## Evaluation protocol

Start with deterministic synthetic controls and record the true and estimated frequency, speed, time, curve error, and observations. Tests cover MP3 and AAC, calibration, track recovery, background steps, stream offsets, negative acoustic controls, stale and sparse flight data, clock sensitivity, and competing event windows. Manipulation tests compare a copied/replaced interval, an added background under shared audio, a clean re-encoded reference, and a reference with no shared anchors. A real-world validation should include independent captures, approved tracks and event logs, unedited exported media, audio edits that preserve background continuity, and ordinary scene or gain changes.

The proposed real-world corpus is 250 labeled recordings. Treat the target counts as a collection plan.

| Group | Target |
| --- | ---: |
| Genuine outdoor recordings | 50 |
| Genuine indoor recordings | 50 |
| AI-generated audio | 50 |
| Real audio with manipulated background | 50 |
| Real video with replaced audio | 50 |

Record acquisition and edit provenance, the presence or absence of a tonal trajectory, available independent corroboration, codec and transcode history, and whether assessors agree that evidence is insufficient. Keep originals and all derived variants in the same partition. Split by capture session or source identity before tuning thresholds, and use a held-out partition for evaluation. Include matched context such as genuine exports with legitimate offsets, authentic recordings with no aircraft or other known flyby, and compression-matched manipulated samples. Report candidate recall, false review indicators per minute, sensitivity to clock or altitude errors, abstention rates, and uncertainty intervals with denominators. Detection accuracy and generalization remain unmeasured until that evaluation is run.

### What to provide for the real-world pilot

Start with 10–20 authorized recording sets to check intake and alignment before collecting the full proposed corpus. A set is an original recording and any derivatives of that capture. Use anonymized case and session IDs and keep independently acquired reference data separate from the evidence file.

| Input | What to record for each case |
| --- | --- |
| Untouched originals and benign exports | Original audio or video, paired exports, indoor or outdoor setting, capture device, codec and known trims or gain changes. Include quiet recordings, genuine scene changes, and clips with no aircraft. |
| Known manipulations and generated audio | Edited or synthesized media, its original where applicable, edit type, exact affected intervals in analyzed audio time, what was added or removed, and export settings. Include copy-and-paste, replacement, splices, background overlays, and generator/version when recorded. |
| Independent physical references | Historical flight positions or an independent observer or sensor log. Include recorder time at the first decoded audio sample, clock uncertainty, and the private receiver position and altitude for flight cases. Mark coverage gaps and uncertain references explicitly. |
| Annotation and grouping manifest | Case ID, parent capture ID, session, device, variant, expected events and their uncertainty, known edit intervals, and labels for clean, manipulated, or unknown ground truth. Keep copies, codec variants, and related takes grouped for splitting and uncertainty estimates. |

Use the pilot to verify input quality and estimate how often the methods can return a meaningful result. Before scoring a held-out set, freeze the engine version, thresholds, matching tolerances, and label definitions. Keep related clips in the same partition. Where practical, hold out complete devices, locations, environments, sessions, and synthesis sources to measure how results transfer across those changes. [Grouped evaluation guidance](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)

- **Acoustic candidates and physical corroboration.** Measure event precision and recall using one-to-one matches within a predefined time tolerance, median and tail timing error, false aircraft matches, and abstentions under incomplete flight coverage or uncertain clocks.
- **Manipulation evidence.** Measure clip-level precision and recall for a predeclared review rule, false indicators per minute of clean audio, edit-interval overlap, start and end error, and the fraction of reference comparisons with reliable alignment. Score benign scene and gain changes as controls.
- **Robustness.** Repeat comparisons across codec, bitrate, signal-to-noise ratio, clock offsets, and receiver altitude uncertainty. Report case or session counts, subgroup results, and uncertainty intervals grouped by the original capture. Keep unscorable cases visible as a separate outcome.
