# Lab 9 hypotheses (preregistered)

This file fixes the questions, compared quantities and decision rules before the
corresponding Lab 9 runs. The E1 search section is committed before E1 search.
The `E1_MAIN_FROZEN` section is appended after E1 search and committed before
the three-seed E1 main comparison; it is not edited afterwards. E2 and E3
sections are committed before their runs.

## Fixed protocol

- Data: official RAVDESS Audio-Video speech subset, `01-01-*.mp4`, 24 actors,
  1440 clips, 8 emotions. Audio is decoded from the same AV MP4 as the video
  (not from the independent WAV), so `av_offset_ms = 0` by construction.
- Video: 10 fps preprocessing, 5 fps model input, 224x224 face frames, Haar
  `face_found`; frames with `face_found=false` are skipped, never replaced.
- Audio: 16 kHz mono, `Nmel=64`, `nfft=400`, `nhop=160`, `center=True`,
  log-mel; the audio CNN compresses time by `r=4` (`640` samples per feature).
- Split: project-defined 14/3/2/5 actor split, 840/180/120/300 clips, fixed in
  `实验数据/数据划分/ravdess_actor_split.json`; cal is never read.
- Encoder: profile `lab9_visual_encoder=ssl_lab4`, frozen Lab 4 SimCLR
  checkpoint; `lab9_encoder=vit_small` is retained as a PDF-derived field but
  has no consumer. Features are extracted once and cached.
- Head: one hidden layer. `|theta_m|` counts trainable fusion/head parameters,
  never frozen encoders.
- Test is used only for final numbers. Val selects hyperparameters, lambda and
  early stopping.

## E1 — unimodal, early, late and gated fusion (search, one seed)

Reference: equations (9.5)-(9.8), section 9.1 of the Lab 9 PDF.

Models: video-only, audio-only, early fusion, gated fusion (profile
`lab9_gate=vector`), late fusion with mandatory `lambda=1/2` and with `lambda`
selected on val from `{0, 0.1, ..., 1}`.

Metrics: macro-F1 (primary), accuracy, `|theta_m|`, confusion matrix. Search
uses seed 1. `G = M_AV - max(M_A, M_V)`, `G_int = M_AV - M_late`, and
`G_ctrl = M_AV - max(M+_A, M+_V)`, where the controls are unimodal heads whose
trainable parameter count matches the best-by-val fusion model within 1% (or
the nearest width and the discrepancy are recorded).

Prediction: the best fusion model has `G > 0`; parameter matching will reduce
but not necessarily eliminate the gain. If `G > 0` and `G_ctrl <= 0`, the gain
is attributed to capacity, not to the second modality. If `G_int <= 0`, the
fusion is not better than late fusion. These are the falsification conditions.

After search, `F` is the best fusion strategy by val and `U` is the strongest
parameter-matched control by val. The frozen definitions and the exact
`E1_MAIN_FROZEN` section are written and committed before the three-seed runs.

## E1 main comparison (three seeds)

Reference: equation (9.14), section 9.1 item 4.

`Delta_s = M_F(s) - M_U(s)` for seeds `s = 1, 2, 3`, where the seed controls
head initialization and batch order, not the frozen visual/audio encoders.
`Delta_bar` is the mean and `s_Delta` the sample standard deviation (n-1).

Decision rule (unchanged from the PDF):
- "F and U differ" is established only if all three `Delta_s` have the same
  sign and `|Delta_bar| >= 2*s_Delta`;
- if `Delta_bar > 0`, this is a gain over the control;
- otherwise the result is written as "difference not established".

The three seeds are one split; five test actors are a small sample. No threshold
will be changed to obtain a positive result.

## E2 — missing modality and noise (one seed)

Reference: equations (9.10)-(9.12), section 9.2.

- Train a gated fusion model with modality dropout `p_drop=0.5` from the
  profile; other fusion models come from the E1 search and were trained on
  complete pairs.
- On test compute `M_AV`, `M_AV(-a)`, `M_AV(-v)`, `R_a`, `R_v`, `Rtilde_a`,
  `Rtilde_v` with the zero null vector for every model.
- Compare masking with audio shuffling for the gated model without dropout:
  mean `delta_a(x)` and the fraction of clips whose predicted class changes.
  The shuffle is a derangement (no fixed points); labels are unchanged.
- SNR grid `{30, 20, 10, 0, -5}` dB for both gated models; plot macro-F1 and
  mean gate, mark the no-audio level, and report the largest SNR at which noisy
  audio is worse than missing audio, or state explicitly that no such level
  exists.
- Protocol (b) metrics are not used here; no accuracy/macro-F1/ECE/risk is
  computed for pairs with different labels.

Prediction: missing audio hurts more than missing video if `M_A < M_V` in E1,
but the intervention `R_a` can differ from the between-model difference
`M_AV - M_A`; the two are reported separately. Modality dropout should reduce
the drop when a modality is absent, at some cost on complete data. If it does
not, the negative result is reported.

## E3 — conflicting pairs (one seed)

Reference: equations (9.13), section 9.3.

- At least 200 cross-actor pairs for protocol (a) (same label) and 200 for
  protocol (b) (different labels), sampled with seed 1; the pair list is saved.
- For early, gated and late `lambda=1/2`, report protocol (a) macro-F1 and
  accuracy by `y_i`; protocol (b) `r_v`, `r_a`, `r_0`, `delta_ij`, `conf` and
  mean gate; protocol (c) AUROC of `1-conf` and `delta_a` against 0.5.
- On protocol (b), accuracy, macro-F1, ECE and selective risk are undefined and
  the estimator raises an error; they are never reported as numbers.

Prediction: on protocol (b) the model follows one modality more often than it
says "neither"; `r_v + r_a + r_0 = 1`. A confident wrong answer is not evidence
of poor calibration because the event "correct" is undefined on protocol (b).
If the AUROC of `delta_a` is near 0.5, the replacement effect does not detect
label disagreement; this is reported as a negative result.

## Counterfactual questions

Q1-Q5 are answered after E1-E3 from the saved RUN artifacts. Q2 retrains the
strongest unimodal control with doubled hidden width; Q4 applies one Lab 8 blur
level to test video. No conclusion is changed by these analyses.

## E1_MAIN_FROZEN — definitions fixed after E1 search

This section was written after the E1 search and before any three-seed E1 main
run. It is not edited afterwards.

E1 search result (seed 1, test macro-F1): video 0.1323, audio 0.3981, early
0.4458, gated 0.4670, late (`lambda` from val) 0.3956, late `lambda=1/2`
0.4205. `G=0.06886`, `G_int=0.07135`, `G_ctrl=0.01638`.

Frozen F: gated fusion, vector gate, `hidden_dim=64`, `fusion_dim=64`,
54,024 trainable parameters, best by validation macro-F1 (0.5150).

Frozen U: audio-only head with `hidden_dim=394`, 53,986 trainable parameters,
0.07% below the F parameter count (within the 1% rule); strongest
parameter-matched control by validation macro-F1 (0.5135).

Fixed for both F and U: the same frozen visual/audio features, split, optimizer
(AdamW, lr 1e-3, weight decay 1e-4), 50-epoch budget with early stopping on
val, batch size 64, and architecture. The seed changes only head initialization
and batch order; it does not retrain the visual or audio encoders.

Hypothesis: F has a higher test macro-F1 than U, but the expected difference is
small because audio already carries most of the signal and U has nearly the
same number of trainable parameters. The result falsifies the hypothesis if
`Delta_bar <= 0`, or if the three `Delta_s` do not all have the same sign, or if
`|Delta_bar| < 2*s_Delta`. In those cases the report says "difference not
established" and does not claim a fusion gain over capacity.
