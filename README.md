# Automated Road Surface Classification from Single-Channel Radar Signals

This project develops and evaluates a machine learning pipeline that classifies the
physical condition of a road surface (dry, wet, snow, ice, or black ice) from radar
sensor data, as part of a Master's thesis in collaboration with finnish compnay, a company
developing automated road condition monitoring technology.

## The problem

Winter road maintenance decisions depend on knowing the current state of the road
surface. Today that assessment is done manually by maintenance personnel — slow,
labour-intensive, and subjective. It has deployed a fleet of single-channel,
60 GHz pulsed coherent radar sensors across road sites, each one continuously
recording a radar reflection from the road surface beneath it. The raw sensing
capability existed, but there was no automated method of turning that signal into a
judgement of the actual surface condition.

The central difficulty: verified, human-confirmed ground truth exists for only **one**
of the deployed sensors. Everything else the sensors have ever recorded is unlabeled.
Any solution has to work well not just on the one sensor it was trained on, but across
physically different sensor units it has never seen labeled data from — a cross-sensor
generalization problem, not just a classification problem.

## What was built

**Models used:**
- Support Vector Machine (SVM)
- Random Forest
- XGBoost
- 1D Convolutional Neural Network (1D CNN)
- CNN-LSTM (convolutional front end + LSTM over five consecutive radar sweeps)

**Methods and techniques used:**
- Feature engineering: 33 hand-designed features per radar envelope (peak shape,
  frequency-domain descriptors, amplitude statistics)
- Per-sensor z-score normalization, computed from each sensor's own data
- Grouped (sensor + day) cross-validation to prevent data leakage
- Class-weighting, oversampling, and data augmentation to handle class imbalance
- Semi-supervised pseudo-labeling (same-sensor, then trust-filtered network-wide)
- A custom cross-sensor reliability diagnostic to detect silent model collapse
- Model stacking (CNN-derived embedding combined with the engineered feature set)
- Self-supervised pretraining (autoencoder on unlabeled data, transferred into a CNN-LSTM)
- An independent, genuinely held-out evaluation split

**Feature engineering.** Each radar reading is a distance–amplitude envelope. A set of
33 engineered features is extracted from it, covering the shape of the reflected signal
peak, its frequency-domain content, and simple statistical descriptors of the envelope —
designed around the physical reasoning that different road surfaces reflect radar energy
differently, and that peak shape, not just raw amplitude, carries information standard
amplitude-only reasoning misses.

**Five classification models**, spanning two different approaches: three classical
machine learning models (SVM, Random Forest, XGBoost) trained on the 33 engineered
features, and two deep-learning architectures (a 1D CNN and a CNN-LSTM) trained
directly on the raw radar envelope.

**Leakage-safe validation.** Every model is validated using a grouped cross-validation
scheme that holds out entire sensor-days at a time, rather than individual readings, to
prevent near-identical readings from the same device and day from appearing in both
the training and test portions of a split.

**Semi-supervised, trust-filtered pseudo-labeling** — the core methodological
contribution. Since only one sensor has real labels, a model trained on that sensor is
used to generate candidate labels for the thousands of unlabeled readings from the
other sensors. Applying this naively exposed a serious, previously undetected failure:
deep-learning models would sometimes silently collapse to predicting a single class for
almost every reading from an unfamiliar sensor, with no outward sign anything was
wrong. A reliability diagnostic was built to detect this automatically, sensor by sensor
and model by model. On top of that, a stricter pseudo-labeling rule was developed:
a candidate label is only accepted if every model already confirmed reliable on that
specific sensor agrees unanimously — a materially stronger bar than trusting any single
model's own confidence score.

**Honest held-out evaluation.** Beyond the cross-validated comparisons, a portion of the
real labeled data is set aside before any other step in the pipeline runs, so that one
final accuracy figure is measured on data the system never touched, directly or
indirectly, during training — a genuinely independent check on real-world performance,
rather than another number computed on data the models have already learned from in
some form.

## What this project found

- A carefully engineered feature set closes most of the accuracy gap between classical
  machine learning and deep learning models that showed up when only a few simple
  radar features were used.
- Models that looked highly accurate on their own training sensor were frequently
  unreliable — effectively guessing — on sensors they had never been trained on, until
  this was explicitly measured and corrected for.
- Trust-filtered, network-wide pseudo-labeling measurably improved cross-sensor
  reliability, though the improvement was real but partial, not uniform across every
  sensor.
- Performance on genuinely held-out data was honestly reported as substantially lower
  than same-sensor validation numbers suggested — a deliberate check against
  overstating what the system has actually demonstrated.

## Where this is headed

The goal is a classification system that company can eventually trust across its full
sensor deployment, not just the one sensor with verified ground truth — built on a
methodology that is explicit about its own uncertainty and limitations rather than one
that only reports its best-looking numbers. Recommended next steps include collecting
additional verified ground truth from more sensors, investigating the specific cases
where retraining made a sensor less reliable rather than more, and re-running the
held-out evaluation with a split that guarantees every target class is represented.

## Repository layout (Not available yet)

- `code/` — the full processing and training pipeline: feature extraction, model
  training, pseudo-label generation, the reliability diagnostic, and prediction services.
- `data/`, `models/`, `results/` — raw data, trained model artifacts, and result metrics
  (not all tracked in version control; see `.gitignore`).
- `thesis/` — the written thesis documenting this work in full academic detail.