## About the Project

This repository contains the software part of a master's thesis (Khmelnytskyi National University, 2026):
**"A method for assessing the semantic consistency between an image and its text description to detect multimodal inconsistencies"**.

The program checks whether a Ukrainian description matches a photo. The description is assessed in two independent ways:
directly in Ukrainian (path A) and after machine translation into English (path B). Both paths are based on SigLIP 2 with
partially fine-tuned text layers and a small consistency head. A decision module combines their scores into one verdict,
adds a reliability level (high / reduced) and points to the words of the description that contradict the image.

Everything runs locally: after the models are downloaded once, no internet connection is needed.

---

## Functionality

* **Two-path check.** SigLIP 2 scores the Ukrainian text (path A); NLLB-200 translates it into English and a separately
  fine-tuned SigLIP 2 scores the translation (path B).
* **Decision module.** Logistic regression over both scores, with the threshold and the uncertainty zone selected on a
  calibration split.
* **Reliability level.** High when both paths agree, the final score is outside the uncertainty zone and, for a negative
  verdict, the mismatch is confirmed by both paths; otherwise reduced, with the reason shown.
* **Explanations.** Counterfactual replacement of colours, numbers, objects and actions (with Ukrainian morphological
  agreement via pymorphy3); every finding is re-checked by path B.
* **Data generation.** Automatic Ukrainian negatives with controlled mismatches and "translation traps"
  (e.g. *синій / блакитний* → *blue*) built from Multi30K-uk, Flickr30K and Crossmodal-3600.
* **Web application.** Flask app with the check page, a method description and an experiments page.

---

## Project Structure

```
semconsist/            core of the method
  data/                Multi30K-uk, Crossmodal-3600, negatives and translation traps, splits
  models/encoders.py   SigLIP 2 / CLIP wrappers and the consistency head
  translate.py         NLLB-200 translation with a cache
  train.py             fine-tuning of paths A and B
  decision.py          decision module and the uncertainty rule
  reliability.py       verdict and reliability level shown in the web app
  explain.py           search and confirmation of mismatching words
  evaluate.py          metrics, tables and figures
  pipeline.py          ConsistencyChecker: one image–text pair end to end
webapp/                Flask application (templates, static files, demo examples)
scripts/               full experiment, evaluation of explanations and reliability, launchers
tests/                 pytest tests
```

---

## How to Run

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/python scripts/run_all.py --quick     # data, fine-tuning, decision module, evaluation
.venv/bin/python -m webapp.app                  # http://127.0.0.1:5000
.venv/bin/python -m pytest                      # tests
```

Datasets and model weights are not stored in the repository: they are downloaded on the first run
(about 17 GB together with the cached models).

---

## Results (test sets)

| Variant | Multi30K, accuracy | ROC-AUC | Crossmodal-3600, accuracy | ROC-AUC |
|---|---|---|---|---|
| Path A, no fine-tuning | 67.95 % | 0.731 | 75.07 % | 0.821 |
| Path A, fine-tuned | 83.40 % | 0.909 | 85.02 % | 0.921 |
| Path B, fine-tuned | 84.50 % | 0.918 | 85.88 % | 0.925 |
| **Two paths combined** | **85.50 %** | **0.927** | **87.15 %** | **0.937** |

Compared with the best single path, the area under the risk–coverage curve (AURC) is lower by 11.4 % and 23.3 %.
