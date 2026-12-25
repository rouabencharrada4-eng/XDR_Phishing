<img src="src/dashboard/assets/tekup_logo.png" width="90" alt="TEK-UP logo">

# Intelligent XDR platform: phishing module

Project 20, TEK-UP. Authors: Roua Ben Charrada, Nour Gabtni, Mohamed Rayen Makki.

This project detects phishing web pages with machine learning and responds in proportion to the risk: it logs the page, alerts the analyst, or puts the domain on a temporary blocklist. An analyst supervises everything from a dashboard and can undo any block.

![Models compared on the test pages](docs/report/results/plots/1_overview.png)

## Results

Measured once the model was final, on 2,311 test pages (868 phishing, 1,443 legitimate) that were not used to train it or to choose its settings.

| Measure | XGBoost (selected) | 95% interval |
|---|---|---|
| Phishing pages caught (recall) | **95.4%** (828 of 868) | 94.0 to 96.7% |
| Legitimate pages wrongly flagged | **7.3%** (105 of 1,443) | 6.0 to 8.6% |
| Precision | 88.7% | 86.7 to 90.7% |
| Accuracy | 93.7% | 92.7 to 94.6% |
| ROC-AUC | 0.987 | 0.984 to 0.991 |
| Time per page, from HTML to score | 125 ms (median) | 95% under 836 ms |

**Why XGBoost?** It has the best ROC-AUC, beats Random Forest in 10 out of 10 cross-validation rounds, scores a page about 15 times faster and takes 2 MB instead of 99 MB. Combining the two models (soft voting or stacking) gives an equivalent result, not a better one, so the simpler model was kept. The full comparison is in [model_comparison_test.csv](docs/report/results/model_comparison_test.csv).

## Are these results real, or luck?

`python -m src.models.validate` tries to break the result in six ways.

| Question | Check | Outcome |
|---|---|---|
| Can it be reproduced? | Retrain from the frozen settings | Identical scores |
| Is it chance? | Train 100 times on shuffled labels | Best shuffled ROC-AUC 0.560, against 0.987 for the real model (p = 0.01) |
| Was the split lucky? | 20 other random splits | Recall 95.1% ± 0.7, false alarms 5.8% ± 1.5, ROC-AUC 0.987 ± 0.002 |
| Does it only recognise the page's size? | Train on page size alone | ROC-AUC 0.782, far below the full model |
| Does it depend on a few clues? | Remove the 10 strongest of 66 | ROC-AUC still 0.980 |
| Does it only recognise pages it has already seen? | Keep look-alike pages on the same side of the split | **Partly**: see below |

![Validation](docs/report/results/plots/8_validation.png)

**The most important caveat.** Phishing pages are often copies of one another, so 878 test pages share a title or an HTML skeleton with a training page. On the 1,433 test pages that do not, recall falls to **86.6%** (200 of 231 phishing pages) and false alarms stay at 7.2%. When whole families of look-alike pages are kept out of training (grouped 5-fold cross-validation), ROC-AUC is **0.974** instead of 0.987, and catching 95% of phishing costs about 14% false alarms instead of 5%. Expect results closer to these on completely new kinds of pages.

## How it works

```
HTML page -> 66 clues -> XGBoost -> risk score 0-100 -> decision engine -> log / alert / block -> dashboard
```

| Situation | Response |
|---|---|
| Score below 15 | Log only |
| Score from 15 to 83 | Alert |
| Score of 83 or more | Block the domain for 24 hours |
| Score of 15 or more, confirmed by Suricata or Wazuh | Block |
| Very small page (under 2,000 characters, or under 60 of visible text) with a high score | Alert only, because the model is less reliable on these |
| Domain on the whitelist | Never blocked |
| Page that cannot be analysed | Alert |

Both limits were chosen on the validation pages: 15 to catch 95% of phishing, 83 to block at most 1% of legitimate pages.

The 66 clues describe how the page is built: forms and password boxes, links that go nowhere, outside sites, amount of text, scripts and so on. 39 come from the dataset; we added 27, which raised validation accuracy from 92.2% to 95.1%. For each page, the dashboard shows the 8 clues that moved the score the most.

## Installation

Python 3.12 is needed. In a terminal opened in this folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running it

Use two terminals, both in this folder with the environment activated. First the API:

```powershell
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Then the dashboard:

```powershell
python -m streamlit run src/dashboard/app.py
```

Open http://127.0.0.1:8501. The API documentation is at http://127.0.0.1:8000/docs.

**Quick demo:** in **Analyse a page**, enter `http://login.example.test`, upload `samples/suspicious_login.html` and click **Analyse**. The page is detected and its domain blocked. Then open **Blocklist** to undo the block. `samples/legitimate_page.html` is only logged. We wrote both pages ourselves; they are harmless.

## API

| Request | Purpose |
|---|---|
| `POST /analyze` | Analyse a page: `{"html": "...", "url": "...", "external_alerts": []}` |
| `POST /analyze/features` | Score clues that were already extracted |
| `GET /events` | Audit log |
| `GET /blocklist`, `DELETE /blocklist/{domain}` | See blocks, undo one |
| `GET`, `POST /whitelist`, `DELETE /whitelist/{domain}` | Manage protected domains |
| `GET /health` | Status and limits in use |

Set the environment variable `XDR_API_KEY` before starting both programs to require a key for changes.

## Security choices

- Pages are read as text. They are never opened, executed or stored, and no URL is visited.
- Analysis runs in a separate process that is stopped after 10 seconds: a malformed 80 KB page could otherwise freeze the detector for more than 40 seconds.
- Both programs only accept connections from the same computer. The dashboard has no login.
- URLs are shown as `hxxp://bad[.]example` so nobody opens one by accident.

## Tests

```powershell
python -m pytest tests -q
```

Tests that need the raw dataset are skipped when it is absent.

## Reproducing the training

The cleaned data, the frozen split and the trained model are included, so most steps run as they are. The original pages are **not** included: they are real phishing pages and weigh 417 MB. Get them from the Canadian Institute for Cybersecurity (CIC) and place `Benign_HTML.zip`, `Malicious_HTML.zip` and `HTML_All_Features.csv` in `data/raw/pages/`. Do not open these pages in a browser.

| Step | Command | Needs raw pages |
|---|---|---|
| Clean the data (19,997 rows to 15,404) | `python -m src.models.clean_dataset` | yes |
| Compute the 27 extra clues | `python -m src.models.html_extra_features` | yes |
| Split 70 / 15 / 15 | `python -m src.models.make_split` | no |
| First models | `python -m src.models.phishing` | no |
| Tune XGBoost, choose the alert limit | `python -m src.models.tune` | no |
| Choose the block limit | `python -m src.decision.engine` | no |
| Autoencoder, Isolation Forest, KMeans | `python -m src.models.unsupervised` | no |
| Voting and stacking | `python -m src.models.ensemble` | no |
| Final test | `python -m src.models.final_eval` | yes |
| Model comparison and plots | `python -m src.models.compare_models` | no |
| Checks against luck and leakage | `python -m src.models.validate` | yes |

The notebook `notebooks/01_supervised/phishing_rf_xgboost.ipynb` walks through the main results.

## Folders

| Folder | Content |
|---|---|
| `src/models` | Clue extraction, training, evaluation, explanations |
| `src/decision` | Decision engine |
| `src/api` | REST API, storage, isolated analysis |
| `src/dashboard` | Streamlit dashboard |
| `tests` | Automated tests |
| `data/processed` | Clean data, split, trained models, limits |
| `docs/report/results` | Tables and plots |
| `samples` | Two example pages |
| `lab` | Docker lab: first containers for the attack scenarios |

## Limits and remaining work

- **Phishing only.** The specification covers six types of attack; the other five are not implemented here.
- **Suricata, Zeek and Wazuh are not connected.** Their alerts can be simulated in the dashboard. A block is an entry in a list; nothing enforces it on the network yet.
- **The page's HTML must be supplied** by another tool, such as a proxy or a mail gateway. The page's own address is not analysed.
- **Small pages are hard:** 47% of legitimate pages under 2,000 characters are wrongly flagged, which is why they are never blocked on the model alone.
- **Careful copies of real sites can pass**, because the model judges how a page is built, not who owns it.
- **One dataset.** Everything was measured on pages from a single source. Pages collected elsewhere, or later, were not tested. Code formatting alone reaches a ROC-AUC of 0.947, so part of the signal may come from how this dataset was collected; without the formatting clues the model still reaches 0.983.
- **The Autoencoder uses scikit-learn** instead of TensorFlow, which could not be installed on our machine. Trained without phishing examples, it catches only 37% of phishing and is not used in the final decision.

## Dataset

Fatemeh Nejati et al., *A Comprehensive Multi-Format Malicious Attachment Dataset for Email Threat Detection*, Canadian Institute for Cybersecurity, University of New Brunswick, 2025. Licence CC BY-NC 4.0: non-commercial use with citation. The files in `data/processed` are derived from it, and `src/models/html_features.py` adapts the authors' extraction notebook.
