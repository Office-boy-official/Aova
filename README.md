# M.Sc. IT Semester 3 - Artificial Intelligence (AI) Practicals

Python practical programs for Artificial Intelligence topics. This repository includes a full set of scripts, shorter demonstration versions, sample data and image files, and two practical reference PDFs.

## Repository contents

| Path | Contents |
|---|---|
| `AAI_source_code Actual Source Code/` | Full practical scripts, numbered 1-10 |
| `AAI_source_code Running Shorter/` | Shorter or faster demonstrations, organized into `P01`-`P10` folders |
| `AAI_Practical_Programs_and_Code.pdf` | Practical programs reference |
| `AAI_Practical_Revision_Guide.pdf` | Practical revision reference |

The two code folders are intentionally kept as provided. The shorter versions are not always identical to the full versions; differences are noted below.

## Setup

Python 3.10 or 3.11 is a practical starting point for compatibility with TensorFlow and PyTorch. Use package versions compatible with your Python version and operating system; exact versions are not pinned in this repository.

In PowerShell, from the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If `py -3.10` is unavailable, create the environment with `python -m venv .venv`.

Install only the dependencies needed by the practical you want to run:

| Practical | Python packages |
|---|---|
| P01 | `tensorflow` |
| P02 | `transformers`, `torch` (full version); `textblob` (shorter version) |
| P03 | `transformers`, `torch` |
| P04 | `pandas`, `scikit-learn` |
| P05 | `ultralytics`, `opencv-python` (full version); `opencv-python` (shorter version) |
| P06 | `numpy` |
| P07 | `tensorflow` |
| P08 | `tensorflow`, `numpy`, `pandas`, `scikit-learn`, `matplotlib` |
| P09 | `pandas`, `scikit-learn` 1.2 or newer |
| P10 | `scikit-optimize`, `scikit-learn` |

For example:

```powershell
python -m pip install tensorflow
```

Install the packages for your selected practical, rather than installing every package listed in the table.

## Full practical scripts

Run these scripts from inside `AAI_source_code Actual Source Code`. This matters for practicals that read input files by relative path.

| Practical | Script | Topic | Notes |
|---|---|---|---|
| P01 | `practical_01_rnn_imdb.py` | Simple RNN sentiment classification with IMDb reviews | Downloads the IMDb dataset the first time it runs; needs `tensorflow`. |
| P02 | `practical_02_sentiment_analysis.py` | Transformer-based sentiment analysis with DistilBERT | Downloads the pretrained model the first time; needs `transformers` and `torch`. |
| P03 | `practical_03_chatbot.py` | Interactive DialoGPT-medium chatbot | Downloads a large pretrained model (about 1.5 GB) on first use; needs `transformers` and `torch`. Type `exit` to stop. |
| P04 | `practical_04_recommendation.py` | User-based collaborative-filtering recommendations | Needs `ratings.csv` in the same folder and asks for a user ID. |
| P05 | `practical_05_yolo_object_detection.py` | YOLOv8 object detection | Needs an image named `1.jpg` in the same folder. Downloads `yolov8n.pt` on first use and opens an image window. |
| P06 | `practical_06_q_learning.py` | Q-learning in a 3x3 grid world | Uses an in-code environment; needs `numpy`. |
| P07 | `practical_07_transfer_learning.py` | MobileNet transfer learning on a subset of MNIST | Downloads MNIST and ImageNet weights on first use; needs `tensorflow`. |
| P08 | `practical_08_lstm_time_series.py` | LSTM forecast of a generated sine wave | Generates its own data and displays a plot; needs `tensorflow`, `numpy`, `pandas`, `scikit-learn`, and `matplotlib`. |
| P09 | `practical_09_ml_pipeline.py` | Titanic preprocessing, model selection, and pipeline training | Needs `train.csv` in the same folder. Creates `pipe.pkl`. |
| P09 (prediction) | `practical_09_predict.py` | Predict survival for one passenger using the saved pipeline | Run after the P09 training script; needs the generated `pipe.pkl`. |
| P10 | `practical_10_bayesian_optimization.py` | Bayesian optimization of a random forest | Uses scikit-learn's built-in Iris dataset; the 50-iteration search may take a while. |

### Input files for the full scripts

The sample files are in the shorter-version folders. To use them with the full scripts, copy them into `AAI_source_code Actual Source Code` from the repository root:

```powershell
Copy-Item ".\AAI_source_code Running Shorter\P04\ratings.csv" ".\AAI_source_code Actual Source Code\ratings.csv"
Copy-Item ".\AAI_source_code Running Shorter\P05\bus.jpg" ".\AAI_source_code Actual Source Code\1.jpg"
Copy-Item ".\AAI_source_code Running Shorter\P09\train.csv" ".\AAI_source_code Actual Source Code\train.csv"
```

The supplied ratings sample has user IDs 1-6. For P05, you can use another image instead, provided it is named `1.jpg`.

### Run a full practical

From the repository root, for example:

```powershell
cd ".\AAI_source_code Actual Source Code"
python practical_06_q_learning.py
```

Use the corresponding filename from the table for another practical. For P09, run training before prediction:

```powershell
python practical_09_ml_pipeline.py
python practical_09_predict.py
```

## Shorter demonstrations

Run each script from its own practical folder under `AAI_source_code Running Shorter`.

| Folder | Script | How it differs from the full version |
|---|---|---|
| `P01` | `practical_01_rnn_imdb.py` | Uses a tiny in-code sample instead of downloading and training on IMDb. |
| `P02` | `practical_02_sentiment_analysis.py` | Uses TextBlob polarity instead of a pretrained Transformer. |
| `P03` | `practical_03_chatbot.py` | Same DialoGPT-medium interactive chatbot as the full version; still downloads the model. |
| `P04` | `practical_04_recommendation.py` | Same recommendation script; this folder includes the sample `ratings.csv`. |
| `P05` | `practical_05_yolo_object_detection.py` | Loads and displays the included `bus.jpg` image with OpenCV; it does not run YOLO detection. |
| `P06` | `practical_06_q_learning.py` | Same Q-learning grid-world demonstration. |
| `P07` | `practical_07_transfer_learning.py` | Builds a MobileNet model with random weights; it does not load MNIST or train the full transfer-learning model. |
| `P08` | `practical_08_lstm_time_series.py` | Same sine-wave LSTM forecasting demonstration. |
| `P09` | `practical_09_ml_pipeline.py`, `practical_09_predict.py` | Same pipeline and prediction workflow; this folder includes the sample `train.csv`. |
| `P10` | `practical_10_bayesian_optimization.py` | Runs a smaller search (5 iterations and 2-fold cross-validation) than the full script. |

Example:

```powershell
cd ".\AAI_source_code Running Shorter\P01"
python practical_01_rnn_imdb.py
```

## Internet and runtime notes

- The Transformer, TensorFlow dataset, YOLO, and pretrained-weight practicals may need internet access the first time they run. Later runs may use locally cached downloads.
- Training time depends on the computer and installed framework versions. P03 downloads a particularly large model.
- P05 needs a desktop session for its OpenCV image window. P08 displays a Matplotlib plot.
- The scripts have not been tested as a single pinned environment; install the dependencies for the practical you choose and check that your framework versions support your Python version.
