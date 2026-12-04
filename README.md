# Advanced Artificial Intelligence Practicals (`Aova`)

A complete, production-structured collection of **10 Advanced Artificial Intelligence practicals** (M.Sc. IT Semester 3 — Artificial Intelligence / Advanced AI), containing:

1. **Named Standalone Practicals (`01_`–`10_`)** — clean topic-based folders with bundled datasets/images, Aim docstrings, and verified outputs.
2. **AAI Full Source Code (`AAI_source_code Actual Source Code/`)** — the 10 full practical source scripts (`practical_01`–`practical_10`).
3. **AAI Shorter Demonstrations (`AAI_source_code Running Shorter/`)** — quick/minimal demonstration versions organized into `P01`–`P10` folders with sample assets.
4. **Reference PDFs** — [AAI_Practical_Programs_and_Code.pdf](./AAI_Practical_Programs_and_Code.pdf) and [AAI_Practical_Revision_Guide.pdf](./AAI_Practical_Revision_Guide.pdf).

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformers-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/Transformers-NLP%20%26%20Chatbots-FFD21E?logo=huggingface&logoColor=black)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF?logo=yolo&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipelines-F7931E?logo=scikitlearn&logoColor=white)

---

## Table of Contents

- [Reference PDFs](#reference-pdfs)
- [One-Time Installation (All Practicals & Dependencies)](#one-time-installation-all-practicals--dependencies)
- [All Libraries Used](#all-libraries-used)
- [1. Named Standalone Practicals (`01_`–`10_`)](#1-named-standalone-practicals-0110)
- [Verified Outputs (Standalone Practicals)](#verified-outputs-standalone-practicals)
- [2. AAI Full Practical Scripts (`AAI_source_code Actual Source Code`)](#2-aai-full-practical-scripts-aai_source_code-actual-source-code)
- [3. AAI Shorter Demonstrations (`AAI_source_code Running Shorter`)](#3-aai-shorter-demonstrations-aai_source_code-running-shorter)
- [Repository Structure](#repository-structure)
- [Project & Runtime Notes](#project--runtime-notes)

---

## Reference PDFs

| Document | Description | Link |
|---|---|---|
| Practical Programs & Code | Full practical programs, aim, and source code reference | [AAI_Practical_Programs_and_Code.pdf](./AAI_Practical_Programs_and_Code.pdf) |
| Practical Revision Guide | Concise viva & exam revision guide for all 10 practicals | [AAI_Practical_Revision_Guide.pdf](./AAI_Practical_Revision_Guide.pdf) |

---

## One-Time Installation (All Practicals & Dependencies)

Python 3.10 or 3.11 is recommended for compatibility with TensorFlow and PyTorch. Install every dependency required for all practicals (standalone, full, and shorter demos) in a single setup.

### Option A: Complete Setup via `requirements.txt` (Recommended)

**Windows (PowerShell):**
```powershell
git clone https://github.com/Office-boy-official/Aova.git
cd Aova
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(If `py -3.10` is unavailable, run `python -m venv .venv`.)*

**macOS / Linux:**
```bash
git clone https://github.com/Office-boy-official/Aova.git
cd Aova
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: Direct Copy-Paste (Install All Libraries at Once)

```bash
pip install numpy pandas matplotlib scikit-learn scikit-optimize tensorflow torch transformers textblob ultralytics opencv-python
```

**Or copy-paste individually:**

```bash
pip install numpy
pip install pandas
pip install matplotlib
pip install scikit-learn
pip install scikit-optimize
pip install tensorflow
pip install torch
pip install transformers
pip install textblob
pip install ultralytics
pip install opencv-python
```

---

## All Libraries Used

| Library | Purpose | Used In Practicals |
|---|---|---|
| `numpy` | Numerical arrays, Q-table updates, and sequence reshaping | 06, 08, 09 (plus shorter 01) |
| `pandas` | CSV loading, pivot matrices, and DataFrame manipulation | 04, 08, 09 |
| `matplotlib` | Plotting true vs. predicted time series forecasts | 08 |
| `scikit-learn` | Cosine similarity, scalers, `ColumnTransformer`, `Pipeline`, `GridSearchCV`, Random Forest | 04, 08, 09, 10 |
| `scikit-optimize` | Bayesian hyperparameter optimization (`BayesSearchCV`) | 10 |
| `tensorflow` | Keras `SimpleRNN`, MobileNet transfer learning, and LSTM forecasting | 01, 07, 08 |
| `torch` | PyTorch backend for Hugging Face Transformer pipelines | 02, 03 |
| `transformers` | Pre-trained sentiment analysis and DialoGPT chatbot pipelines | 02, 03 |
| `textblob` | Lightweight polarity sentiment analysis (shorter P02 demo) | Shorter P02 |
| `ultralytics` | YOLOv8 object detection (`yolov8n.pt`) | 05 |
| `opencv-python` | Annotated image saving and interactive OpenCV display window | 05 |

---

## 1. Named Standalone Practicals (`01_`–`10_`)

Every practical lives in its own topic folder and is named after what it implements. Each script begins with its **Aim** docstring, contains zero code comments, and runs standalone from the repository root.

| # | Practical Name | Category | Libraries | Aim | Run Command |
|---|---|---|---|---|---|
| 01 | [RNN IMDb Sentiment](./01_RNN_IMDb_Sentiment) | Deep Learning (RNN) | `tensorflow` | Implementing advanced deep learning algorithms such as CNNs or RNNs using Python libraries like TensorFlow or PyTorch. | `python 01_RNN_IMDb_Sentiment/rnn_imdb_sentiment.py` |
| 02 | [NLP Sentiment Analysis](./02_NLP_Sentiment_Analysis) | Natural Language Processing | `transformers`, `torch` | Building a natural language processing (NLP) model for sentiment analysis or text classification. | `python 02_NLP_Sentiment_Analysis/nlp_sentiment_analysis.py` |
| 03 | [Transformer Chatbot](./03_Transformer_Chatbot) | Conversational AI | `transformers`, `torch` | Creating a chatbot using advanced techniques like transformer models. | `python 03_Transformer_Chatbot/transformer_chatbot.py` |
| 04 | [Collaborative Filtering Recommender](./04_Collaborative_Filtering_Recommender) | Recommender Systems | `pandas`, `scikit-learn` | Developing a recommendation system using collaborative filtering or deep learning approaches. | `python 04_Collaborative_Filtering_Recommender/movie_recommender.py` |
| 05 | [YOLO Object Detection](./05_YOLO_Object_Detection) | Computer Vision | `ultralytics`, `opencv-python` | Implementing a computer vision project, such as object detection or image segmentation. | `python 05_YOLO_Object_Detection/yolo_object_detection.py` |
| 06 | [Q-Learning GridWorld](./06_Q_Learning_GridWorld) | Reinforcement Learning | `numpy` | Applying reinforcement learning algorithms to solve complex decision-making problems. | `python 06_Q_Learning_GridWorld/q_learning_gridworld.py` |
| 07 | [MobileNet Transfer Learning](./07_Transfer_Learning_MobileNet) | Transfer Learning | `tensorflow` | Utilizing transfer learning to improve model performance on limited datasets. | `python 07_Transfer_Learning_MobileNet/mobilenet_transfer_learning.py` |
| 08 | [LSTM Time Series Forecasting](./08_LSTM_Time_Series_Forecasting) | Time Series Deep Learning | `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `tensorflow` | Building a deep learning model for time series forecasting or anomaly detection. | `python 08_LSTM_Time_Series_Forecasting/lstm_time_series_forecasting.py` |
| 09 | [Titanic ML Pipeline](./09_ML_Pipeline_Titanic) | Automated ML Pipelines | `numpy`, `pandas`, `scikit-learn` | Implementing a machine learning pipeline for automated feature engineering and model selection. | `python 09_ML_Pipeline_Titanic/titanic_pipeline_train.py` then `python 09_ML_Pipeline_Titanic/titanic_pipeline_predict.py` |
| 10 | [Bayesian Hyperparameter Tuning](./10_Bayesian_Hyperparameter_Tuning) | Hyperparameter Optimization | `scikit-learn`, `scikit-optimize` | Using advanced optimization techniques like evolutionary algorithms or Bayesian optimization for hyperparameter tuning. | `python 10_Bayesian_Hyperparameter_Tuning/bayesian_hyperparameter_tuning.py` |

**Quick copy-paste run commands (from repository root):**

```bash
python 01_RNN_IMDb_Sentiment/rnn_imdb_sentiment.py
python 02_NLP_Sentiment_Analysis/nlp_sentiment_analysis.py
python 03_Transformer_Chatbot/transformer_chatbot.py
python 04_Collaborative_Filtering_Recommender/movie_recommender.py
python 05_YOLO_Object_Detection/yolo_object_detection.py
python 06_Q_Learning_GridWorld/q_learning_gridworld.py
python 07_Transfer_Learning_MobileNet/mobilenet_transfer_learning.py
python 08_LSTM_Time_Series_Forecasting/lstm_time_series_forecasting.py
python 09_ML_Pipeline_Titanic/titanic_pipeline_train.py
python 09_ML_Pipeline_Titanic/titanic_pipeline_predict.py
python 10_Bayesian_Hyperparameter_Tuning/bayesian_hyperparameter_tuning.py
```

---

## Verified Outputs (Standalone Practicals)

All standalone practicals (`01_`–`10_`) have been executed and verified end-to-end:

<details>
<summary><strong>01. RNN IMDb Sentiment Classification</strong></summary>

```text
Epoch 5/5 - accuracy: 0.9420 - loss: 0.1631 - val_accuracy: 0.8240 - val_loss: 0.4518
782/782 - accuracy: 0.8260 - loss: 0.4389
Test Loss: 0.4389
Test Accuracy: 0.83
```
</details>

<details>
<summary><strong>02. NLP Sentiment Analysis</strong></summary>

```text
Text: I love this product, it's amazing!
Sentiment: POSITIVE (Confidence: 1.00)

Text: This is the worst service I've ever had.
Sentiment: NEGATIVE (Confidence: 1.00)

Text: I'm so happy with my purchase, highly recommend!
Sentiment: POSITIVE (Confidence: 1.00)

Text: I'm not satisfied at all with this experience.
Sentiment: NEGATIVE (Confidence: 1.00)
```
</details>

<details>
<summary><strong>03. Transformer Chatbot (DialoGPT)</strong></summary>

```text
Chatbot: Hello! I'm here to chat with you. Type 'exit' to end the conversation.
You: Hi
Chatbot: and welcome to the server !
You: exit
Chatbot: Goodbye!
```
</details>

<details>
<summary><strong>04. Collaborative Filtering Movie Recommender</strong></summary>

```text
Available User IDs: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
Enter User ID (default 2): 2
Recommendations for User 2: [2959, 7153, 527, 116797, 1246]
```
</details>

<details>
<summary><strong>05. YOLO Object Detection</strong></summary>

```text
image 1/1 .../05_YOLO_Object_Detection/sample.jpg: 640x480 4 persons, 1 bus, 1 stop sign, 125.7ms
Saved annotated output to: .../05_YOLO_Object_Detection/output_detected.jpg
```
</details>

<details>
<summary><strong>06. Q-Learning GridWorld</strong></summary>

```text
Episode 196: Total Reward = 6
Episode 197: Total Reward = 7
Episode 198: Total Reward = 7
Episode 199: Total Reward = 7
Episode 200: Total Reward = 7

Learned Policy:
[['R' 'R' 'D']
 ['D' 'X' 'D']
 ['R' 'R' 'G']]
```
</details>

<details>
<summary><strong>07. MobileNet Transfer Learning</strong></summary>

```text
125/125 - accuracy: 0.9580 - loss: 0.1363
Test Loss: 0.1363
Test Accuracy: 0.9580
```
</details>

<details>
<summary><strong>08. LSTM Time Series Forecasting</strong></summary>

```text
Test MSE: 0.000672
```
Displays an interactive Matplotlib plot comparing `True` vs. `Predicted` sine wave values.
</details>

<details>
<summary><strong>09. Titanic ML Pipeline (Train & Predict)</strong></summary>

```text
Pipeline Test Accuracy: 0.7877
5-Fold Cross-Validation Accuracy: 0.7867
GridSearchCV Best Score: 0.8033
GridSearchCV Best Parameters: {'trf5__max_depth': 3}
Exported trained pipeline to: .../09_ML_Pipeline_Titanic/pipe.pkl

Raw Prediction: [0]
Interpretation: Did not survive
```
</details>

<details>
<summary><strong>10. Bayesian Hyperparameter Tuning</strong></summary>

```text
Best Parameters: OrderedDict({'max_depth': 20, 'max_features': 0.6369563862688051, 'min_samples_leaf': 1, 'min_samples_split': 0.1295465443028639, 'n_estimators': 10})
Best Cross-Validation Score: 0.9666666666666668
```
</details>

---

## 2. AAI Full Practical Scripts (`AAI_source_code Actual Source Code`)

Folder: [AAI_source_code Actual Source Code](./AAI_source_code%20Actual%20Source%20Code)

Run these scripts from **inside** `AAI_source_code Actual Source Code` so scripts that read input files by relative path can locate them.

### Copy Input Assets First (Required for P04, P05, P09)

The sample data/image files live in `AAI_source_code Running Shorter`. Copy them into `AAI_source_code Actual Source Code` from the repository root:

**Windows (PowerShell):**
```powershell
Copy-Item ".\AAI_source_code Running Shorter\P04\ratings.csv" ".\AAI_source_code Actual Source Code\ratings.csv"
Copy-Item ".\AAI_source_code Running Shorter\P05\bus.jpg" ".\AAI_source_code Actual Source Code\1.jpg"
Copy-Item ".\AAI_source_code Running Shorter\P09\train.csv" ".\AAI_source_code Actual Source Code\train.csv"
```

**macOS / Linux:**
```bash
cp "./AAI_source_code Running Shorter/P04/ratings.csv" "./AAI_source_code Actual Source Code/ratings.csv"
cp "./AAI_source_code Running Shorter/P05/bus.jpg" "./AAI_source_code Actual Source Code/1.jpg"
cp "./AAI_source_code Running Shorter/P09/train.csv" "./AAI_source_code Actual Source Code/train.csv"
```

### Scripts & Run Commands

| Practical | Script | Notes | Run Command (after `cd "AAI_source_code Actual Source Code"`) |
|---|---|---|---|
| P01 | `practical_01_rnn_imdb.py` | Downloads IMDb dataset on first run (`tensorflow`). | `python practical_01_rnn_imdb.py` |
| P02 | `practical_02_sentiment_analysis.py` | DistilBERT sentiment analysis (`transformers`, `torch`). | `python practical_02_sentiment_analysis.py` |
| P03 | `practical_03_chatbot.py` | DialoGPT-medium (~1.5 GB download); type `exit` to quit. | `python practical_03_chatbot.py` |
| P04 | `practical_04_recommendation.py` | Needs `ratings.csv` in same folder; prompts for user ID (1–6). | `python practical_04_recommendation.py` |
| P05 | `practical_05_yolo_object_detection.py` | Needs `1.jpg` in same folder; downloads `yolov8n.pt`. | `python practical_05_yolo_object_detection.py` |
| P06 | `practical_06_q_learning.py` | 3x3 GridWorld Q-learning (`numpy`). | `python practical_06_q_learning.py` |
| P07 | `practical_07_transfer_learning.py` | MobileNet on MNIST subset (`tensorflow`). | `python practical_07_transfer_learning.py` |
| P08 | `practical_08_lstm_time_series.py` | Sine-wave LSTM forecast + Matplotlib plot. | `python practical_08_lstm_time_series.py` |
| P09 (train) | `practical_09_ml_pipeline.py` | Needs `train.csv` in same folder; saves `pipe.pkl`. | `python practical_09_ml_pipeline.py` |
| P09 (predict) | `practical_09_predict.py` | Run after training; loads `pipe.pkl`. | `python practical_09_predict.py` |
| P10 | `practical_10_bayesian_optimization.py` | 50-iteration `BayesSearchCV` on Iris (`scikit-optimize`). | `python practical_10_bayesian_optimization.py` |

**Quick copy-paste commands:**
```bash
cd "AAI_source_code Actual Source Code"
python practical_01_rnn_imdb.py
python practical_02_sentiment_analysis.py
python practical_03_chatbot.py
python practical_04_recommendation.py
python practical_05_yolo_object_detection.py
python practical_06_q_learning.py
python practical_07_transfer_learning.py
python practical_08_lstm_time_series.py
python practical_09_ml_pipeline.py
python practical_09_predict.py
python practical_10_bayesian_optimization.py
```

---

## 3. AAI Shorter Demonstrations (`AAI_source_code Running Shorter`)

Folder: [AAI_source_code Running Shorter](./AAI_source_code%20Running%20Shorter)

Run each script from its own `P01`–`P10` subfolder.

| Folder | Script | How It Differs from Full Version | Run Command (from repository root) |
|---|---|---|---|
| [P01](./AAI_source_code%20Running%20Shorter/P01) | `practical_01_rnn_imdb.py` | Uses a tiny in-code sample instead of IMDb download. | `cd "AAI_source_code Running Shorter/P01" && python practical_01_rnn_imdb.py` |
| [P02](./AAI_source_code%20Running%20Shorter/P02) | `practical_02_sentiment_analysis.py` | Uses `textblob` polarity instead of Transformer. | `cd "AAI_source_code Running Shorter/P02" && python practical_02_sentiment_analysis.py` |
| [P03](./AAI_source_code%20Running%20Shorter/P03) | `practical_03_chatbot.py` | Same DialoGPT-medium interactive chatbot. | `cd "AAI_source_code Running Shorter/P03" && python practical_03_chatbot.py` |
| [P04](./AAI_source_code%20Running%20Shorter/P04) | `practical_04_recommendation.py` | Same script; includes `ratings.csv`. | `cd "AAI_source_code Running Shorter/P04" && python practical_04_recommendation.py` |
| [P05](./AAI_source_code%20Running%20Shorter/P05) | `practical_05_yolo_object_detection.py` | Displays included `bus.jpg` via OpenCV (no YOLO). | `cd "AAI_source_code Running Shorter/P05" && python practical_05_yolo_object_detection.py` |
| [P06](./AAI_source_code%20Running%20Shorter/P06) | `practical_06_q_learning.py` | Same Q-learning GridWorld demonstration. | `cd "AAI_source_code Running Shorter/P06" && python practical_06_q_learning.py` |
| [P07](./AAI_source_code%20Running%20Shorter/P07) | `practical_07_transfer_learning.py` | Builds MobileNet with random weights (no MNIST training). | `cd "AAI_source_code Running Shorter/P07" && python practical_07_transfer_learning.py` |
| [P08](./AAI_source_code%20Running%20Shorter/P08) | `practical_08_lstm_time_series.py` | Same sine-wave LSTM forecasting demonstration. | `cd "AAI_source_code Running Shorter/P08" && python practical_08_lstm_time_series.py` |
| [P09](./AAI_source_code%20Running%20Shorter/P09) | `practical_09_ml_pipeline.py`, `practical_09_predict.py` | Same pipeline & prediction; includes `train.csv`. | `cd "AAI_source_code Running Shorter/P09" && python practical_09_ml_pipeline.py && python practical_09_predict.py` |
| [P10](./AAI_source_code%20Running%20Shorter/P10) | `practical_10_bayesian_optimization.py` | Smaller search (`5` iterations, `2`-fold CV). | `cd "AAI_source_code Running Shorter/P10" && python practical_10_bayesian_optimization.py` |

*(In Windows PowerShell 5.1, replace `&&` with `;`, e.g., `cd "AAI_source_code Running Shorter\P01"; python practical_01_rnn_imdb.py`.)*

---

## Repository Structure

```text
Aova/
├── 01_RNN_IMDb_Sentiment/
│   └── rnn_imdb_sentiment.py
├── 02_NLP_Sentiment_Analysis/
│   └── nlp_sentiment_analysis.py
├── 03_Transformer_Chatbot/
│   └── transformer_chatbot.py
├── 04_Collaborative_Filtering_Recommender/
│   ├── movie_recommender.py
│   └── ratings.csv
├── 05_YOLO_Object_Detection/
│   ├── yolo_object_detection.py
│   └── sample.jpg
├── 06_Q_Learning_GridWorld/
│   └── q_learning_gridworld.py
├── 07_Transfer_Learning_MobileNet/
│   └── mobilenet_transfer_learning.py
├── 08_LSTM_Time_Series_Forecasting/
│   └── lstm_time_series_forecasting.py
├── 09_ML_Pipeline_Titanic/
│   ├── titanic_pipeline_train.py
│   ├── titanic_pipeline_predict.py
│   └── train.csv
├── 10_Bayesian_Hyperparameter_Tuning/
│   └── bayesian_hyperparameter_tuning.py
├── AAI_source_code Actual Source Code/
│   ├── practical_01_rnn_imdb.py
│   ├── practical_02_sentiment_analysis.py
│   ├── practical_03_chatbot.py
│   ├── practical_04_recommendation.py
│   ├── practical_05_yolo_object_detection.py
│   ├── practical_06_q_learning.py
│   ├── practical_07_transfer_learning.py
│   ├── practical_08_lstm_time_series.py
│   ├── practical_09_ml_pipeline.py
│   ├── practical_09_predict.py
│   └── practical_10_bayesian_optimization.py
├── AAI_source_code Running Shorter/
│   ├── P01/practical_01_rnn_imdb.py
│   ├── P02/practical_02_sentiment_analysis.py
│   ├── P03/practical_03_chatbot.py
│   ├── P04/
│   │   ├── practical_04_recommendation.py
│   │   └── ratings.csv
│   ├── P05/
│   │   ├── practical_05_yolo_object_detection.py
│   │   └── bus.jpg
│   ├── P06/practical_06_q_learning.py
│   ├── P07/practical_07_transfer_learning.py
│   ├── P08/practical_08_lstm_time_series.py
│   ├── P09/
│   │   ├── practical_09_ml_pipeline.py
│   │   ├── practical_09_predict.py
│   │   └── train.csv
│   └── P10/practical_10_bayesian_optimization.py
├── AAI_Practical_Programs_and_Code.pdf
├── AAI_Practical_Revision_Guide.pdf
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Project & Runtime Notes

- **Self-Contained Standalone Assets:** In the named folders (`01_`–`10_`), datasets ([ratings.csv](./04_Collaborative_Filtering_Recommender/ratings.csv), [train.csv](./09_ML_Pipeline_Titanic/train.csv)) and the sample image ([sample.jpg](./05_YOLO_Object_Detection/sample.jpg)) are bundled directly inside their folders.
- **Automatic Model Downloads:** `yolov8n.pt` (Practical 05), Keras IMDb/MNIST/MobileNet weights (Practicals 01 & 07), and Hugging Face models (Practicals 02 & 03) download automatically on first run (internet needed the first time).
- **Practical 09 Order:** Always run the training script (`titanic_pipeline_train.py` / `practical_09_ml_pipeline.py`) before the prediction script (`titanic_pipeline_predict.py` / `practical_09_predict.py`) so `pipe.pkl` is generated first.
- **Interactive Windows:** Practical 05 opens an OpenCV window (`cv2.waitKey(0)`) and Practical 08 opens a Matplotlib chart (`plt.show()`). Press any key or close the window to exit cleanly.
- **Windows Path Tip:** Keep the repository in a short path (e.g., `C:\Users\<User>\Aova`) to avoid Windows' 260-character path limit when installing `tensorflow` into `.venv`.
practical 5 (yolo):-- py -3.13 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
