# Advanced Artificial Intelligence Practicals (`Aova`)

A clean, production-structured collection of **10 Advanced Artificial Intelligence practicals** covering Recurrent Neural Networks (RNNs), Transformer-based NLP & Chatbots, Collaborative Filtering Recommendation Systems, YOLOv8 Computer Vision, Q-Learning Reinforcement Learning, MobileNet Transfer Learning, LSTM Time Series Forecasting, Automated ML Pipelines, and Bayesian Hyperparameter Optimization.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformers-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/Transformers-NLP%20%26%20Chatbots-FFD21E?logo=huggingface&logoColor=black)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF?logo=yolo&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipelines-F7931E?logo=scikitlearn&logoColor=white)

---

## Table of Contents

- [One-Time Installation (All Practicals & Dependencies)](#one-time-installation-all-practicals--dependencies)
- [All Libraries Used](#all-libraries-used)
- [Practicals Directory](#practicals-directory)
- [Verified Outputs](#verified-outputs)
- [Repository Structure](#repository-structure)
- [Project Notes](#project-notes)

---

## One-Time Installation (All Practicals & Dependencies)

Install every dependency required for all **10 Advanced AI practicals** in a single setup.

### Option A: Complete Setup via `requirements.txt` (Recommended)

**Windows (PowerShell):**
```powershell
git clone https://github.com/Office-boy-official/Aova.git
cd Aova
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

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
pip install numpy pandas matplotlib scikit-learn scikit-optimize tensorflow torch transformers ultralytics opencv-python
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
pip install ultralytics
pip install opencv-python
```

---

## All Libraries Used

| Library | Purpose | Used In Practicals |
|---|---|---|
| `numpy` | Numerical arrays, Q-table updates, and sequence reshaping | 06, 08, 09 |
| `pandas` | CSV loading, pivot matrices, and DataFrame manipulation | 04, 08, 09 |
| `matplotlib` | Plotting true vs. predicted time series forecasts | 08 |
| `scikit-learn` | Cosine similarity, scalers, ColumnTransformer, Pipeline, GridSearchCV, Random Forest | 04, 08, 09, 10 |
| `scikit-optimize` | Bayesian hyperparameter optimization (`BayesSearchCV`) | 10 |
| `tensorflow` | Keras SimpleRNN, MobileNet transfer learning, and LSTM forecasting | 01, 07, 08 |
| `torch` | PyTorch backend for Hugging Face Transformer pipelines | 02, 03 |
| `transformers` | Pre-trained sentiment analysis and DialoGPT chatbot pipelines | 02, 03 |
| `ultralytics` | YOLOv8 object detection (`yolov8n.pt`) | 05 |
| `opencv-python` | Annotated image saving and interactive OpenCV display window | 05 |

---

## Practicals Directory

Every practical lives in its own topic folder and is named after what it implements. Each script begins with its **Aim** docstring, contains zero code comments, and runs standalone.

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

---

## Verified Outputs

All practicals have been executed and verified end-to-end:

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
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Project Notes

- **Self-Contained Assets:** Datasets ([ratings.csv](./04_Collaborative_Filtering_Recommender/ratings.csv), [train.csv](./09_ML_Pipeline_Titanic/train.csv)) and the sample image ([sample.jpg](./05_YOLO_Object_Detection/sample.jpg)) are bundled directly inside their respective folders.
- **Automatic Model Downloads:** `yolov8n.pt` (Practical 05), Keras IMDb/MNIST/MobileNet weights (Practicals 01 & 07), and Hugging Face models (Practicals 02 & 03) download automatically on first execution.
- **Practical 09 Order:** Run `titanic_pipeline_train.py` first to generate `pipe.pkl`, then run `titanic_pipeline_predict.py`.
- **Interactive Windows:** Practical 05 opens an OpenCV window (`cv2.waitKey(0)`) and Practical 08 opens a Matplotlib chart (`plt.show()`). Press any key or close the window to exit cleanly.
- **Windows Path Tip:** Keep the repository in a short path (e.g., `C:\Users\<User>\Aova`) to avoid Windows' 260-character path limit when installing `tensorflow` into `.venv`.
