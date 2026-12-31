# Eye Disease Prediction System (IDSS)

An AI-powered **Eye / Iris Disease Prediction System** for automated classification of retinal and eye images—targeting **cataract**, **glaucoma**, **diabetic retinopathy**, and **normal** eyes—built with **EfficientNet-B3** in **PyTorch** and **TensorFlow/Keras**, alongside a full **Flask** web application for image upload, user authentication, and prediction history tracking.

> **Research Presentation:** This project is associated with a research paper presentation on AI-powered disease detection at **ICAITSC 2026**.

---

## Tech Stack

- **Language:** Python 3.x
- **Deep Learning:** PyTorch, torchvision, TensorFlow / Keras (EfficientNet-B3)
- **Data Science & Visualization:** NumPy, scikit-learn, Pillow, Matplotlib, Seaborn
- **Web Application:** Flask, Flask-Login, Flask-SQLAlchemy, Flask-WTF, Werkzeug, HTML/CSS
- **Inference Integration:** Roboflow `inference-sdk`, `python-dotenv`, `requests`

---

## Project Structure

```text
eye-disease-prediction-system/
├── training/
│   ├── train_pytorch.py            # PyTorch EfficientNet-B3 training pipeline
│   └── train_tensorflow.py         # TensorFlow/Keras EfficientNet-B3 training pipeline
├── evaluation/
│   ├── evaluate_real_data.py       # Real-world dataset evaluation script (PyTorch)
│   └── model_check.py              # Model architecture & checkpoint verification
├── results/
│   ├── test_results.json           # Recorded test metrics (accuracy, precision, recall, F1)
│   ├── training_history.json       # Epoch-wise training & validation history
│   ├── accuracy_plot.png           # Training accuracy curve
│   ├── validation_accuracy_plot.png # Validation accuracy curve
│   ├── confusion_matrix.png        # Confusion matrix heatmap
│   └── roc_curve.png               # Multi-class ROC curve
├── web_app/
│   ├── app.py                      # Main Flask application & prediction routes
│   ├── models.py                   # SQLAlchemy User & Prediction models
│   ├── requirements.txt            # Web-app-only dependencies
│   ├── run_app.bat                 # Windows launcher script
│   ├── static/css/style.css        # Application stylesheet
│   └── templates/                  # Jinja2 HTML templates (about, admin, base, index, login, result, signup)
├── requirements.txt                # Combined dependencies (ML + Web App)
├── .gitignore
└── README.md
```

---

## Recorded Evaluation Results

From `results/test_results.json`:

| Metric | Score |
| --- | --- |
| **Test Accuracy** | **99.79%** |
| **Precision** | 0.9979 |
| **Recall** | 0.9979 |
| **F1-Score** | 0.9979 |
| **Test Loss** | 0.0066 |

> **Note:** Raw image datasets (`dataset/`, `Eye Disease.v5i.multiclass/`), virtual environments, `.env` secrets, local database files (`instance/`), and large trained model weights (`*.pth`, `*.keras`, `*.h5`, `*.weights.h5`) are intentionally excluded from this repository due to GitHub file size limits and security best practices.

---

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/gowtham8989a/eye-disease-prediction-system.git
   cd eye-disease-prediction-system
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   *(If you only need to run the Flask web app, you can install `web_app/requirements.txt` instead.)*

---

## Usage

### 1. Train the Model
Place your labeled dataset directory locally and update the dataset path inside the script before running:

- **PyTorch (EfficientNet-B3):**
  ```bash
  python training/train_pytorch.py
  ```
- **TensorFlow / Keras (EfficientNet-B3):**
  ```bash
  python training/train_tensorflow.py
  ```

### 2. Evaluate on Real-World Data
```bash
python evaluation/evaluate_real_data.py
python evaluation/model_check.py
```

### 3. Run the Flask Web Application
Create a `.env` file inside `web_app/` with any required configuration keys (e.g., `SECRET_KEY`, API keys), then run:
```bash
cd web_app
python app.py
```
On Windows, you can also launch it using `web_app\run_app.bat`.

---

## License

This project is intended for educational and research purposes.
