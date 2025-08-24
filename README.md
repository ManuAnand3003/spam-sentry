# 📩 SPAM SENTRY

A robust **spam vs. ham classifier** built with Python, Scikit-learn, and Streamlit. This project classifies SMS or email messages as spam or ham using a dataset of 5,590 labeled messages. Multiple machine learning models are evaluated, and the best-performing model is saved for predictions. The project includes a modular ML pipeline and an interactive web app for real-time classification.

## 🌟 Features
- **Clean ML Pipeline**: Modular code structure for data preprocessing, model training, and evaluation.
- **Handles Imbalanced Data**: Techniques like SMOTE or class weighting to address dataset imbalance.
- **Multiple Models**: Evaluates various algorithms (e.g., Naive Bayes, SVM, Random Forest) with performance metrics.
- **Interactive Web App**: Streamlit-based interface for real-time spam/ham predictions.
- **Professional Workflow**: GitHub repository with CI/CD integration and clear documentation.

## 📋 Prerequisites
- Python 3.8+
- Git
- Virtualenv (recommended for isolated environments)
- Dependencies listed in `requirements.txt`.

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/ManuAnand3003/spam-sentry.git
cd spam-sentry
```

### 2. Set Up a Virtual Environment
Create and activate a virtual environment to manage dependencies:
```bash
python -m venv .venv
# On Windows
.venv\Scripts\activate
# On Linux/Mac
source .venv/bin/activate
```

### 3. Install Dependencies
Install required packages using the provided `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 4. Prepare the Data
Place your dataset (`spam_data.csv`) in the `data/raw/` directory. The dataset should have two columns: `label` (spam/ham) and `message` (text content).

Run the preprocessing script to clean and prepare the data:
```bash
python src/data/prepare_data.py
```
This generates processed data in `data/processed/` for model training.

### 5. Train the Model
Train multiple models and save the best-performing one:
```bash
python src/models/train.py
```
- Output: Trained model saved as `models/spam_model.joblib`.
- Metrics and confusion matrices saved in `reports/`.

### 6. Make Predictions in Console
Test the model with custom inputs via the command line:
```bash
python src/models/predict.py
```

### 7. Launch the Web App
Run the Streamlit app for interactive predictions:
```bash
streamlit run app/streamlit_app.py
```
Access the app at `http://localhost:8501` in your browser.

## 📊 Results
- **Metrics**: Detailed performance metrics (e.g., accuracy, precision, recall, F1-score) in `reports/metrics.json`.
- **Confusion Matrices**: Visualizations for each model in `reports/cm_*.png`.
- **Best Model**: Saved as `models/spam_model.joblib` for deployment.

## 📂 Project Structure
```
spam-sentry/
├── data/
│   ├── raw/                # Raw dataset (e.g., spam_data.csv)
│   └── processed/          # Preprocessed data
├── src/
│   ├── data/               # Data preprocessing scripts
│   └── models/             # Model training and prediction scripts
├── app/                    # Streamlit web app
├── reports/                # Metrics and visualizations
├── models/                 # Saved trained models
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

## 📈 Dataset
The project uses a dataset of 5,590 SMS/email messages labeled as `spam` or `ham`. You can use the provided `spam_data.csv` or replace it with a compatible dataset (e.g., from [Kaggle SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)).

## 🔧 Customization
- **Add New Data**: Place your CSV dataset in `data/raw/` and ensure it has `label` and `message` columns.
- **Model Tuning**: Modify `src/models/train.py` to experiment with different algorithms or hyperparameters.
- **Feature Engineering**: Update `src/data/prepare_data.py` to include additional features (e.g., TF-IDF, word embeddings).

## 🛠️ Troubleshooting
- **Missing Dataset**: Ensure `spam_data.csv` is in `data/raw/` before running `prepare_data.py`.
- **Dependency Issues**: Verify Python version (3.8+) and reinstall dependencies with `pip install -r requirements.txt`.
- **Streamlit Errors**: Check that `streamlit` is installed and run `streamlit run app/streamlit_app.py` from the project root.

## 🤝 Contributing
Contributions are welcome! To contribute:
1. Fork the repository.
2. Create a feature branch (`git checkout -b feature-name`).
3. Commit changes (`git commit -m "Add feature"`).
4. Push to the branch (`git push origin feature-name`).
5. Open a pull request.

## 🙌 Acknowledgments
- Dataset: [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- Tools: Scikit-learn, Streamlit, Python
- Author: [Manu Anand](https://github.com/ManuAnand3003)
