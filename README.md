# Chronic Kidney Disease Prediction
## Ensemble ML + Flask Web Application

### Quick Start
```bash
pip install -r requirements.txt
python train_model.py       # Train model, generate graphs
python app.py               # Start Flask server at http://localhost:5000
```

### Project Structure
```
ckd_project/
├── train_model.py          # ML pipeline (preprocess → train → evaluate → save)
├── app.py                  # Flask backend (routes: / and /predict)
├── model.pkl               # Saved best model + scaler (auto-generated)
├── kidney_disease.csv      # Dataset (place here before training)
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Jinja2 HTML frontend
└── static/
    ├── style.css           # Dark clinical UI stylesheet
    └── graphs/             # Auto-generated comparison graphs
        ├── comparison_bar.png
        ├── confusion_matrices.png
        ├── radar_chart.png
        └── feature_importance.png
```

### Models Trained
- Decision Tree (max_depth=5)
- Random Forest (100 estimators)
- XGBoost (100 estimators)
- AdaBoost (100 estimators)

Best model is auto-selected by F1-Score and saved to model.pkl.

### Dataset
UCI CKD Dataset — 400 records, 24 clinical features.
Download from: https://archive.ics.uci.edu/ml/datasets/Chronic_Kidney_Disease

> **Note**: This system is for academic purposes only. Not for clinical use.
