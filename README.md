# Fetal Health Monitor

AI-powered system to predict fetal health status using machine learning.

---

## Try It Online

**Live App:** [Fetal Health Monitor](https://ml-project-tv4z39m7xp9trmiqkobfjg.streamlit.app)

No installation needed. Click and use!

---

## What It Does

Analyzes 21 medical measurements (CTG data) to classify fetal health into 3 categories:

- **Normal** - Healthy fetus
- **Suspect** - Needs monitoring  
- **Pathologic** - Medical intervention needed

Get instant predictions with confidence scores.

---

## Features

- 📊 Real-time predictions
- 📈 Confidence scores
- 📉 Visual charts
- 💡 Clinical recommendations
- ⚡ Fast and accurate

---

## Quick Start (Local)

### 1. Clone Repository
```bash
git clone https://github.com/AlishbahGhazanfar/ml-project.git
cd ml-project
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run App
```bash
streamlit run streamlit_app.py
```

Open browser: `http://localhost:8501`

---

## How to Use

1. **Home** - Learn about the system
2. **Prediction** - Enter patient data and get results
3. **Analysis** - View dataset and model information
4. **Information** - Learn more details

---

## Data & Model

| Item | Details |
|------|---------|
| **Dataset** | 2,126 medical records |
| **Features** | 21 CTG parameters |
| **Accuracy** | 92.34% |
| **Model** | Logistic Regression |

---

## Files

```
fetal-health-monitor/
├── streamlit_app.py          # Main app
├── model_WITH_VISUALIZATIONS.ipynb  # Training code
├── requirements.txt          # Dependencies
├── rf_best_model.pkl         # Model
├── scaler.pkl               # Scaler
└── feature_names.pkl        # Features
```

---

## Requirements

```
numpy==2.4.4
pandas==3.0.2
scikit-learn==1.8.0
streamlit==1.57.0
joblib==1.5.3
plotly==6.7.0
matplotlib==3.10.9
seaborn==0.13.2
```

---

## Deploy Free

Deploy to Streamlit Cloud (completely free):

1. Push to GitHub
2. Go to [Streamlit Cloud](https://share.streamlit.io)
3. Create new app from your repo
4. Click Deploy

Your app will be live in 5-10 minutes!

---

## Important

⚠️ **Educational Use Only**

This is for learning purposes. NOT a medical device. Always consult healthcare professionals.


---

## License

MIT License - Free to use

---

**Built with Python + Machine Learning + Streamlit**
