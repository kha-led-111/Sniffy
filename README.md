# 🔥 Fire Prediction API

A Machine Learning-based API designed to monitor sensor readings, classify fire-related conditions, and estimate the time remaining until a fire alarm is triggered.

The project uses **FastAPI** to expose trained machine learning models through REST API endpoints.

## 🚀 Project Overview

The Fire Prediction API provides two main prediction capabilities:

1. **Fire Status Classification:** Classifies sensor readings to identify the current fire-related condition.
2. **Time-to-Fire Prediction:** Estimates the remaining time (in seconds) until a fire alarm event is expected to occur.

The API combines these capabilities to provide a unified prediction service.

## 🧠 Machine Learning Models

The project uses two separate machine learning models:

| Model | Task | Output |
|---|---|---|
| Classification Model | Fire status classification | Predicted class |
| Regression Model | Time-to-fire prediction | Estimated remaining time in seconds |

### Sensor Features

The models work with sensor readings that include:

- Temperature [°C]
- Humidity [%]
- TVOC [ppb]
- eCO2 [ppm]
- Raw H2
- Raw Ethanol
- Pressure [hPa]
- PM1.0
- PM2.5
- NC0.5
- NC1.0
- NC2.5

## 🏗️ Project Structure

```text
fire_prediction_api/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── schemas.py
│   │
│   ├── routes/
│   │   ├── __init__.py
│   │   └── prediction.py
│   │
│   └── services/
│       ├── classifier.py
│       └── regressor.py
│
├── models/
│   ├── sniffy_classifier.joblib
│   └── fire_time_regressor.joblib
│
├── requirements.txt
└── README.md
```

## ⚙️ Technologies Used

- Python
- FastAPI
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Uvicorn
- Pydantic

## 📦 Installation

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd fire_prediction_api
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Trained Models

Place the trained model files inside the `models/` directory:

```text
models/
├── sniffy_classifier.joblib
└── fire_time_regressor.joblib
```

Make sure both files are available before starting the API.

## ▶️ Running the API

Run the following command from the project root directory:

```bash
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## 📡 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Check API status |
| GET | `/health` | Health check |
| POST | `/api/classify` | Classify fire-related conditions |
| POST | `/api/predict-time` | Estimate time remaining until fire alarm |
| POST | `/api/predict` | Perform both predictions |

## 📖 API Documentation

FastAPI automatically generates interactive API documentation.

After running the application, visit:

**Swagger UI:**
```text
http://127.0.0.1:8000/docs
```

**ReDoc:**
```text
http://127.0.0.1:8000/redoc
```

You can use these interfaces to test the available endpoints and send sensor readings.

## 🔄 Prediction Workflow

```text
Sensor Readings
       |
       v
   FastAPI API
       |
       v
  Input Validation
       |
       v
  Machine Learning Models
       |
       ├───────────────┐
       v               v
 Classification    Regression
       |               |
       v               v
 Fire Status      Time-to-Fire
       |               |
       └───────┬───────┘
               v
        Prediction Response
```

## 🎯 Project Goals

- Build a REST API for machine learning models.
- Classify fire-related sensor conditions.
- Estimate the time remaining until a fire alarm event.
- Integrate multiple ML models into one application.
- Provide a structured and accessible prediction service.

## ⚠️ Disclaimer

This project is developed for educational and experimental purposes. Predictions should not be used as a replacement for certified fire detection systems or professional safety equipment.

## 👨‍💻 Author

**Khalid Gamal**

Machine Learning & AI Enthusiast

