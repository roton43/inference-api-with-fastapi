# Sentiment Analysis API

A production-ready REST API that classifies review texts as **Positive** or **Negative**, built with **FastAPI** and **scikit-learn**.

---

## Project Description

This project wraps a trained **Naive Bayes + TF-IDF** text classification pipeline inside a FastAPI application. Send any message to the `/predict` endpoint and the API returns a prediction (`Positive` or `Negative`) along with a confidence score.

---

## Model Used

| Property        | Detail                                                  |
|-----------------|---------------------------------------------------------|
| **Algorithm**   | Multinomial Naive Bayes (`MultinomialNB`)                |
| **Vectorizer**  | TF-IDF (`TfidfVectorizer`, ngrams, 3000 features)     |
| **Pipeline**    | `sklearn.pipeline.Pipeline` (vectorizer → classifier)   |
| **Saved as**    | `model/pipeline.pkl` (via `joblib`)                     |
| **Task**        | Binary text classification: **Positivepam** vs **Negative**         |
| **Training acc**| 100 % on held-out test set                              |

The entire preprocessing + model chain is bundled in an `sklearn Pipeline` so that raw text can be passed directly to `.predict()` without manual pre-processing steps at inference time.

---

## Project Structure

```
spam-classifier-api/
│
├── main.py            # FastAPI application (3 endpoints)
├── save_model.py      # Trains the model and saves pipeline.pkl
├── test_api.py        # Tests all endpoints using requests
|
├── swagger_ui/
│   └── img1.png   # Showing the swagger ui images
|
├── model/
│   └── pipeline.pkl   # Saved sklearn pipeline (auto-created by save_model.py)
│
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

---

## API Endpoints

| Method | Path       | Description                                      |
|--------|------------|--------------------------------------------------|
| GET    | `/`        | Returns the API name and short description       |
| GET    | `/health`  | Returns server status and model load state       |
| POST   | `/predict` | Accepts a message, returns prediction + confidence |

### POST `/predict` — Request & Response

**Request body (JSON):**
```json
{
  "message": "This product is amazing! I loved it."
}
```

**Response body (JSON):**
```json
{
  "prediction": "Positive",
  "confidence": 0.9793,
  "message": "Prediction successful"
}
```

---

## Setup & Running

### 1. Clone the Repository
```bash
git clone https://github.com/roton43/spam-classifier-api.git
cd spam-classifier-api
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train & Save the Model
```bash
python save_model.py
```
This creates `model/pipeline.pkl`.

### 4. Start the API Server
```bash
fastapi dev main.py
```
The server runs at **https://sentiment-analysis-wc97.onrender.com**

### 5. Explore the Docs
Open **https://sentiment-analysis-wc97.onrender.com/docs** for the interactive Swagger UI.

---

## Testing

With the server running, execute:
```bash
python test_api.py
```

Expected output:
```
-------------------------------------------------------
  TEST 1 – GET /  (API Info)
-------------------------------------------------------
  Status : 200
  Body   : { "name": "Spam Classifier API", ... }
-------------------------------------------------------
  TEST 2 – GET /health  (Health Check)
-------------------------------------------------------
  Status : 200
  Body   : { "status": "ok", "model_loaded": true, ... }
-------------------------------------------------------
  TEST 3 – POST /predict  (Spam examples)
-------------------------------------------------------
  [SPAM]  conf=0.9793  "WINNER!! You have been selected ..."
  [SPAM]  conf=0.9798  "FREE entry! Win FA Cup final tickets ..."
  [SPAM]  conf=0.9871  "Congratulations! You won a brand-new iPhone ..."
-------------------------------------------------------
  TEST 4 – POST /predict  (Ham examples)
-------------------------------------------------------
  [HAM]  conf=0.9907  "Hey, are you free this weekend? ..."
  [HAM]  conf=0.9880  "The meeting has been rescheduled to 3 PM ..."
  [HAM]  conf=0.9761  "Don't forget we have dinner reservations ..."
```

---

## Swagger UI Screenshot

> **Note:** Start the server (`fastapi dev main.py`) and open http://localhost:8000/docs in your browser to see the interactive API documentation similar to the screenshot below.

```
<p align="center">
  <a href="http://localhost:8000/docs">
    <img src="swagger_ui/img1.png" width="800"/>
  </a>
</p>

<p align="center">
  <a href="http://localhost:8000/docs">
    <img src="swagger_ui/img2.png" width="800"/>
  </a>
</p>

<p align="center">
  <a href="http://localhost:8000/docs">
    <img src="swagger_ui/img3.png" width="800"/>
  </a>
</p>

```

---

## Dependencies

| Package         | Purpose                                |
|-----------------|----------------------------------------|
| `fastapi`       | Web framework for the REST API         |
| `uvicorn`       | ASGI server to run FastAPI             |
| `scikit-learn`  | ML pipeline, Naive Bayes, TF-IDF       |
| `joblib`        | Model serialization / deserialization  |
| `pydantic`      | Request / response schema validation   |
| `requests`      | HTTP client used in `test_api.py`      |

---

## Author

**Roton Ahmed** — ML Inference API Project  # inference-api-with-fastapi
