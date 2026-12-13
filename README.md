[README.md](https://github.com/user-attachments/files/36285763/README.md)
# Credit Card Fraud Detection

An end-to-end machine-learning portfolio project that detects potentially fraudulent credit-card transactions using LightGBM and serves risk scores through FastAPI.

## Dataset

This version uses the ULB Credit Card Fraud Detection dataset hosted on Zenodo:

- Dataset record: https://zenodo.org/records/7395559
- File: `creditcard.csv`
- 284,807 transactions and 31 columns
- Target: `Class` (`1` = fraud, `0` = legitimate)
- Inputs: `Time`, `Amount`, and anonymized PCA features `V1`–`V28`

The dataset is highly imbalanced (492 fraud cases in 284,807 transactions). `Time` is elapsed seconds, not a calendar timestamp. The project sorts by this field and uses a chronological 70% / 15% / 15% train-validation-test split.

Do not commit the raw dataset to GitHub. Follow the dataset provider's terms and attribution requirements.

## Google Colab setup

```python
!git clone YOUR_REPOSITORY_URL
%cd YOUR_REPOSITORY_FOLDER
!pip install -r requirements.txt
```

Download directly into the project's `data` folder:

```python
import os
import requests

os.makedirs("data", exist_ok=True)
url = "https://zenodo.org/records/7395559/files/creditcard.csv?download=1"
response = requests.get(url, stream=True, timeout=60)
response.raise_for_status()
with open("data/creditcard.csv", "wb") as output:
    for chunk in response.iter_content(chunk_size=1024 * 1024):
        if chunk:
            output.write(chunk)
```

Or upload the downloaded file manually into `data/`.

## Train

```bash
python src/train.py --data-file data/creditcard.csv --artifact-dir artifacts --report-dir reports --max-fpr 0.01
```

The training pipeline:

1. Validates the dataset schema and binary target.
2. Sorts by elapsed transaction time and creates chronological splits.
3. Adds a log-transformed amount feature while retaining elapsed `Time` as supplied.
4. Trains LightGBM with class-imbalance weighting and early stopping.
5. Selects a threshold on validation data to maximize recall subject to a false-positive-rate ceiling.
6. Evaluates once on the later, held-out test period.
7. Saves the model bundle, metrics JSON, PR curve, and feature-importance plot.

Primary metrics are average precision (area under the precision-recall curve), ROC-AUC, precision, recall, F1, false-positive rate, and confusion-matrix counts. Do not report metrics until training has actually completed.

## Run the API

From the repository root, after training:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs` for Swagger UI.

Example request (include all 30 raw input fields for a real prediction):

```json
{
  "transaction": {
    "Time": 10000,
    "V1": -1.2,
    "V2": 0.4,
    "V3": 0.2,
    "V4": 0.1,
    "V5": -0.3,
    "V6": 0.2,
    "V7": -0.1,
    "V8": 0.05,
    "V9": 0.2,
    "V10": -0.2,
    "V11": 0.1,
    "V12": -0.1,
    "V13": 0.2,
    "V14": -0.3,
    "V15": 0.1,
    "V16": -0.2,
    "V17": 0.3,
    "V18": -0.1,
    "V19": 0.2,
    "V20": 0.05,
    "V21": -0.1,
    "V22": 0.2,
    "V23": 0.01,
    "V24": -0.2,
    "V25": 0.1,
    "V26": -0.1,
    "V27": 0.02,
    "V28": 0.01,
    "Amount": 125.5
  }
}
```

The API fills omitted fields as missing values, but production-like requests should provide the complete feature vector. This is a demonstration service, not a production payment authorization system.

## Repository hygiene

Keep `data/`, `artifacts/`, and generated reports out of version control. Do not commit raw transaction data or model binaries unless there is a deliberate, documented reason.
