# Customer Churn API

![Who is about to leave?](docs/cover.png)

A model that predicts whether a bank customer is about to leave, served through a FastAPI REST API.
It covers the full path from a trained model to a running service: training script, input validation,
tests, Docker image, CI and a small Streamlit demo.

Russian version: [README.ru.md](README.ru.md)

*Portfolio project (Data Science program, Netology).*

## Problem

Banks lose money when customers leave, and winning a customer back costs more than keeping one.
Given a customer's profile (age, country, balance, number of products and so on), the service returns
the probability of churn and a risk level (`low` / `medium` / `high`), so a retention team knows whom to call first.

## Results

Dataset: 10,000 customers, 20.4% churned ([Kaggle Churn Modelling](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling), licence unknown, so the file is not in this repository; see `data/README.md`).
All numbers below come from running `python train.py` on the full dataset
(`random_state=42`, stratified 80/20 split, 5-fold stratified CV on the full data).
CI and the tests use a small synthetic fixture instead, so CI metrics are not comparable to this table.

| Metric | Value |
|---|---|
| ROC-AUC, holdout (2,000 rows) | **0.8729** |
| ROC-AUC, 5-fold CV | **0.8718** +/- 0.0072 |
| Profit per 1,000 customers at the chosen threshold, against the threshold 0.5 | **625 against 485** (+140, 95% CI 85 to 201) |

- **Model:** CatBoost, chosen from six by a rule written down in advance. The gain over the previous HistGradientBoosting is
  small but proven: +0.005 ROC-AUC in repeated CV.
- **Threshold:** the API advises to contact a customer from a churn probability of 0.167, not 0.5. It finds 81% of leaving
  customers instead of 50%, at the price of contacting 37% of the base instead of 12%.
- **The costs are an assumption**, there is no money in the data: catching a leaving customer is worth 5 needless offers, and
  profit is counted in such offers. Set your own: `python train.py --churner-gain 10 --needless-offer 1`.
- **Weak spot:** 56% of leaving customers with two products are missed.

Full comparison, other cost ratios and errors by segment: [evaluation/README.md](evaluation/README.md).

Python 3.12+. Last full run: Python 3.12, scikit-learn 1.10.0, CatBoost 1.2.10, pandas 3.1.2.

## Stack

Python, scikit-learn, CatBoost, pandas, FastAPI, Pydantic, Uvicorn, pytest, Docker, GitHub Actions, Streamlit.

## Architecture

```mermaid
flowchart LR
    CSV[data/churn.csv<br/>downloaded separately] --> T[train.py]
    T --> M[(models/churn_model.joblib<br/>preprocess + classifier)]
    M --> A[app/model.py]
    A --> API[FastAPI app/main.py]
    A --> ST[Streamlit demo]
    A --> CLI[predict.py CLI]
    C[Client] -- JSON --> API
```

Preprocessing is part of the saved pipeline, so the API sends raw fields to the model and there is no
separate preprocessing code that could drift away from training. The model is loaded once on startup;
if the artifact is missing the service still starts, `/health` reports `degraded` and `/predict` returns 503.

## Quickstart

### Local

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

scripts/download_data.sh             # full dataset from Kaggle into data/churn.csv (needs Kaggle CLI + token)
python train.py                      # writes models/churn_model.joblib and models/metrics.json
# no Kaggle account? train on the synthetic fixture: python train.py --data tests/fixtures/churn_sample.csv
uvicorn app.main:app --reload        # http://localhost:8000/docs

pytest -q                            # tests (if no model exists, trains one on data/churn.csv or the fixture)
streamlit run streamlit_app.py       # optional demo UI
python predict.py --csv data/churn.csv --limit 5   # offline predictions (needs the full dataset)
python predict.py --json '{...one customer...}'    # validated with the same schema as the API
```

### Docker

The model is trained while the image is built, so the container is self-contained. If `data/churn.csv` is absent
(for example in CI), it is trained on the synthetic fixture, which is fine for a smoke test but not for real use.
The container runs as a non-root user.

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
# http://localhost:8000/docs
```

The container listens on `$PORT` (default 8000), so the same image works on Render or Railway.
Docker image is built in CI on every push.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Service status, whether the model is loaded, model ROC-AUC |
| POST | `/predict` | One customer |
| POST | `/predict/batch` | 1 to 1000 customers |
| GET | `/docs` | Swagger UI |

Request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"CreditScore":600,"Geography":"Germany","Gender":"Female","Age":58,
       "Tenure":2,"Balance":120000,"NumOfProducts":1,"HasCrCard":1,
       "IsActiveMember":0,"EstimatedSalary":90000}'
```

Response:

```json
{"churn_probability": 0.9559, "churn": true, "contact": true, "risk_level": "high"}
```

A different customer (`CreditScore` 650, France, age 42, two products, active) gets
`{"churn_probability": 0.0853, "churn": false, "contact": false, "risk_level": "low"}`.

Invalid input is rejected with HTTP 422, for example `Age: 5` (allowed range is 18 to 100), `Geography: "Mars"`, a missing field or an unknown extra field.
`contact` tells whether contacting the customer pays off; `churn` is unchanged (probability of at least 0.5).
Risk levels do not depend on that threshold: below 0.30 is `low`, 0.30 to 0.60 is `medium`, 0.60 and above is `high`.

## Repository structure

```
customer-churn-api/
├── app/
│   ├── main.py            # FastAPI app: endpoints, request logging, error handlers
│   ├── model.py           # model loading and inference
│   └── schemas.py         # Pydantic request/response schemas
├── data/
│   ├── README.md          # dataset source, licence, how to download
│   └── .gitkeep           # churn.csv goes here (git-ignored)
├── scripts/
│   ├── download_data.sh   # fetch the dataset from Kaggle
│   └── make_fixture.py    # generate the synthetic test CSV
├── tests/
│   ├── conftest.py        # trains a model if none exists
│   ├── fixtures/          # synthetic 200-row CSV for tests and CI
│   └── test_api.py
├── train.py               # training and holdout metrics
├── economics.py           # costs of errors and the contact threshold
├── evaluation/            # protocol, comparison of models and thresholds, results
├── predict.py             # offline CLI predictions
├── streamlit_app.py       # demo UI
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
└── .github/workflows/ci.yml
```

## Deploying

Any platform that builds a Dockerfile works. On Render: New, Web Service, point it at the repository and
choose Docker. No extra settings are needed because the image reads `$PORT`.

## Limitations and next steps

- The costs behind the threshold are assumed and the same for every customer.
- The model predicts who will leave, not who will stay because of an offer. That needs an experiment and an uplift model.
- No hyperparameter search and no feature engineering.
- No explanations (SHAP) for individual predictions.
- No authentication, rate limiting or request metrics on the API.
- The dataset is public and synthetic-looking; results on real bank data will differ. Its licence is unknown, see `data/README.md`.
- CI trains on a 200-row synthetic fixture, so it checks that the code works, not model quality.

## License

Code: MIT, see [LICENSE](LICENSE). The dataset is not part of this repository and is not covered by it, see `data/README.md`.
