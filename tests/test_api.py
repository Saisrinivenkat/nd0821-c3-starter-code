from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

LOW_INCOME = {
    "age": 39,
    "workclass": "State-gov",
    "fnlgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

HIGH_INCOME = {
    "age": 52,
    "workclass": "Self-emp-inc",
    "fnlgt": 209642,
    "education": "Doctorate",
    "education-num": 16,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 45,
    "native-country": "United-States",
}


def test_get_root_returns_welcome_message():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to the census income prediction API."
    }


def test_post_predict_returns_low_income():
    response = client.post("/predict", json=LOW_INCOME)
    assert response.status_code == 200
    assert response.json() == {"prediction": "<=50K"}


def test_post_predict_returns_high_income():
    response = client.post("/predict", json=HIGH_INCOME)
    assert response.status_code == 200
    assert response.json() == {"prediction": ">50K"}
