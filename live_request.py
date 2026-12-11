import os
import sys

import requests

SAMPLE = {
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


def predict(base_url: str, record: dict = SAMPLE) -> tuple[int, str | None]:
    """POST a record to `/predict` and return (status_code, prediction)."""
    response = requests.post(
        f"{base_url.rstrip('/')}/predict", json=record, timeout=120
    )
    prediction = response.json().get("prediction") if response.ok else None
    return response.status_code, prediction


def main() -> None:
    base_url = (sys.argv[1] if len(sys.argv) > 1
                else os.environ.get("API_URL"))
    if not base_url:
        sys.exit("Provide the API base URL as an argument or API_URL.")

    status_code, prediction = predict(base_url)
    print(f"Status code: {status_code}")
    print(f"Prediction: {prediction}")


if __name__ == "__main__":
    main()
