"""Send a sample prediction request to the deployed census API.

Usage:
    python live_request.py https://your-app.example.com
    API_URL=https://your-app.example.com python live_request.py
"""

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


def main() -> None:
    base_url = (sys.argv[1] if len(sys.argv) > 1
                else os.environ.get("API_URL"))
    if not base_url:
        sys.exit("Provide the API base URL as an argument or API_URL.")

    response = requests.post(
        f"{base_url.rstrip('/')}/predict", json=SAMPLE, timeout=30
    )
    print(f"Status code: {response.status_code}")
    print(f"Prediction: {response.json().get('prediction')}")


if __name__ == "__main__":
    main()
