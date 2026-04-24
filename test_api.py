import requests

BASE_URL = "http://localhost:8000"


print("\n\nTesting GET /")
response = requests.get(f"{BASE_URL}/")
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}")
print()


print("\n\nTesting GET /health")
response = requests.get(f"{BASE_URL}/health")
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}")
print()


print("\n\nTesting POST /predict (Positive)")
response = requests.post(
    f"{BASE_URL}/predict",
    json={"review": "This product is amazing! I loved it."}
)
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}")
print()


print("\n\nTesting POST /predict (Negative)")
response = requests.post(
    f"{BASE_URL}/predict",
    json={"review": "Terrible product, complete waste of money."}
)
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}")
print()


print("\n\nTesting POST /predict (Empty - should fail)")
response = requests.post(
    f"{BASE_URL}/predict",
    json={"review": ""}
)
print(f"Status: {response.status_code}")
if response.status_code == 200:
    print(f"Response: {response.json()}")
else:
    print(f"Error: {response.text}")
print()


print("\n\nDone! Check all responses above.")