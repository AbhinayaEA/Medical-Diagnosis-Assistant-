import requests

url = "http://localhost:11434/api/generate"

data = {
    "model": "llama3.2:3b",
    "prompt": "What are common symptoms of diabetes? Give a short educational answer.",
    "stream": False
}

response = requests.post(url, json=data)

print("Status:", response.status_code)

result = response.json()

print("\nLLM Response:\n")
print(result["response"])