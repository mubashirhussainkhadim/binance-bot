import urllib.request
import json
try:
    req = urllib.request.Request("http://127.0.0.1:9900/api/health")
    with urllib.request.urlopen(req) as response:
        print(response.read().decode())
except Exception as e:
    print("Error:", e)
