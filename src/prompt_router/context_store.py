import json
import os

CONTEXT_FILE = "data/context_store.json"


def save_context(entry: dict):
    os.makedirs("data", exist_ok=True)

    if os.path.exists(CONTEXT_FILE):
        with open(CONTEXT_FILE, "r") as f:
            data = json.load(f)
    else:
        data = []

    data.append(entry)

    # keep last 5 entries only
    data = data[-5:]

    with open(CONTEXT_FILE, "w") as f:
        json.dump(data, f, indent=2)


def get_latest_context():
    if not os.path.exists(CONTEXT_FILE):
        return None

    with open(CONTEXT_FILE, "r") as f:
        data = json.load(f)

    return data[-1] if data else None