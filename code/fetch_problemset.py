"""Fetch problemset.problems (problem names, used to tell unique from shared Div. 2 problems).
Run: python3 -I code/fetch_problemset.py"""
import json, urllib.request, pathlib
R = pathlib.Path(__file__).resolve().parent.parent
r = json.load(urllib.request.urlopen(urllib.request.Request("https://codeforces.com/api/problemset.problems", headers={"User-Agent": "research/0.1"}), timeout=120))
(R / "data/raw").mkdir(parents=True, exist_ok=True)
json.dump(r["result"], open(R / "data/raw/problemset.json", "w"))
print(len(r["result"]["problems"]), "problems")
