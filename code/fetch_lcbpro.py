"""Download LiveCodeBench Pro per-problem verdicts from its public leaderboard backend
(webhook.cp-bench.orzzh.com, undocumented, no key). Fetched 2026-12-04 by a research agent.
Usage: python3 -I code/fetch_lcbpro.py data/external/lcbpro/subs data/external/lcbpro/models.json
(models.json from GET https://webhook.cp-bench.orzzh.com/leaderboard/llm)."""
import json, subprocess, urllib.parse, sys, os
out = sys.argv[1]
rows = json.load(open(sys.argv[2]))
for m in rows:
    if not m.get('ratingEvent'):
        continue
    for dif in ['easy', 'medium', 'hard']:
        fn = os.path.join(out, f"{m['provider']}__{m['name'].replace('/', '_')}__{dif}.json")
        if os.path.exists(fn):
            continue
        q = urllib.parse.urlencode({'model_name': m['name'], 'model_provider': m['provider'], 'difficulty': dif})
        subprocess.run(['curl', '-s', '-m', '60', '-o', fn,
                        'https://webhook.cp-bench.orzzh.com/leaderboard/llm/submissions?' + q])
