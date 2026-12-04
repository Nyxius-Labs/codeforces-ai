"""Fetch Codeforces rated contests (Div. 1/2/3/4, Educational, combined), 2021-01 to 2026-11.
For each contest: problems (index, rating, tags) and every solo official contestant's
old/new rating, rank, solved bitstring and best submission time per problem.
Writes data/contests/<id>.json. Skips contests already on disk.
Run: python3 -I code/fetch.py   (about 2 s between calls; public API, no key)"""
import json, time, urllib.request, pathlib
D=pathlib.Path(__file__).resolve().parent.parent/"data/contests"; D.mkdir(parents=True,exist_ok=True)
def api(m):
    for i in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request("https://codeforces.com/api/"+m,headers={"User-Agent":"research/0.1"}),timeout=180) as r:
                j=json.load(r)
            time.sleep(2.1)
            if j["status"]=="OK": return j["result"]
            print("ERR",m,j.get("comment"),flush=True); return None
        except Exception as e:
            print("retry",m,e,flush=True); time.sleep(10)
cl=api("contest.list?gym=false")
t0,t1=1609459200,1798761600  # 2021-01-01 .. 2027-01-01
KEYS=["Div. 1","Div. 2","Div. 3","Div. 4","Educational","Global Round","Good Bye","Hello 20","think-cell Round","Refact.ai Match","Dytechlab Cup"]
keep=[c for c in cl if c["phase"]=="FINISHED" and t0<=c["startTimeSeconds"]<t1 and any(s in c["name"] for s in KEYS) and "Unrated" not in c["name"]]
keep.sort(key=lambda c:c["startTimeSeconds"])
json.dump([{k:c[k] for k in ["id","name","startTimeSeconds","durationSeconds"]} for c in keep],open(D.parent/"contest_list.json","w"))
print(len(keep),"contests",flush=True)
for c in keep:
    f=D/f"{c['id']}.json"
    if f.exists(): continue
    rc=api(f"contest.ratingChanges?contestId={c['id']}")
    if not rc: continue
    st=api(f"contest.standings?contestId={c['id']}")
    if not st: continue
    probs=[{"index":p["index"],"rating":p.get("rating"),"tags":p.get("tags",[])} for p in st["problems"]]
    old={r["handle"]:[r["oldRating"],r["newRating"]] for r in rc}
    rows=[]
    for r in st["rows"]:
        if len(r["party"]["members"])!=1 or r["party"].get("participantType")!="CONTESTANT": continue
        h=r["party"]["members"][0]["handle"]
        if h not in old: continue
        solved="".join("1" if pr["points"]>0 else "0" for pr in r["problemResults"])
        tt=[pr.get("bestSubmissionTimeSeconds") for pr in r["problemResults"]]
        rows.append([h,old[h][0],old[h][1],r["rank"],solved,tt])
    f.write_text(json.dumps({"id":c["id"],"name":c["name"],"start":c["startTimeSeconds"],"dur":c["durationSeconds"],"problems":probs,"rows":rows}))
    print(c["id"],c["name"],len(rows),flush=True)
