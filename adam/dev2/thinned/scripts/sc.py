import json,os,sys,statistics as st
P=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for root,m in ((P+"/evaluator","th_log"),(P+"/evaluator","th_log2"),(P+"/thinned","th_log"),(P+"/thinned","th_log2")):
    for d in "mushrooms phishing codrna shuttle ijcnn1 protein w8a seismic connect4 sensorless rcv1 realsim mnist".split():
        f=f"{root}/adam/results/bench/scaled/main/{d}/{m}.json"
        if not os.path.exists(f): continue
        j=json.load(open(f)); o=[]
        for tr in ("tuned","default"):
            t=j.get(tr)
            if not t: continue
            for tg in (1e-6,1e-9):
                v=sorted(next((p[0]+p[3] for p in r["points"] if p[2]<=tg),float("inf")) for r in t["runs"]); o.append(f"{tr} {tg:.0e}: {st.median(v):.4g} [{v[0]:.4g},{v[-1]:.4g}] {sum(x<1e9 for x in v)}/10")
        print(os.path.basename(root),m,d,"lr %.4g"%j["tuned"]["selected"]["lr"],"; ".join(o))
