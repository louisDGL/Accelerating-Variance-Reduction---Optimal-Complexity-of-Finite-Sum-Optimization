import json,os,sys
root=sys.argv[1]
for m in sys.argv[2:]:
    print("==",m)
    for ds in "mushrooms phishing codrna shuttle ijcnn1 protein w8a seismic connect4 sensorless rcv1 realsim mnist news20".split():
        p=f"{root}/adam/results/bench/scaled/main/{ds}/{m}.json"
        if not os.path.exists(p): print(ds,"-"); continue
        j=json.load(open(p))
        for tr in ("tuned","default"):
            t=j.get(tr)
            if not t: continue
            out=[]
            fin=[]
            for r in t.get("runs",[]):
                pts=r.get("points") or r.get("checkpoints")
                h=[q for q in pts if q[2]<=1e-6]
                out.append(round(h[0][0]+h[0][3],3) if h else None)
                fin.append("%.1e"%pts[-1][2])
            print(ds,tr,t.get("selected",t.get("cfg")),out,fin)
