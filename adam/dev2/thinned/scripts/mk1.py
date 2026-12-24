import json
LR={"mushrooms":2.0749,"phishing":.5187,"codrna":3.4896,"shuttle":.5187,"ijcnn1":.3084,"protein":.2181,"w8a":.0771,"seismic":.1834,"connect4":.0771,"sensorless":.2181,"rcv1":1.0375,"realsim":.5187,"mnist":.2}
o={"thin_src":"oracle","thin":1.0}; c=dict(o,thin_draw="credit")
V={"0base":{}, "pois-ht-1":dict(o), "pois-none-1":dict(o,thin_w="none"),
"cred-ht-1":c,"cred-none-1":dict(c,thin_w="none"),"cred-ht-1-sqrt":dict(c,thin_pow=.5),
"cred-ht-2":dict(c,thin=2.0),"cred-none-2":dict(c,thin=2.0,thin_w="none"),
"cred-ht-4":dict(c,thin=4.0),"cred-none-4":dict(c,thin=4.0,thin_w="none")}
G={"a":["mushrooms","phishing"],"b":["codrna","ijcnn1"],"c":["rcv1"],"d":["realsim"],"e":["connect4"],"f":["mnist"],"g":["shuttle","protein"],"h":["seismic"],"i":["w8a"],"j":["sensorless"]}
for g,ds in G.items():
    json.dump({"runs":[[d,s,LR[d]*m,l,v,"_th_two"] for d in ds for l,v in V.items() for m in (.5,1,2) for s in (0,1)]},open(f"work/e1{g}.json","w"))
