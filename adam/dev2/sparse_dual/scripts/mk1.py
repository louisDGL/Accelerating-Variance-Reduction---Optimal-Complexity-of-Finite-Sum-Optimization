import json
J=[]
P="_sd_proto"
for d in ("rcv1","realsim"):
    for lr in ([.5,1,2] if d=="rcv1" else [.25,.5,1]):
        J.append([d,P,{"lr":lr,"trace":True}])
json.dump({"jobs":J+[["mnist",P,{"lr":.2,"trace":True}],["mnist",P,{"lr":.4,"trace":True}],["mushrooms",P,{"lr":2,"trace":True}],["mushrooms",P,{"lr":.5,"trace":True}]],"seeds":[0],"trace":True,"budget":8},open("work/j1.json","w"))
J=[]
for d in ("rcv1","realsim"):
    for b1 in (0,.9):
        for imp in (0,1,2):
            for wt in ("visit",):
                for p in (.5,1):
                    for lr in ([.5,1,2,4] if p==.5 else [.25,.5,1,2]):
                        L=lr if (p==1 or d=="rcv1") else lr/2
                        J.append([d,P,{"lr":L,"beta1":b1,"imp":imp,"wt":wt,"p":p}])
        for imp in (1,1.5,2):
            for pr,p in (("scalar",1),("diag",1)):
              for lr in (.5,1):
                J.append([d,P,{"lr":lr,"beta1":b1,"imp":imp,"wt":"sag","p":p,"prec":pr}])
json.dump({"jobs":J,"seeds":[0,1],"budget":7},open("work/j2.json","w"))
print(len(J))
