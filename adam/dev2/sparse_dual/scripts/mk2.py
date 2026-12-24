import json
P="_sd_proto"; J=[]
for d,ls in (("rcv1",(1.4,2,2.8)),("realsim",(.7,1,1.4))):
    for b1 in (0,.9):
        for lr in ls:
            for imp in (.6,.8,1.2):
                J.append([d,P,{"lr":lr,"beta1":b1,"imp":imp}])
    lr=ls[1]
    J+= [[d,P,{"lr":lr,"imp":1,"newton":1}],[d,P,{"lr":lr,"imp":1,"store":"true"}],[d,P,{"lr":lr,"imp":1,"beta2":0}],[d,P,{"lr":lr,"imp":1,"beta2":.99}],[d,P,{"lr":lr,"imp":1,"own":"lam"}],
         [d,P,{"lr":lr,"imp":1,"p":.25}],[d,P,{"lr":lr,"imp":1,"p":.75}]]
    for w in ("half",1.0,"vs"): J.append([d,P,{"lr":lr if w!="vs" else lr/2,"imp":1,"wt":w}])
json.dump({"jobs":J,"seeds":[0,1],"budget":6.5},open("work/j3.json","w"))
