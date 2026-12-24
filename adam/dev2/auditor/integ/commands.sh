# ---- j1
python3 work/brk.py work/f_small.jsonl 60 10-29 main 'lr.25=f:{"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1,"lr":0.25}' 'lr.2475=f:{"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1,"lr":0.2475}' 'lr.2525=f:{"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1,"lr":0.2525}' -- mushrooms phishing px_codrna3k px_w8a2k px_shuttle2k px_connect2k px_protein2k px_sensorless2k
python3 work/sumup.py work/f_small.jsonl
# ---- j3
python3 work/brk.py work/nim2.jsonl 24 10-19 main 'b1=nim:{"b":1}' 'b8=nim:{"b":8}' -- phishing mushrooms px_codrna3k
python3 work/brk.py work/nim2.jsonl 12 10-14 main 'nim=nim:{}' 'b2=nim:{"b":2}' 'b16=nim:{"b":16}' -- codrna ijcnn1
python3 work/sumup.py work/nim2.jsonl
# ---- j4
O='"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1'
python3 work/brk.py work/f_ill.jsonl 60 10-19 ill "lr.25=f:{$O,\"lr\":0.25}" -- mushrooms phishing px_codrna3k px_w8a2k px_shuttle2k px_connect2k px_protein2k
python3 work/brk.py work/f_abl.jsonl 60 10-19 main "b1=0=f:{$O,\"beta1\":0}" "b2=0=f:{$O,\"beta2\":0}" "b1b2=0=f:{$O,\"beta1\":0,\"beta2\":0}" "nopm=f:{$O,\"pm\":0}" "s0x4=f:{$O,\"s0\":16}" -- mushrooms phishing px_codrna3k px_w8a2k px_shuttle2k px_connect2k px_protein2k
python3 work/sumup.py work/f_ill.jsonl work/f_abl.jsonl
# ---- j5
A='bnim=nim:{} a.14=nim:{"alpha":0.136} a0.1p1=nim:{"alpha0":0.1,"p0":1} a0.1p2=nim:{"alpha0":0.1,"p0":2} sgd1=nim:{"init":"sgd","gam":1} sgd.3=nim:{"init":"sgd","gam":0.3} sgd1a.2p3=nim:{"init":"sgd","gam":1,"alpha0":0.2,"p0":3}'
python3 work/brk.py work/nim3.jsonl 24 10-19 main $A -- w8a px_protein2k px_connect2k
python3 work/brk.py work/nim3.jsonl 10 10-14 main $A -- connect4 protein ijcnn1 seismic
python3 work/brk.py work/nim3.jsonl 20 10-14 main 'b16.a.14=nim:{"b":16,"alpha":0.136}' 'b16sgd1=nim:{"b":16,"init":"sgd","gam":0.3}' 'b16a0.1p1=nim:{"b":16,"alpha0":0.1,"p0":1}' -- w8a
python3 work/sumup.py work/nim3.jsonl
# ---- j6
O='"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1'
python3 work/brk.py work/f_w8a.jsonl 40 10-29 main "lr.25=f:{$O,\"lr\":0.25}" "lr.2475=f:{$O,\"lr\":0.2475}" "lr.2525=f:{$O,\"lr\":0.2525}" "rule10=f:{$O,\"lr\":\"rule10\"}" "rule10b.9=f:{$O,\"lr\":\"rule10\",\"beta1\":0.9}"  "lr.25b.9=f:{$O,\"lr\":0.25,\"beta1\":0.9}" -- w8a
python3 work/brk.py work/f_w8a.jsonl 60 10-19 ill "lr.25=f:{$O,\"lr\":0.25}" "rule10=f:{$O,\"lr\":\"rule10\"}" "lr.25b.9=f:{$O,\"lr\":0.25,\"beta1\":0.9}" -- w8a
python3 work/sumup.py work/f_w8a.jsonl
# ---- j7
O='"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1'; A=""
for b1 in 0 0.5 0.9; do for lr in 0.25 0.08 '"rule10"'; do A="$A b$b1.lr$(echo $lr | tr -d '\"')=f:{$O,\"lr\":$lr,\"beta1\":$b1}"; done; done
python3 work/brk.py work/f_b1.jsonl 20 10-14 main $A "b0b2=0.rule10=f:{$O,\"lr\":\"rule10\",\"beta1\":0,\"beta2\":0}" "b.9b2=0.lr.25=f:{$O,\"lr\":0.25,\"beta1\":0.9,\"beta2\":0}" -- codrna ijcnn1 connect4 w8a
python3 work/sumup.py work/f_b1.jsonl
# ---- j8
O='"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1'
python3 work/brk.py work/f_abl.jsonl 80 10-19 main "lr.5=f:{$O,\"lr\":0.5}" "lr1=f:{$O,\"lr\":1.0}" "lr1b0=f:{$O,\"lr\":1.0,\"beta1\":0,\"beta2\":0}" "lr.5b0=f:{$O,\"lr\":0.5,\"beta1\":0,\"beta2\":0}" "b1.9=f:{$O,\"beta1\":0.9}" "notau=f:{$O,\"tau0\":0}" "noshr=f:{$O,\"shr\":0}" "noimp=f:{$O,\"imp\":0}" -- mushrooms phishing px_codrna3k px_w8a2k px_shuttle2k px_connect2k
python3 work/brk.py work/f_abl.jsonl 80 10-19 main "th1=fmod:_ig4t:{$O,\"th\":1}" "lr.5=f:{$O,\"lr\":0.5}" "lr1=f:{$O,\"lr\":1.0}" "lr.5b0=f:{$O,\"lr\":0.5,\"beta1\":0,\"beta2\":0}" -- px_protein2k
python3 work/brk.py work/f_abl.jsonl 80 10-14 main "th1=fmod:_ig4t:{$O,\"th\":1}" "b1b2=0=f:{$O,\"beta1\":0,\"beta2\":0}" -- px_sensorless2k
python3 work/ratio.py lr.25 work/f_small.jsonl work/f_abl.jsonl
# ---- j11
O='"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1'; S=""
for m in 2000 5000; do for d in mushrooms phishing codrna shuttle ijcnn1 protein w8a seismic connect4; do S="$S sub:$d:$m:777"; done; done
python3 work/brk.py work/sub.jsonl 60 0-7 main "f.25=f:{$O,\"lr\":0.25}" "sd_lean=m:sd_lean:{}" 'nim.a0.1p1=nim:{"alpha0":0.1,"p0":1}' 'nim1=nim:{}' -- $S
python3 work/sumup.py work/sub.jsonl
# ---- j12
O='"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1'
python3 work/brk.py work/many100.jsonl 60 100-199 main "f.25=f:{$O,\"lr\":0.25}" -- mushrooms px_w8a2k px_shuttle2k px_connect2k px_codrna3k phishing
python3 work/sumup.py work/many100.jsonl
# ---- j13
O='"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1'
sed -i 's/if lr == "rule10": lr = min(0.5, 10.0 \* prob.b \/ prob.n)/if isinstance(lr, str): lr = min(0.5, float(lr[4:]) * prob.b \/ prob.n)/' work/brk.py
python3 work/brk.py work/f_rule.jsonl 30 10-14 main "r5=f:{$O,\"lr\":\"rule5\"}" "r10=f:{$O,\"lr\":\"rule10\"}" "r20=f:{$O,\"lr\":\"rule20\"}" "r10th1=fmod:_ig4t:{$O,\"lr\":\"rule10\",\"th\":1}" "r10noimp=f:{$O,\"lr\":\"rule10\",\"imp\":0}" "r10b2.0=f:{$O,\"lr\":\"rule10\",\"beta2\":0}" -- w8a connect4 codrna ijcnn1 seismic phishing mushrooms
python3 work/brk.py work/f_rule.jsonl 30 10-12 main "r10=f:{$O,\"lr\":\"rule10\"}" "r10th1=fmod:_ig4t:{$O,\"lr\":\"rule10\",\"th\":1}" -- shuttle protein
python3 work/brk.py work/f_rule.jsonl 20 10-19 main "r10b.7=f:{$O,\"lr\":\"rule10\",\"beta1\":0.7}" "r10b.8=f:{$O,\"lr\":\"rule10\",\"beta1\":0.8}" "r10b.9=f:{$O,\"lr\":\"rule10\",\"beta1\":0.9}" "r10=f:{$O,\"lr\":\"rule10\"}" -- connect4
python3 work/brk.py work/f_rule.jsonl 20 10-19 main "r10b.7=f:{$O,\"lr\":\"rule10\",\"beta1\":0.7}" "r10b.8=f:{$O,\"lr\":\"rule10\",\"beta1\":0.8}" -- w8a
python3 work/sumup.py work/f_rule.jsonl
# ---- j17
O='"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1'
python3 work/brk.py work/f_ks.jsonl 30 10-17 ill "r10=f:{$O,\"lr\":\"rule10\"}" "r10ks1=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"ks\":1}" "r10ks10=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"ks\":10}" -- w8a
python3 work/brk.py work/f_ks.jsonl 30 10-17 main "r10ks1=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"ks\":1}" "r10ks10=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"ks\":10}" -- w8a connect4
python3 work/sumup.py work/f_ks.jsonl
# ---- j19
O='"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1'
python3 work/brk.py work/f_fix.jsonl 30 10-17 ill "eq1=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"eq\":1}" "one1=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"one\":1}" "one2=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"one\":2}" -- w8a
python3 work/brk.py work/f_fix.jsonl 30 150-155 main "eq1=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"eq\":1}" "one1=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"one\":1}" "one2=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"one\":2}" -- w8a connect4
python3 work/sumup.py work/f_fix.jsonl
# ---- j20
O='"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1'
if [ $3 = base ]; then A="r10=fmod:_ig4s:{$O,\"lr\":\"rule10\"}"; else A="eq1=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"eq\":1}"; fi
python3 work/brk.py work/f_eq_$1.jsonl 30 $2 ill "$A" -- w8a
# ---- j21
O='"fresh":true,"ridge":1,"imp":0.25,"tau0":0.7,"shr":1'
python3 work/brk.py work/f_kr.jsonl 30 20-43 ill "kr1=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"kr\":1}" "kr.2=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"kr\":0.2}" -- w8a
python3 work/brk.py work/f_kr.jsonl 40 10-19 ill "r10=f:{$O,\"lr\":\"rule10\"}" "kr1=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"kr\":1}" "kr.2=fmod:_ig4s:{$O,\"lr\":\"rule10\",\"kr\":0.2}" -- phishing mushrooms seismic px_w8a2k px_connect2k px_codrna3k px_shuttle2k
python3 work/sumup.py work/f_kr.jsonl
