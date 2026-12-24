B='"_beta1":0.5,"_imp":"psi","_impc":0.25,"_trav":5,"_theta":true'
python3 work/scr.py --methods sn_tay --inst $1 --lrs $3 --all --out r12_$2.json --set "{$B,\"_tol\":0.3}" --set "{$B,\"_tolmode\":\"rel\",\"_tol\":0.3,\"_e0\":0.1}" --set "{$B,\"_tolmode\":\"rel\",\"_tol\":0.3,\"_e0\":0.4}"
