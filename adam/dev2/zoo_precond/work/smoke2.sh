set -e
for ds in mushrooms shuttle protein rcv1; do
  echo "== $ds"; python3 adam/bench/run.py one --dataset $ds --method zp_soapf_visit --cfg '{"lr": 0.032, "q": 0.7}' --seed 0 --passes 12 2>&1 | tail -2
done
