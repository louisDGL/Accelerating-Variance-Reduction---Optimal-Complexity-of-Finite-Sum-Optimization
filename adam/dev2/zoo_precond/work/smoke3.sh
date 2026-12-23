set -e
for ds in mushrooms rcv1; do
  echo "== $ds"; python3 adam/bench/run.py one --dataset $ds --method zp_soapd_visit --cfg '{"lr": 0.032, "decay": 0.35}' --seed 0 --passes 12 2>&1 | tail -2
  python3 adam/bench/run.py one --dataset $ds --method zp_soapd_visit --cfg default --seed 0 --passes 3 2>&1 | tail -1
done
