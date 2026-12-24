set -e
for ds in mushrooms rcv1 shuttle; do
  echo "== $ds"; python3 adam/bench/run.py one --dataset $ds --method zp_soapi_visit --cfg '{"lr": 0.032, "decay": 0.29}' --seed 0 --passes 15 2>&1 | tail -2
done
python3 adam/bench/run.py one --dataset mushrooms --method zp_soapi_visit --cfg default --seed 0 --passes 3 2>&1 | tail -1
