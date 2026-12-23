set -e
for m in zp_adahessian zp_sophia zp_shampoo zp_soap; do
  for ds in mushrooms rcv1; do
    echo "== $m $ds default"; python3 adam/bench/run.py one --dataset $ds --method $m --cfg default --seed 0 --passes 3 2>&1 | tail -2
  done
done
