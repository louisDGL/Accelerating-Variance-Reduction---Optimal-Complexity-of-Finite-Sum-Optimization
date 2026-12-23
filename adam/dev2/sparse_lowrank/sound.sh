python3 work/explore_sec.py rcv1 --lam main --budget 15 --seeds 0,1,2 < work/s_rcv1_main.txt
python3 work/explore_sec.py realsim --lam main --budget 15 --seeds 0,1,2 < work/s_realsim_main.txt
python3 work/explore_sec.py mushrooms --lam main --budget 100 --seeds 0,1,2 < work/s_mush_main.txt
python3 work/explore_sec.py phishing --lam main --budget 100 --seeds 0,1,2 < work/s_phis_main.txt
python3 work/explore_sec.py ijcnn1 --lam main --budget 30 --seeds 0,1,2 < work/s_ijcnn_main.txt
python3 work/explore_sec.py mushrooms --lam ill --budget 100 --seeds 0,1,2 < work/s_mush_ill.txt
python3 work/explore_sec.py phishing --lam ill --budget 100 --seeds 0,1,2 < work/s_phis_ill.txt
python3 work/explore_sec.py ijcnn1 --lam ill --budget 30 --seeds 0,1,2 < work/s_ijcnn_ill.txt
