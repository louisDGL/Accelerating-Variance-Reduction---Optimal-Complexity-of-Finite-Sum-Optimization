import subprocess, os
R = os.path.expanduser("~/projetSTATS/adam/dev2/recognized/adam_fair.md")
def sh(c): return subprocess.run(c, shell=True, stdout=subprocess.PIPE, universal_newlines=True).stdout
ALL = "adam_exp_t3,adam_cos_t3,adam_inv_t3,adam_exp_rr,adam_cos_rr,amsgrad_exp"
t = open("work/note_text.md").read()
for k, c in {"T1": "python3 work/table1.py main", "T1ALL": f"python3 work/table1.py main 128 {ALL}", "RR": "python3 work/rr.py main", "ILL": f"python3 work/table1.py ill 128 {ALL}",
             "T2": "python3 work/table2.py work/timing_b128.json", "T2RR": "python3 work/table2.py work/timing_b128_rr.json", "T2B": "python3 work/table2.py work/timing_b1024.json",
             "LONG": "cat adam/results/logs/af-long.log"}.items():
    t = t.replace("{{" + k + "}}", sh(c).strip())
open(R, "w").write(t)
