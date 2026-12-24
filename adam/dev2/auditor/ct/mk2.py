import json
H = list(range(100, 200)); px = ["px_codrna3k", "px_connect2k", "px_sensorless2k", "px_shuttle2k", "px_w8a2k"]
J = [[d, "main", 1.0, 128, H, 30, ""] for d in ["mushrooms", "phishing"] + px] + [["w8a", "main", 1.0, 128, H[:40], 30, ""], ["connect4", "main", 1.0, 128, H[:20], 30, ""]]
json.dump(J, open("work/ct/jobs_H.json", "w"))
S = list(range(40, 80))
J = [["w8a", "ill", 1.0, 128, S, 30, ""], ["shuttle", "ill", 1.0, 128, S, 30, ""], ["sensorless", "main", 1.0, 128, S[:8], 30, ""], ["seismic", "main", 1.0, 128, S[:8], 30, ""]] + [[d, "main", 1.0, 128, S[:8], 30, ""] for d in ["rcv1", "realsim", "mnist"]]
json.dump(J, open("work/ct/jobs_I.json", "w"))
