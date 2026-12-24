import json
S = list(range(20, 40)); T = S[:10]; E = S[:8]; px = ["px_codrna3k", "px_connect2k", "px_highd", "px_protein2k", "px_sensorless2k", "px_shuttle2k", "px_w8a2k"]
A = [[d, "main", 1.0, 128, S, 30, ""] for d in ["mushrooms", "phishing", "codrna", "ijcnn1", "shuttle"] + [p for p in px if p != "px_highd"]]
B = [[d, "main", 1.0, 128, T, 30, ""] for d in ["protein", "w8a", "connect4"]] + [["px_highd", "main", 1.0, 128, T, 30, ""]]
C = [[d, "ill", 1.0, 128, S if d != "w8a" else T, 30, ""] for d in ["mushrooms", "phishing", "shuttle", "w8a"]]
D = [[d, "main", k, 128, E, 30, ""] for d in ["phishing", "ijcnn1", "px_shuttle2k", "px_protein2k", "mushrooms"] for k in [0.5, 0.7, 0.99, 1.01, 1.5, 2.0]]
F = [[d, "main", 1.0, b, E, 30, ""] for d in ["mushrooms", "codrna", "px_protein2k"] for b in [32, 512]]
G = [["mushrooms", "main", 1.0, 128, E, 30, t] for t in ["", "perm1", "scale0.1", "scale10"]] + [["shuttle", "main", 1.0, 128, E, 30, t] for t in ["", "perm1", "scale0.1", "scale10"]]
for n, j in dict(A=A, BB=B, C=C, D=D + F + G).items(): json.dump(j, open(f"work/ct/jobs_{n}.json", "w"))
