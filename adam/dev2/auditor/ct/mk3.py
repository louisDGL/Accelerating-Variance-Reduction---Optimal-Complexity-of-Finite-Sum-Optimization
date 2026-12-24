import json
E = list(range(20, 28)); O = ["{}", '{"beta2": 0.0}', '{"beta1": 0.0}', '{"beta1": 0.0, "beta2": 0.0}', '{"beta1": 0.9}', '{"eta": 0.25}', '{"eta": 1.0}', '{"c": 2.5}', '{"c": 10.0}', '{"guard": 0.0}', '{"long": 0.0}', '{"ramp": 0.0}', '{"first": 0.0}', '{"start": 0.0}', '{"prior": 0.0001}', '{"again": 0.0}', '{"tol": 0.0}', '{"pay": 1e9}']
json.dump([[d, "main", 1.0, 128, E, 30, o] for d in ["mushrooms", "phishing", "codrna", "ijcnn1", "shuttle", "px_shuttle2k", "px_w8a2k", "px_connect2k", "px_codrna3k"] for o in O], open("work/ct/jobs_J.json", "w"))
json.dump([[d, "main", 1.0, 128, E, 30, o] for d in ["connect4", "w8a"] for o in O[:4] + O[9:12] + O[15:16]], open("work/ct/jobs_K.json", "w"))
