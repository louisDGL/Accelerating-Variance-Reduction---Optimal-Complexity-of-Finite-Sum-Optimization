# CT-Adam on a graphics card, against torch.optim.Adam (third design round, "gpu")

Work in progress; every figure is a development result (opened datasets, design seeds).

First facts (25 December, one seed or median of three seeds, one card with 20 GB, host not reserved):
- the PyTorch version reproduces the counted passes of the numpy version to about 10 %;
- an update of ct costs about 0.7 to 0.9 ms at batch 128 without compilation, an update of torch.optim.Adam (fused) 0.19 ms with a closed-form gradient and 0.34 ms with autograd;
- exact Newton on the card costs 6 to 30 ms per iteration when D <= 1024 and needs 6 to 12 iterations to 1e-6: it is the method to beat there.
