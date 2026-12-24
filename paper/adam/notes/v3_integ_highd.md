# Integrator highd (24 Dec 2026): the second moment on dense data with many features

Development note; every figure is a development result. "Cost" is passes + matrix passes to a relative gap of 1e-6, batch 128, lam = 1/n
(mnist: 1e-4), read on checkpoints every 1/8 pass unless said. (WORK IN PROGRESS: written as the runs come in.)

## 0. Ready to take

(to be filled)

## 1. The question and the problems

Dense data with d > 4 b = 512 or (K-1) d > 1024 fall to a diagonal second moment in all our methods. Problems used here, all built from
development data (`mkhd.py`, exact Newton references, certificates below 1e-19):

| problem | rows | features | classes | origin | F* / F(0) | training accuracy at the minimizer |
|---|---|---|---|---|---|---|
| px_highd | 20,000 | 2,000 | 5 | synthetic (make_proxies.py) | 0.573 / 1.609 | - |
| hd_seis | 24,000 | 2,000 | 3 | rows of seismic, random cosine features | 0.541 / 1.099 | 0.76 |
| hd_prot | 17,766 | 2,000 | 3 | rows of protein, random cosine features | 0.588 / 1.099 | 0.76 |
| hd_sens5 | 24,000 | 1,224 | 5 | sensorless, classes 0 to 4, standardized features and their products | 0.0050 / 1.609 | 1.00 |
| hd_mnist5 | 24,000 | 2,000 | 5 | mnist digits 0 to 4, pixels and products of neighbouring pixels | 0.0020 / 1.609 | 1.00 |
| mnist | 60,000 | 717 to 784 | 10 | counted dataset | | |
