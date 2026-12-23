Table B1: condition number on the gauge subspace of the Hessian at W_ref seen through each metric (href = 1 by definition)
| dataset | eye | adam_sqrt | adam_v | hdiag | cov32 | covfull | kron | h0 | lr32d | lr64d | lr32rho |
|---|---|---|---|---|---|---|---|---|---|---|---|
| protein | 1.1e5 | 1.0e5 | 1.1e7 | 9.9e4 | 4.28e+03 | 2.08e+03 | 1.94e+03 | 2.11e+03 | 7.35e+03 | 6.82e+03 | 4.3e+03 |
| w8a | 3.4e5 | 4.8e5 | 2.2e11 | 3.9e5 | 6.8e4 | 1.0e5 | 4.0e4 | 7.0e4 | 570 | 57.8 | 2.06e+03 |
| sensorless | 5.6e4 | 6.5e4 | 1.3e7 | 8.8e4 | 4.8e4 | 2.1e4 | 1.5e5 | 1.9e4 | 1.6e4 | 3.25e+03 | 2.61e+03 |
| shuttle | 1.7e4 | 1.4e4 | 1.4e4 | 1.6e4 | 6.76e+03 | 6.77e+03 | 1.4e4 | 1.1e4 | 3.85 | 2 | 3.64 |
| seismic | 1.1e5 | 1.6e5 | 3.3e5 | 3.7e5 | 2.9e4 | 2.1e4 | 1.06e+03 | 1.28e+03 | 1.81e+03 | 139 | 1.95e+03 |
| phishing | 2.9e4 | 2.9e4 | 4.3e4 | 2.9e4 | 2.95e+03 | 1.45e+03 | 350 | 800 | 205 | 1.86 | 188 |
| codrna | 2.84e+03 | 2.78e+03 | 2.72e+03 | 2.86e+03 | 143 | 17.8 | 8.09 | 8.08 | 1.05 | 1.05 | 1 |
| ijcnn1 | 47.9 | 43.5 | 41 | 42.1 | 20.6 | 19.5 | 18.1 | 18.1 | 1 | 1 | 1 |
| connect4 | 6.3e5 | 6.5e5 | 6.9e5 | 6.8e5 | 2.5e4 | 1.6e4 | 15.3 | 15.4 | 2.9e4 | 1.9e4 | 2.0e4 |
| mushrooms | 135 | 276 | 7.26e+03 | 158 | 108 | 33.8 | 66.2 | 4.04e+03 | 5.44 | 2.88 | 4.47 |

Table B2: iterations of preconditioned gradient descent at step 1/L on the quadratic model at W_ref, from W = 0, to the relative gap 1e-6 (href: 1)
| dataset | eye | adam_sqrt | adam_v | hdiag | cov32 | covfull | kron | h0 | lr32d | lr64d | lr32rho |
|---|---|---|---|---|---|---|---|---|---|---|---|
| protein | 2.9e5 | 2.8e5 | 3.0e7 | 2.7e5 | 1.1e4 | 3.15e+03 | 4e+03 | 3.25e+03 | 2.0e4 | 1.8e4 | 1.1e4 |
| w8a | 3.1e5 | 1.3e5 | 4.4e10 | 8.0e4 | 2.2e5 | 2.4e5 | 1.9e5 | 3.4e5 | 1.87e+03 | 111 | 1.85e+03 |
| sensorless | 2.2e5 | 2.0e5 | 3.5e7 | 2.3e5 | 1.9e5 | 7.3e4 | 5.7e5 | 7.7e4 | 2.9e4 | 6.28e+03 | 1.0e4 |
| shuttle | 6.5e4 | 5.2e4 | 5.0e4 | 5.8e4 | 2.2e4 | 2.2e4 | 7.8e4 | 3.9e4 | 19 | 6 | 12 |
| seismic | 3.6e4 | 2.3e4 | 2.0e4 | 1.8e4 | 1.1e4 | 1.2e4 | 5.82e+03 | 7.13e+03 | 2.54e+03 | 146 | 623 |
| phishing | 1.8e4 | 8.1e4 | 1.4e5 | 9.2e4 | 2.67e+03 | 1.97e+03 | 1.84e+03 | 4.2e+03 | 721 | 3 | 110 |
| codrna | 1.3e4 | 1.3e4 | 1.2e4 | 1.3e4 | 658 | 100 | 53 | 53 | 2 | 2 | 1 |
| ijcnn1 | 272 | 250 | 239 | 236 | 129 | 123 | 117 | 117 | 2 | 2 | 1 |
| connect4 | 1.75e+03 | 1.7e+03 | 4.0e5 | 2.8e5 | 76 | 70 | 79 | 64 | 1.1e4 | 7.46e+03 | 54 |
| mushrooms | 225 | 1.15e+03 | 3.2e4 | 551 | 167 | 183 | 345 | 2.1e4 | 26 | 12 | 6 |

Table D1: per-sample curvature bounds L_i of the data term in the metric at W_ref: max/median and mean/median
| dataset | eye max/med | adam_sqrt max/med | covfull max/med | h0 max/med | href max/med | eye mean/med | adam_sqrt mean/med | covfull mean/med | h0 mean/med | href mean/med |
|---|---|---|---|---|---|---|---|---|---|---|
| protein | 3.76 | 11.3 | 4.12 | 18.6 | 12.7 | 1.06 | 1.07 | 1.08 | 1.08 | 1.09 |
| w8a | 1.3e7 | 2.7e7 | 5.4e6 | 5.5e6 | 2.8e5 | 2.1e4 | 4.96e+03 | 1.3e4 | 9.31e+03 | 1.45e+03 |
| sensorless | 3.7e+03 | 4.88e+03 | 5.7e+03 | 6.29e+03 | 664 | 2.2 | 2.05 | 2.56 | 3.12 | 2.39 |
| shuttle | 3.0e4 | 2.3e4 | 7.7e4 | 1.7e5 | 2.8e4 | 12.4 | 11.9 | 17.7 | 32.6 | 13.2 |
| seismic | 20.8 | 33.1 | 25.2 | 25.5 | 435 | 1.46 | 1.55 | 1.6 | 1.56 | 3.01 |
| phishing | 111 | 123 | 195 | 222 | 267 | 7.24 | 6.51 | 7.66 | 8.24 | 5.66 |
| codrna | 18.7 | 18.6 | 86.1 | 121 | 75.5 | 2.83 | 2.83 | 3.54 | 3.68 | 2.46 |
| ijcnn1 | 63.2 | 60.7 | 59.2 | 61.7 | 65.5 | 2.78 | 2.76 | 2.77 | 2.78 | 2.47 |
| connect4 | 73.3 | 56.6 | 135 | 117 | 79.4 | 1.21 | 1.2 | 1.46 | 1.39 | 1.36 |
| mushrooms | 840 | 245 | 1.45e+03 | 8.27e+03 | 357 | 4.7 | 3.19 | 6.05 | 10.8 | 3 |

Table E1: approximations of H_ref that a legal method could build: condition number at W_ref / GD iterations to 1e-6
| dataset | hsub64 | hsub16 | hsub4 | hlev16 | hlev4 | hbd90 | hmid50 | hmid90 | hmid99 |
|---|---|---|---|---|---|---|---|---|---|
| protein | 3.8e4 / 1.3e5 | 25.6 / 99 | 5.45 / 20 | 19.2 / 84 | 6.78 / 18 | 3.3 / 8 | 60.3 / 177 | 2.06 / 5 | 1.07 / 2 |
| w8a | 3.9e5 / 9.9e5 | 3.3e4 / 8.6e4 | 3.48e+03 / 9.8e+03 | 433 / 1.68e+03 | 129 / 374 | 2.4 / 7 | 93.5 / 137 | 2.37 / 6 | 1.09 / 2 |
| sensorless | 2.2e5 / 2.8e5 | 7.0e4 / 1.4e5 | 1.6e4 / 3.5e4 | 139 / 385 | 34.2 / 144 | 282 / 814 | 44 / 196 | 2.01 / 7 | 1.07 / 2 |
| shuttle | 3.14e+03 / 1.3e4 | 5.43e+03 / 1.1e4 | 2.5e+03 / 5.67e+03 | 4.06 / 15 | 2.09 / 6 | 137 / 742 | 69.6 / 353 | 2.08 / 9 | 1.07 / 3 |
| seismic | 23.5 / 65 | 7.75 / 15 | 1.95 / 7 | 3.73 / 17 | 2.01 / 8 | 2.19 / 10 | 5.81 / 34 | 1.32 / 5 | 1.03 / 2 |
| phishing | 166 / 624 | 8.93 / 43 | 2.88 / 13 | 3.66 / 16 | 2.36 / 8 | 1.88 / 6 | 20 / 101 | 1.56 / 6 | 1.04 / 2 |
| codrna | - | 1.45 / 4 | 1.13 / 3 | 1.23 / 4 | 1.07 / 3 | 1.23 / 5 | 2.95 / 17 | 1.21 / 4 | - |
| ijcnn1 | - | 1.82 / 7 | 1.3 / 4 | 1.45 / 5 | 1.23 / 4 | 1.27 / 5 | 4.04 / 24 | 1.27 / 5 | - |
| connect4 | - | 5.6e4 / 2.1e5 | 3.17 / 8 | 2.35 / 9 | 1.44 / 5 | 2.19 / 8 | 4.62 / 22 | 1.35 / 5 | - |
| mushrooms | 134 / 628 | 48.8 / 211 | 14.8 / 65 | 8.11 / 32 | 2.14 / 9 | 1.83 / 8 | 93.2 / 544 | 2.31 / 12 | 1.08 / 3 |

Gap at the points of the segment (p W_ref) used by hmid and hbd:
- protein: hmid50: 0.177; hmid90: 0.0055; hmid99: 5.22e-05
- w8a: hmid50: 0.0295; hmid90: 0.000655; hmid99: 5.95e-06
- sensorless: hmid50: 0.0443; hmid90: 0.00105; hmid99: 9.62e-06
- shuttle: hmid50: 0.0412; hmid90: 0.000737; hmid99: 6.49e-06
- seismic: hmid50: 0.0941; hmid90: 0.00275; hmid99: 2.6e-05
- phishing: hmid50: 0.0712; hmid90: 0.00163; hmid99: 1.48e-05
- codrna: hmid50: 0.105; hmid90: 0.00256
- ijcnn1: hmid50: 0.104; hmid90: 0.00256
- connect4: hmid50: 0.174; hmid90: 0.00518
- mushrooms: hmid50: 0.0167; hmid90: 0.000157; hmid99: 1.27e-06
