| problem | lam | constant changed | seeds at 1e-6 | diverged | cut by the limit on seconds | gradient passes to 1e-6, runs that arrive | matrix passes | last gaps of the others |
|---|---|---|---|---|---|---|---|---|
| mc_k20 | ill | cg 30 | 2/4 | 0 | 2 | 36 to 42 | 35 | 2e-03, 1e-02 |
| mc_k20 | ill | floor .1 | 0/4 | 0 | 0 | - | - | 4e-02, 3e-02, 4e-02, 2e-02 |
| mc_k20 | ill | floor .1, cg 30 | 2/4 | 0 | 0 | 37 to 41 | 35 | 4e-03, 1e-03 |
| mc_k46 | ill | as is | 4/4 | 0 | 0 | 39 to 40 | 39 |  |
| mc_k46 | ill | beta1 0 | 4/4 | 0 | 0 | 28 to 31 | 29 |  |
| mc_k46 | ill | c 1.25 | 4/4 | 0 | 0 | 32 to 34 | 33 |  |
| mc_k46 | ill | cg 30 | 4/4 | 0 | 0 | 10 to 11 | 11 |  |
| mc_k46 | ill | matrix shape | 0/4 | 0 | 4 | - | - | 1e+00, 1e+00, 1e+00, 1e-01 |
| mc_k46 | ill | no own-row step | 4/4 | 0 | 0 | 40 to 43 | 41 |  |
| mc_k46 | ill | no path limit | 4/4 | 0 | 0 | 38 to 39 | 39 |  |
| mc_k46 | ill | path limit 20 | 4/4 | 0 | 0 | 38 to 39 | 39 |  |
| mc_k46 | ill | pay all | 4/4 | 0 | 0 | 39 to 40 | 39 |  |
| mc_k46 | ill | tol 0.05 | 4/4 | 0 | 0 | 46 to 49 | 47 |  |
| mc_wide | ill | cg 30 | 0/4 | 1 | 0 | - | - | 6e-03, 3e-03, 9e-04, nan |
| mc_wide | ill | floor .1, cg 30 | 1/4 | 3 | 0 | 37 to 37 | 14 | nan, nan, nan |
| mc_wide | ill | matrix shape | 5/6 | 0 | 0 | 10 to 19 | 12 | 3e-04 |
| mc_wide | main | cg 30 | 4/6 | 0 | 2 | 18 to 20 | 7 | 6e-03, 7e-03 |
| mc_wide | main | floor .1 | 3/6 | 0 | 0 | 13 to 19 | 7 | 2e-02, 2e-02, 1e-02 |
| mc_wide | main | floor .1, cg 30 | 3/6 | 0 | 3 | 13 to 19 | 7 | 1e-02, 2e-02, 2e-02 |
| mc_wide | main | matrix shape | 6/6 | 0 | 0 | 10 to 15 | 8 |  |
| mnist3k | ill | cg 30 | 2/4 | 0 | 2 | 29 to 32 | 24 | 3e-03, 7e-03 |
| mnist3k | ill | floor .1, cg 30 | 0/4 | 0 | 4 | - | - | 3e-03, 2e-03, 4e-03, 3e-03 |
| w_few | ill | cg 100 | 0/6 | 2 | 4 | - | - | nan, 3e-02, nan, 4e-02, 4e-02, 5e-02 |
| w_few | ill | cg 30 | 0/6 | 5 | 0 | - | - | nan, nan, nan, nan, nan, 2e-04 |
| w_few | ill | floor .1 | 3/6 | 0 | 0 | 32 to 42 | 13 | 3e-02, 3e-02, 3e-02 |
| w_few | ill | floor .1, cg 30 | 2/6 | 4 | 0 | 30 to 32 | 13 | nan, nan, nan, nan |
| w_few | ill | matrix shape | 6/6 | 0 | 0 | 10 to 25 | 11 |  |
| w_few | ill | tol 0.05 | 1/6 | 0 | 0 | 45 to 45 | 23 | 5e-02, 3e-02, 5e-02, 3e-02, 3e-02 |
| w_few | main | matrix shape | 6/6 | 0 | 0 | 9 to 20 | 8 |  |
| w_logn | ill | cg 100 | 6/6 | 0 | 0 | 13 to 15 | 10 |  |
| w_logn | ill | cg 30 | 6/6 | 0 | 0 | 14 to 15 | 10 |  |
| w_logn | ill | matrix shape | 0/6 | 0 | 6 | - | - | 3e-01, 3e-01, 3e-01, 3e-01, 3e-01, 3e-01 |
| w_logn | ill | no own-row step | 0/6 | 0 | 0 | - | - | 8e-03, 2e-02, 1e-02, 1e-02, 5e-03, 2e-03 |
| w_logn | ill | tol 0.05 | 0/6 | 0 | 0 | - | - | 6e-03, 4e-03, 4e-04, 2e-03, 1e-03, 9e-03 |
| w_logn | main | cg 30 | 4/4 | 0 | 0 | 12 to 13 | 9 |  |
| w_logn | main | floor .1 | 4/4 | 0 | 0 | 45 to 51 | 48 |  |
| w_logn | main | floor .1, cg 30 | 4/4 | 0 | 0 | 12 to 13 | 12 |  |
| w_offset | main | cg 100 | 0/6 | 0 | 4 | - | - | 4e-03, 8e-03, 5e-01, 6e-02, 3e-01, 1e-02 |
| w_offset | main | cg 30 | 0/6 | 0 | 0 | - | - | 3e-01, 7e-02, 9e-02, 5e-03, 3e-01, 1e-01 |
| w_offset | main | floor .1 | 6/6 | 0 | 0 | 14 to 21 | 17 |  |
| w_offset | main | floor .1, cg 30 | 6/6 | 0 | 0 | 12 to 22 | 19 |  |
| w_offset | main | matrix shape | 6/6 | 0 | 0 | 11 to 15 | 14 |  |
| w_offset | main | no own-row step | 0/6 | 0 | 0 | - | - | 3e-01, 1e-03, 6e-02, 1e-02, 6e-03, 2e-01 |
| w_offset | main | tol 0.05 | 6/6 | 0 | 0 | 13 to 21 | 16 |  |
| w_onehot | ill | cg 30 | 0/4 | 0 | 4 | - | - | 6e-04, 7e-04, 2e-03, 2e-03 |
| w_onehot | ill | floor .1 | 0/4 | 0 | 0 | - | - | 2e+00, 4e-02, 1e-02, 4e-01 |
| w_onehot | ill | floor .1, cg 30 | 0/4 | 0 | 4 | - | - | 1e-04, 5e-03, 5e-04, 4e-02 |
| w_onehot | main | cg 30 | 4/4 | 0 | 0 | 15 to 20 | 10 |  |
| w_onehot | main | floor .1 | 4/4 | 0 | 0 | 31 to 33 | 27 |  |
| w_onehot | main | floor .1, cg 30 | 4/4 | 0 | 0 | 12 to 13 | 13 |  |
| w_zipf | ill | cg 30 | 3/4 | 0 | 0 | 8 to 37 | 24 | 1e-02 |
| w_zipf | ill | floor .1 | 0/4 | 0 | 0 | - | - | 6e-03, 6e-02, 2e-02, 2e-03 |
| w_zipf | ill | floor .1, cg 30 | 2/4 | 0 | 0 | 9 to 47 | 28 | 7e-05, 1e-02 |
