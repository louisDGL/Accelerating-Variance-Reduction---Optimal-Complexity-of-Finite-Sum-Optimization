Rows: training rows (nine tenths). d: columns after coding, before constant columns are dropped and without the column of ones. D = (K - 1) d. Batches: training rows / 128, rounded up.

| task | name | rows | d | K | D | batches per pass | raw-data family |
|---|---|---|---|---|---|---|---|
| 3 | kr-vs-kp | 2876 | 74 | 2 | 74 | 23 | kr-vs-kp |
| 11 | balance-scale | 562 | 4 | 3 | 8 | 5 | balance-scale |
| 12 | mfeat-factors | 1800 | 216 | 10 | 1944 | 15 | mfeat |
| 14 | mfeat-fourier | 1800 | 76 | 10 | 684 | 15 | mfeat |
| 15 | breast-w | 629 | 9 | 2 | 9 | 5 | breast-w |
| 16 | mfeat-karhunen | 1800 | 64 | 10 | 576 | 15 | mfeat |
| 18 | mfeat-morphological | 1800 | 6 | 10 | 54 | 15 | mfeat |
| 22 | mfeat-zernike | 1800 | 47 | 10 | 423 | 15 | mfeat |
| 23 | cmc | 1325 | 24 | 3 | 48 | 11 | cmc |
| 29 | credit-approval | 621 | 52 | 2 | 52 | 5 | credit-approval |
| 31 | credit-g | 900 | 63 | 2 | 63 | 8 | german credit |
| 37 | diabetes | 691 | 8 | 2 | 8 | 6 | diabetes |
| 43 | spambase | 4140 | 57 | 2 | 57 | 33 | spambase |
| 45 | splice | 2871 | 287 | 3 | 574 | 23 | splice/dna |
| 49 | tic-tac-toe | 862 | 27 | 2 | 27 | 7 | tic-tac-toe |
| 53 | vehicle | 761 | 18 | 4 | 54 | 6 | vehicle |
| 219 | electricity | 40780 | 14 | 2 | 14 | 319 | electricity |
| 2079 | eucalyptus | 662 | 91 | 5 | 364 | 6 | eucalyptus |
| 3021 | sick | 3394 | 54 | 2 | 54 | 27 | sick |
| 3022 | vowel | 891 | 27 | 11 | 270 | 7 | vowel |
| 3481 | isolet | 7017 | 617 | 26 | 15425 | 55 | isolet |
| 3549 | analcatdata_authorship | 756 | 70 | 4 | 210 | 6 | analcatdata_authorship |
| 3560 | analcatdata_dmft | 717 | 21 | 6 | 105 | 6 | analcatdata_dmft |
| 3902 | pc4 | 1312 | 37 | 2 | 37 | 11 | NASA defects |
| 3903 | pc3 | 1406 | 37 | 2 | 37 | 11 | NASA defects |
| 3904 | jm1 | 9796 | 21 | 2 | 21 | 77 | NASA defects |
| 3913 | kc2 | 469 | 21 | 2 | 21 | 4 | NASA defects |
| 3917 | kc1 | 1898 | 21 | 2 | 21 | 15 | NASA defects |
| 3918 | pc1 | 998 | 21 | 2 | 21 | 8 | NASA defects |
| 9910 | Bioresponse | 3375 | 1776 | 2 | 1776 | 27 | Bioresponse |
| 9946 | wdbc | 512 | 30 | 2 | 30 | 4 | wdbc |
| 9952 | phoneme | 4863 | 5 | 2 | 5 | 38 | phoneme |
| 9957 | qsar-biodeg | 949 | 41 | 2 | 41 | 8 | qsar-biodeg |
| 9960 | wall-robot-navigation | 4910 | 24 | 4 | 72 | 39 | wall-robot-navigation |
| 9964 | semeion | 1433 | 256 | 10 | 2304 | 12 | semeion |
| 9971 | ilpd | 524 | 11 | 2 | 11 | 5 | ilpd |
| 9976 | madelon | 2340 | 500 | 2 | 500 | 19 | madelon |
| 9977 | nomao | 31018 | 174 | 2 | 174 | 243 | nomao |
| 9978 | ozone-level-8hr | 2280 | 72 | 2 | 72 | 18 | ozone-level-8hr |
| 9981 | cnae-9 | 972 | 856 | 9 | 6848 | 8 | cnae-9 |
| 9985 | first-order-theorem-proving | 5506 | 51 | 6 | 255 | 44 | first-order-theorem-proving |
| 10093 | banknote-authentication | 1234 | 4 | 2 | 4 | 10 | banknote-authentication |
| 10101 | blood-transfusion-service-center | 673 | 4 | 2 | 4 | 6 | blood-transfusion-service-center |
| 14954 | cylinder-bands | 486 | 185 | 2 | 185 | 4 | cylinder-bands |
| 14965 | bank-marketing | 40689 | 51 | 2 | 51 | 318 | bank-marketing |
| 14969 | GesturePhaseSegmentationProcessed | 8885 | 32 | 5 | 128 | 70 | GesturePhaseSegmentationProcessed |
| 14970 | har | 9269 | 561 | 6 | 2805 | 73 | har |
| 125920 | dresses-sales | 450 | 165 | 2 | 165 | 4 | dresses-sales |
| 125922 | texture | 4950 | 40 | 11 | 400 | 39 | texture |
| 146800 | MiceProtein | 972 | 77 | 8 | 539 | 8 | MiceProtein |
| 146817 | steel-plates-fault | 1746 | 27 | 7 | 162 | 14 | steel-plates-fault |
| 146819 | climate-model-simulation-crashes | 486 | 18 | 2 | 18 | 4 | climate-model-simulation-crashes |
| 146820 | wilt | 4355 | 5 | 2 | 5 | 35 | wilt |
| 146821 | car | 1555 | 21 | 4 | 63 | 13 | car |
| 146822 | segment | 2079 | 16 | 7 | 96 | 17 | segment |
| 146824 | mfeat-pixel | 1800 | 240 | 10 | 2160 | 15 | mfeat |
| 146825 | Fashion-MNIST | 63000 | 784 | 10 | 7056 | 493 | Fashion-MNIST |
| 167119 | jungle_chess_2pcs_raw_endgame_complete | 40337 | 6 | 3 | 12 | 316 | jungle_chess_2pcs_raw_endgame_complete |
| 167120 | numerai28.6 | 86688 | 21 | 2 | 21 | 678 | numerai28.6 |
| 167121 | Devnagari-Script | 82800 | 1024 | 46 | 46080 | 647 | Devnagari-Script |
| 167124 | CIFAR_10 | 54000 | 3072 | 10 | 27648 | 422 | CIFAR_10 |
| 167125 | Internet-Advertisements | 2951 | 3113 | 2 | 3113 | 24 | Internet-Advertisements |
| 167140 | dna | 2867 | 360 | 3 | 720 | 23 | splice/dna |
| 167141 | churn | 4500 | 33 | 2 | 33 | 36 | churn |

64 tasks, 53 raw-data families.

| group | tasks | families |
|---|---|---|
| n/D: below 10 | 24 | 19 |
| n/D: 10 to 100 | 29 | 25 |
| n/D: above 100 | 11 | 11 |
| batches per pass: fewer than 10 | 22 | 21 |
| batches per pass: 10 to 78 | 34 | 25 |
| batches per pass: more than 78 | 8 | 8 |
| classes: two | 33 | 28 |
| classes: more than two | 31 | 25 |
| D: up to 1024 | 53 | 44 |
| D: above 1024 | 11 | 10 |

| task left out | name | reason |
|---|---|---|
| 6 | letter | raw data already opened by the study: letter (LIBSVM): same Statlog/UCI Letter |
| 28 | optdigits | raw data already opened by the study: scikit-learn digits: copy of the UCI test part of the same data |
| 32 | pendigits | raw data already opened by the study: pendigits (LIBSVM): same UCI data |
| 2074 | satimage | raw data already opened by the study: satimage (LIBSVM): same Statlog data |
| 3573 | mnist_784 | raw data already opened by the study: mnist: same data |
| 7592 | adult | raw data already opened by the study: a9a (LIBSVM): binarised UCI Adult |
| 14952 | PhishingWebsites | raw data already opened by the study: phishing (LIBSVM): same UCI data, one-hot |
| 146195 | connect-4 | raw data already opened by the study: connect4 (LIBSVM): same UCI data, one-hot |
