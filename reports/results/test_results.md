| modelo                                      |   test_rmse |   test_mae |   ndcg@10 |   recall@10 |   n_users_rank |   val_rmse |
|:--------------------------------------------|------------:|-----------:|----------:|------------:|---------------:|-----------:|
| Baseline (sesgo usuario+película)           |      0.881  |     0.6697 |    0.2447 |      0.2944 |           2000 |     0.8668 |
| Baseline ranking (popularidad)              |    nan      |   nan      |    0.5674 |      0.639  |           2000 |   nan      |
| Item-KNN                                    |      0.845  |     0.6349 |    0.4029 |      0.433  |           2000 |     0.8198 |
| Funk SVD                                    |      0.8453 |     0.64   |    0.2951 |      0.332  |           2000 |     0.8261 |
| Ridge + features                            |      0.8742 |     0.665  |    0.3328 |      0.3789 |           2000 |     0.8578 |
| HistGB + features                           |      0.8634 |     0.6549 |    0.2876 |      0.3207 |           2000 |     0.847  |
| Deep Learning · NeuMF (Parte II)            |      0.8546 |     0.6483 |    0.3577 |      0.3844 |           2000 |     0.835  |
| Deep Learning · ContentHybridNet (Parte II) |      0.8291 |     0.6276 |    0.357  |      0.4025 |           2000 |     0.8097 |
| Ensamble Híbrido · Item-KNN + DL (Parte II) |      0.8176 |     0.6167 |    0.4263 |      0.4548 |           2000 |     0.7963 |