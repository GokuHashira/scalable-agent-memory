# Update-stream experiments: refresh policies (H4), index health (H5), scaling

111 runs over 8 dataset(s); encoder: Qwen/Qwen3-Embedding-0.6B. Freshness is in percent over the stream questions whose fact has a superseded version; work is milliseconds per update on the machine that ran the job.

*synth_10k*: 227 scored stream questions; for 115 the latest version is already in the base corpus (fresh under every policy at build time). Latest version arrived shortly before the question: 1 within the last 10, 8 within the last 100, 67 within the last 1000 updates. Only those questions can be changed by a refresh that is deferred for that many updates.

*synth_10k_s1*: 224 scored stream questions; for 124 the latest version is already in the base corpus (fresh under every policy at build time). Latest version arrived shortly before the question: 2 within the last 10, 9 within the last 100, 62 within the last 1000 updates. Only those questions can be changed by a refresh that is deferred for that many updates.

*synth_10k_s2*: 220 scored stream questions; for 112 the latest version is already in the base corpus (fresh under every policy at build time). Latest version arrived shortly before the question: 0 within the last 10, 6 within the last 100, 64 within the last 1000 updates. Only those questions can be changed by a refresh that is deferred for that many updates.

*synth_50k*: 215 scored stream questions; for 112 the latest version is already in the base corpus (fresh under every policy at build time). Latest version arrived shortly before the question: 0 within the last 10, 1 within the last 100, 12 within the last 1000 updates. Only those questions can be changed by a refresh that is deferred for that many updates.

*synth_100k*: 212 scored stream questions; for 102 the latest version is already in the base corpus (fresh under every policy at build time). Latest version arrived shortly before the question: 0 within the last 10, 0 within the last 100, 12 within the last 1000 updates. Only those questions can be changed by a refresh that is deferred for that many updates.

*synth_100k_s1*: 214 scored stream questions; for 105 the latest version is already in the base corpus (fresh under every policy at build time). Latest version arrived shortly before the question: 0 within the last 10, 2 within the last 100, 11 within the last 1000 updates. Only those questions can be changed by a refresh that is deferred for that many updates.

*synth_100k_s2*: 227 scored stream questions; for 122 the latest version is already in the base corpus (fresh under every policy at build time). Latest version arrived shortly before the question: 0 within the last 10, 1 within the last 100, 10 within the last 1000 updates. Only those questions can be changed by a refresh that is deferred for that many updates.

*synth_1m*: 222 scored stream questions; for 121 the latest version is already in the base corpus (fresh under every policy at build time). Latest version arrived shortly before the question: 0 within the last 10, 0 within the last 100, 1 within the last 1000 updates. Only those questions can be changed by a refresh that is deferred for that many updates.

## 1. Freshness and maintenance work per plan and policy

| dataset | run | n | F@5 | F@5 expl | F@5 impl | F@20 | F@20 expl | F@20 impl | stale_in@5 | work ms/upd | +outstanding | deferrable ms/upd | +outstanding | summary tok/upd | +outstanding | embedded texts/upd | refresh ops/upd | +outstanding | retrieval p50 / p95 ms | excl. refresh p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| synth_100k | dense R0 flat flag | 212 | 28.3 | 26.2 | 30.3 | 28.8 | 27.2 | 30.3 | 89.6 | 17.101 | 17.101 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 31.2 / 34.8 | 31.2 / 34.8 |
| synth_100k | dense R0 hnsw flag | 212 | 27.8 | 26.2 | 29.4 | 28.3 | 27.2 | 29.4 | 89.6 | 17.872 | 17.872 | 0.771 | 0.771 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 19.0 / 19.4 | 19.0 / 19.4 |
| synth_100k | dense R2(b=100) hnsw flag | 212 | 27.8 | 26.2 | 29.4 | 28.3 | 27.2 | 29.4 | 89.6 | 17.850 | 17.850 | 0.756 | 0.756 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 19.0 / 19.5 | 19.0 / 19.5 |
| synth_100k | dense R0 hnsw(rebuild=9102) flag | 212 | 27.8 | 26.2 | 29.4 | 28.3 | 27.2 | 29.4 | 89.6 | 18.624 | 18.624 | 1.518 | 1.518 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 19.2 / 19.6 | 19.2 / 19.6 |
| synth_100k | hybrid R0 flat chase | 212 | 48.1 | 75.7 | 22.0 | 50.5 | 80.6 | 22.0 | 86.8 | 17.106 | 17.106 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 32.7 / 36.5 | 32.7 / 36.5 |
| synth_100k | hybrid R0 flat flag | 212 | 19.3 | 16.5 | 22.0 | 20.3 | 18.4 | 22.0 | 88.7 | 17.134 | 17.134 | 0.014 | 0.014 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 32.9 / 38.8 | 32.9 / 38.8 |
| synth_100k | hybrid R1 flat flag | 212 | 19.3 | 16.5 | 22.0 | 20.3 | 18.4 | 22.0 | 88.7 | 17.107 | 17.107 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 33.5 / 37.4 | 33.5 / 37.4 |
| synth_100k | hybrid R0 flat hide | 212 | 36.8 | 45.6 | 28.4 | 44.8 | 62.1 | 28.4 | 64.6 | 17.106 | 17.106 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 32.6 / 36.6 | 32.6 / 36.6 |
| synth_100k | summary_first R0 flat flag | 212 | 4.7 | 1.9 | 7.3 | 4.7 | 1.9 | 7.3 | 4.2 | 34.654 | 34.654 | 17.548 | 17.548 | 1904.2 | 1904.2 | 2.00 | 1.000 | 1.000 | 27.0 / 33.1 | 27.0 / 33.1 |
| synth_100k | summary_first R1 flat flag | 212 | 4.7 | 1.9 | 7.3 | 4.7 | 1.9 | 7.3 | 4.2 | 17.233 | 17.237 | 0.141 | 0.145 | 13.4 | 15.2 | 1.00 | 0.004 | 0.004 | 22.3 / 171.8 | 22.2 / 24.3 |
| synth_100k | summary_first R2(b=100) flat flag | 212 | 4.7 | 1.9 | 7.3 | 4.7 | 1.9 | 7.3 | 4.2 | 17.344 | 17.344 | 0.251 | 0.251 | 33.5 | 33.6 | 1.01 | 0.014 | 0.014 | 20.9 / 21.9 | 20.9 / 21.9 |
| synth_100k | summary_first R2(b=1000) flat flag | 212 | 4.7 | 1.9 | 7.3 | 4.7 | 1.9 | 7.3 | 4.2 | 17.202 | 17.203 | 0.105 | 0.105 | 16.9 | 17.1 | 1.00 | 0.005 | 0.005 | 21.2 / 22.6 | 21.2 / 22.6 |
| synth_100k | summary_first adaptive flat flag | 212 | 4.7 | 1.9 | 7.3 | 4.7 | 1.9 | 7.3 | 4.2 | 17.145 | 17.146 | 0.053 | 0.054 | 13.4 | 15.2 | 1.00 | 0.004 | 0.004 | 22.3 / 46.8 | 22.1 / 24.1 |
| synth_100k | bounded R0 flat flag | 212 | 19.3 | 16.5 | 22.0 | 19.3 | 16.5 | 22.0 | 88.7 | 30.704 | 30.704 | 13.585 | 13.585 | 0.0 | 0.0 | 1.00 | 1.000 | 1.000 | 33.6 / 37.2 | 33.6 / 37.2 |
| synth_100k | bounded R1 flat flag | 212 | 19.3 | 16.5 | 22.0 | 19.3 | 16.5 | 22.0 | 88.7 | 30.595 | 31.291 | 13.502 | 14.197 | 0.0 | 0.0 | 1.00 | 0.962 | 1.000 | 34.9 / 8189.7 | 33.5 / 37.1 |
| synth_100k | bounded R2(b=100) flat flag | 212 | 19.3 | 16.5 | 22.0 | 19.3 | 16.5 | 22.0 | 88.7 | 31.024 | 31.028 | 13.923 | 13.926 | 0.0 | 0.0 | 1.00 | 1.000 | 1.000 | 33.1 / 37.4 | 33.1 / 37.4 |
| synth_100k | bounded R2(b=1000) flat flag | 212 | 19.3 | 16.5 | 22.0 | 19.3 | 16.5 | 22.0 | 88.7 | 30.892 | 31.095 | 13.799 | 14.002 | 0.0 | 0.0 | 1.00 | 0.989 | 1.000 | 33.1 / 37.2 | 33.1 / 37.2 |
| synth_100k | bounded adaptive flat flag | 212 | 19.3 | 16.5 | 22.0 | 19.3 | 16.5 | 22.0 | 88.7 | 30.765 | 31.150 | 13.673 | 14.057 | 0.0 | 0.0 | 1.00 | 0.979 | 1.000 | 34.6 / 5807.9 | 33.3 / 37.1 |
| synth_100k_s1 | dense R0 flat flag | 214 | 33.2 | 32.0 | 34.2 | 33.6 | 33.0 | 34.2 | 87.4 | 16.989 | 16.989 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 31.5 / 35.6 | 31.5 / 35.6 |
| synth_100k_s1 | dense R0 hnsw flag | 214 | 32.7 | 32.0 | 33.3 | 33.2 | 33.0 | 33.3 | 87.9 | 17.818 | 17.818 | 0.830 | 0.830 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.8 / 19.8 | 18.8 / 19.8 |
| synth_100k_s1 | dense R2(b=100) hnsw flag | 214 | 32.7 | 32.0 | 33.3 | 33.2 | 33.0 | 33.3 | 87.9 | 17.741 | 17.742 | 0.760 | 0.761 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.7 / 20.3 | 18.7 / 20.3 |
| synth_100k_s1 | dense R0 hnsw(rebuild=9086) flag | 214 | 32.7 | 32.0 | 33.3 | 33.2 | 33.0 | 33.3 | 87.9 | 18.509 | 18.509 | 1.522 | 1.522 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.7 / 19.5 | 18.7 / 19.5 |
| synth_100k_s1 | hybrid R0 flat chase | 214 | 49.1 | 74.8 | 25.2 | 55.1 | 83.5 | 28.8 | 80.8 | 16.988 | 16.988 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 32.3 / 36.8 | 32.3 / 36.8 |
| synth_100k_s1 | hybrid R0 flat flag | 214 | 22.9 | 19.4 | 26.1 | 24.8 | 20.4 | 28.8 | 84.6 | 17.012 | 17.012 | 0.013 | 0.013 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 32.9 / 42.6 | 32.9 / 42.6 |
| synth_100k_s1 | hybrid R1 flat flag | 214 | 22.9 | 19.4 | 26.1 | 24.8 | 20.4 | 28.8 | 84.6 | 16.989 | 16.989 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 33.0 / 37.4 | 33.0 / 37.4 |
| synth_100k_s1 | hybrid R0 flat hide | 214 | 41.6 | 54.4 | 29.7 | 50.9 | 71.8 | 31.5 | 56.5 | 16.988 | 16.988 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 32.5 / 36.8 | 32.5 / 36.8 |
| synth_100k_s1 | summary_first R0 flat flag | 214 | 2.8 | 1.9 | 3.6 | 2.8 | 1.9 | 3.6 | 5.1 | 33.758 | 33.758 | 16.770 | 16.770 | 1909.2 | 1909.2 | 2.00 | 1.000 | 1.000 | 25.5 / 32.1 | 25.5 / 32.1 |
| synth_100k_s1 | summary_first R1 flat flag | 214 | 2.8 | 1.9 | 3.6 | 2.8 | 1.9 | 3.6 | 4.7 | 17.077 | 17.078 | 0.098 | 0.100 | 13.3 | 15.3 | 1.00 | 0.004 | 0.004 | 19.8 / 94.2 | 19.7 / 21.4 |
| synth_100k_s1 | summary_first R2(b=100) flat flag | 214 | 2.8 | 1.9 | 3.6 | 2.8 | 1.9 | 3.6 | 5.1 | 17.211 | 17.211 | 0.227 | 0.228 | 33.6 | 33.8 | 1.01 | 0.014 | 0.014 | 19.1 / 20.2 | 19.1 / 20.2 |
| synth_100k_s1 | bounded R0 flat flag | 214 | 22.9 | 19.4 | 26.1 | 22.9 | 19.4 | 26.1 | 84.6 | 31.352 | 31.352 | 14.350 | 14.350 | 0.0 | 0.0 | 1.00 | 1.000 | 1.000 | 33.5 / 38.5 | 33.5 / 38.5 |
| synth_100k_s1 | bounded R1 flat flag | 214 | 22.9 | 19.4 | 26.1 | 22.9 | 19.4 | 26.1 | 84.6 | 30.216 | 31.223 | 13.236 | 14.243 | 0.0 | 0.0 | 1.00 | 0.945 | 1.000 | 34.2 / 7969.3 | 32.7 / 37.6 |
| synth_100k_s1 | bounded R2(b=100) flat flag | 214 | 22.9 | 19.4 | 26.1 | 22.9 | 19.4 | 26.1 | 84.6 | 31.304 | 31.318 | 14.322 | 14.337 | 0.0 | 0.0 | 1.00 | 0.999 | 1.000 | 33.3 / 38.4 | 33.3 / 38.4 |
| synth_100k_s2 | dense R0 flat flag | 227 | 24.7 | 26.3 | 23.0 | 27.3 | 28.1 | 26.5 | 89.9 | 16.165 | 16.165 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 29.2 / 33.5 | 29.2 / 33.5 |
| synth_100k_s2 | dense R0 hnsw flag | 227 | 24.7 | 26.3 | 23.0 | 27.3 | 28.1 | 26.5 | 90.7 | 16.958 | 16.958 | 0.794 | 0.794 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.4 / 18.8 | 18.4 / 18.8 |
| synth_100k_s2 | dense R2(b=100) hnsw flag | 227 | 24.7 | 26.3 | 23.0 | 27.3 | 28.1 | 26.5 | 90.7 | 16.900 | 16.902 | 0.742 | 0.744 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.3 / 18.9 | 18.3 / 18.9 |
| synth_100k_s2 | dense R0 hnsw(rebuild=9098) flag | 227 | 24.7 | 26.3 | 23.0 | 27.3 | 28.1 | 26.5 | 90.7 | 17.661 | 17.661 | 1.497 | 1.497 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.4 / 18.8 | 18.4 / 18.8 |
| synth_100k_s2 | hybrid R0 flat chase | 227 | 50.2 | 78.1 | 22.1 | 52.9 | 83.3 | 22.1 | 86.3 | 16.165 | 16.165 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 30.3 / 34.8 | 30.3 / 34.8 |
| synth_100k_s2 | hybrid R0 flat flag | 227 | 17.6 | 13.2 | 22.1 | 18.1 | 14.0 | 22.1 | 88.1 | 16.185 | 16.185 | 0.012 | 0.012 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 31.0 / 35.9 | 31.0 / 35.9 |
| synth_100k_s2 | hybrid R1 flat flag | 227 | 17.6 | 13.2 | 22.1 | 18.1 | 14.0 | 22.1 | 88.1 | 16.165 | 16.165 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 30.8 / 35.2 | 30.8 / 35.2 |
| synth_100k_s2 | hybrid R0 flat hide | 227 | 33.9 | 45.6 | 22.1 | 46.3 | 69.3 | 23.0 | 60.4 | 16.165 | 16.165 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 30.2 / 34.6 | 30.2 / 34.6 |
| synth_100k_s2 | summary_first R0 flat flag | 227 | 2.2 | 2.6 | 1.8 | 2.2 | 2.6 | 1.8 | 6.2 | 32.642 | 32.642 | 16.478 | 16.478 | 1904.2 | 1904.2 | 2.00 | 1.000 | 1.000 | 24.3 / 30.9 | 24.3 / 30.9 |
| synth_100k_s2 | summary_first R1 flat flag | 227 | 1.8 | 1.8 | 1.8 | 1.8 | 1.8 | 1.8 | 6.6 | 16.379 | 16.385 | 0.225 | 0.230 | 13.5 | 15.1 | 1.00 | 0.004 | 0.004 | 19.6 / 277.8 | 19.5 / 20.9 |
| synth_100k_s2 | summary_first R2(b=100) flat flag | 227 | 2.2 | 2.6 | 1.8 | 2.2 | 2.6 | 1.8 | 6.2 | 16.421 | 16.421 | 0.266 | 0.266 | 34.1 | 34.2 | 1.01 | 0.014 | 0.014 | 18.8 / 19.6 | 18.8 / 19.6 |
| synth_100k_s2 | bounded R0 flat flag | 227 | 17.6 | 13.2 | 22.1 | 17.6 | 13.2 | 22.1 | 88.1 | 29.506 | 29.506 | 13.326 | 13.326 | 0.0 | 0.0 | 1.00 | 1.000 | 1.000 | 32.3 / 35.9 | 32.3 / 35.9 |
| synth_100k_s2 | bounded R1 flat flag | 227 | 17.6 | 13.2 | 22.1 | 17.6 | 13.2 | 22.1 | 88.1 | 29.014 | 29.707 | 12.857 | 13.550 | 0.0 | 0.0 | 1.00 | 0.960 | 1.000 | 33.0 / 6888.3 | 31.4 / 35.5 |
| synth_100k_s2 | bounded R2(b=100) flat flag | 227 | 17.6 | 13.2 | 22.1 | 17.6 | 13.2 | 22.1 | 88.1 | 29.413 | 29.450 | 13.254 | 13.291 | 0.0 | 0.0 | 1.00 | 0.998 | 1.000 | 31.5 / 35.7 | 31.5 / 35.7 |
| synth_10k | dense R0 flat flag | 227 | 35.7 | 23.6 | 47.0 | 37.4 | 26.4 | 47.9 | 90.3 | 16.841 | 16.841 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.5 / 18.0 | 17.5 / 18.0 |
| synth_10k | dense R0 hnsw flag | 227 | 35.7 | 23.6 | 47.0 | 37.4 | 26.4 | 47.9 | 90.3 | 17.232 | 17.232 | 0.393 | 0.393 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.0 / 17.6 | 17.0 / 17.6 |
| synth_10k | dense R2(b=100) hnsw flag | 227 | 35.7 | 23.6 | 47.0 | 37.4 | 26.4 | 47.9 | 90.3 | 17.201 | 17.204 | 0.367 | 0.371 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.0 / 17.8 | 17.0 / 17.8 |
| synth_10k | dense R0 hnsw(rebuild=906) flag | 227 | 35.7 | 23.6 | 47.0 | 37.4 | 26.4 | 47.9 | 90.3 | 17.662 | 17.662 | 0.824 | 0.824 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.0 / 17.5 | 17.0 / 17.5 |
| synth_10k | hybrid R0 flat chase | 227 | 52.9 | 80.9 | 26.5 | 59.5 | 89.1 | 31.6 | 79.7 | 16.840 | 16.840 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.9 / 18.2 | 17.9 / 18.2 |
| synth_10k | hybrid R0 flat flag | 227 | 19.8 | 12.7 | 26.5 | 24.2 | 16.4 | 31.6 | 81.9 | 16.856 | 16.856 | 0.012 | 0.012 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.7 / 19.0 | 17.7 / 19.0 |
| synth_10k | hybrid R1 flat flag | 227 | 19.8 | 12.7 | 26.5 | 24.2 | 16.4 | 31.6 | 81.9 | 16.840 | 16.840 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.8 / 18.2 | 17.8 / 18.2 |
| synth_10k | hybrid R0 flat hide | 227 | 34.8 | 42.7 | 27.4 | 51.5 | 72.7 | 31.6 | 55.1 | 16.840 | 16.840 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.8 / 18.2 | 17.8 / 18.2 |
| synth_10k | summary_first R0 flat flag | 227 | 16.3 | 19.1 | 13.7 | 16.3 | 19.1 | 13.7 | 14.5 | 34.105 | 34.105 | 17.268 | 17.268 | 201.6 | 201.6 | 2.00 | 1.000 | 1.000 | 17.2 / 17.6 | 17.2 / 17.6 |
| synth_10k | summary_first R1 flat flag | 227 | 16.3 | 20.0 | 12.8 | 16.3 | 20.0 | 12.8 | 14.5 | 17.570 | 17.585 | 0.739 | 0.753 | 12.9 | 15.3 | 1.04 | 0.036 | 0.042 | 17.2 / 80.7 | 17.1 / 17.4 |
| synth_10k | summary_first R2(b=100) flat flag | 227 | 16.3 | 19.1 | 13.7 | 16.3 | 19.1 | 13.7 | 14.5 | 17.409 | 17.412 | 0.576 | 0.580 | 16.7 | 16.8 | 1.05 | 0.050 | 0.050 | 17.0 / 17.3 | 17.0 / 17.3 |
| synth_10k | summary_first R2(b=1000) flat flag | 227 | 15.4 | 19.1 | 12.0 | 15.4 | 19.1 | 12.0 | 14.5 | 17.130 | 17.152 | 0.298 | 0.320 | 13.3 | 15.1 | 1.04 | 0.037 | 0.041 | 17.1 / 17.3 | 17.1 / 17.3 |
| synth_10k | summary_first adaptive flat flag | 227 | 16.3 | 20.0 | 12.8 | 16.3 | 20.0 | 12.8 | 14.5 | 17.248 | 17.253 | 0.416 | 0.422 | 12.9 | 15.3 | 1.04 | 0.036 | 0.042 | 17.3 / 36.1 | 17.2 / 17.5 |
| synth_10k | bounded R0 flat flag | 227 | 19.8 | 12.7 | 26.5 | 20.3 | 12.7 | 27.4 | 81.9 | 17.925 | 17.925 | 1.086 | 1.086 | 0.0 | 0.0 | 1.00 | 1.000 | 1.000 | 18.1 / 18.6 | 18.1 / 18.6 |
| synth_10k | bounded R1 flat flag | 227 | 19.8 | 12.7 | 26.5 | 20.3 | 12.7 | 27.4 | 81.9 | 17.811 | 17.920 | 0.979 | 1.088 | 0.0 | 0.0 | 1.00 | 0.918 | 1.000 | 18.2 / 76.1 | 18.0 / 18.4 |
| synth_10k | bounded R2(b=100) flat flag | 227 | 19.8 | 12.7 | 26.5 | 20.3 | 12.7 | 27.4 | 81.9 | 17.890 | 17.899 | 1.058 | 1.067 | 0.0 | 0.0 | 1.00 | 0.993 | 1.000 | 18.0 / 18.4 | 18.0 / 18.4 |
| synth_10k | bounded R2(b=1000) flat flag | 227 | 19.8 | 12.7 | 26.5 | 20.3 | 12.7 | 27.4 | 81.9 | 17.791 | 17.948 | 0.959 | 1.116 | 0.0 | 0.0 | 1.00 | 0.883 | 1.000 | 18.0 / 18.4 | 18.0 / 18.4 |
| synth_10k | bounded adaptive flat flag | 227 | 19.8 | 12.7 | 26.5 | 20.3 | 12.7 | 27.4 | 81.9 | 17.812 | 17.921 | 0.980 | 1.089 | 0.0 | 0.0 | 1.00 | 0.918 | 1.000 | 18.2 / 76.0 | 18.0 / 18.4 |
| synth_10k_s1 | dense R0 flat flag | 224 | 30.4 | 30.5 | 30.3 | 31.7 | 31.4 | 31.9 | 88.8 | 16.463 | 16.463 | 0.010 | 0.010 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.2 / 17.6 | 17.2 / 17.6 |
| synth_10k_s1 | dense R0 hnsw flag | 224 | 30.4 | 30.5 | 30.3 | 31.7 | 31.4 | 31.9 | 88.8 | 16.889 | 16.889 | 0.429 | 0.429 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 16.8 / 17.4 | 16.8 / 17.4 |
| synth_10k_s1 | dense R2(b=100) hnsw flag | 224 | 30.4 | 30.5 | 30.3 | 31.7 | 31.4 | 31.9 | 88.8 | 16.822 | 16.827 | 0.367 | 0.372 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 16.8 / 17.5 | 16.8 / 17.5 |
| synth_10k_s1 | dense R0 hnsw(rebuild=908) flag | 224 | 30.4 | 30.5 | 30.3 | 31.7 | 31.4 | 31.9 | 88.8 | 17.331 | 17.331 | 0.871 | 0.871 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 16.8 / 17.6 | 16.8 / 17.6 |
| synth_10k_s1 | hybrid R0 flat chase | 224 | 45.5 | 76.2 | 18.5 | 52.2 | 83.8 | 24.4 | 84.8 | 16.463 | 16.463 | 0.010 | 0.010 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.5 / 17.9 | 17.5 / 17.9 |
| synth_10k_s1 | hybrid R0 flat flag | 224 | 21.4 | 23.8 | 19.3 | 24.1 | 23.8 | 24.4 | 85.7 | 16.478 | 16.478 | 0.013 | 0.013 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.7 / 19.7 | 17.7 / 19.7 |
| synth_10k_s1 | hybrid R1 flat flag | 224 | 21.4 | 23.8 | 19.3 | 24.1 | 23.8 | 24.4 | 85.7 | 16.462 | 16.462 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.8 / 18.2 | 17.8 / 18.2 |
| synth_10k_s1 | hybrid R0 flat hide | 224 | 37.5 | 53.3 | 23.5 | 48.7 | 72.4 | 27.7 | 62.9 | 16.463 | 16.463 | 0.010 | 0.010 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.4 / 17.9 | 17.4 / 17.9 |
| synth_10k_s1 | summary_first R0 flat flag | 224 | 13.8 | 18.1 | 10.1 | 13.8 | 18.1 | 10.1 | 15.6 | 33.973 | 33.973 | 17.514 | 17.514 | 202.8 | 202.8 | 2.00 | 1.000 | 1.000 | 17.3 / 17.7 | 17.3 / 17.7 |
| synth_10k_s1 | summary_first R1 flat flag | 224 | 13.8 | 18.1 | 10.1 | 13.8 | 18.1 | 10.1 | 15.6 | 17.199 | 17.220 | 0.746 | 0.767 | 13.9 | 15.4 | 1.04 | 0.038 | 0.042 | 17.2 / 81.2 | 17.1 / 17.4 |
| synth_10k_s1 | summary_first R2(b=100) flat flag | 224 | 13.8 | 18.1 | 10.1 | 13.8 | 18.1 | 10.1 | 16.1 | 17.037 | 17.041 | 0.584 | 0.588 | 16.5 | 16.8 | 1.05 | 0.049 | 0.050 | 16.7 / 16.9 | 16.7 / 16.9 |
| synth_10k_s1 | summary_first R2(b=1000) flat flag | 224 | 12.5 | 17.1 | 8.4 | 12.5 | 17.1 | 8.4 | 15.6 | 16.530 | 16.547 | 0.077 | 0.094 | 13.2 | 15.2 | 1.04 | 0.036 | 0.041 | 16.8 / 17.0 | 16.8 / 17.0 |
| synth_10k_s1 | summary_first adaptive flat flag | 224 | 13.8 | 18.1 | 10.1 | 13.8 | 18.1 | 10.1 | 15.6 | 16.873 | 16.877 | 0.420 | 0.424 | 13.9 | 15.4 | 1.04 | 0.038 | 0.042 | 17.0 / 35.6 | 16.9 / 17.4 |
| synth_10k_s1 | bounded R0 flat flag | 224 | 21.4 | 23.8 | 19.3 | 22.8 | 24.8 | 21.0 | 85.7 | 17.513 | 17.513 | 1.054 | 1.054 | 0.0 | 0.0 | 1.00 | 1.000 | 1.000 | 17.7 / 18.1 | 17.7 / 18.1 |
| synth_10k_s1 | bounded R1 flat flag | 224 | 21.4 | 23.8 | 19.3 | 22.8 | 24.8 | 21.0 | 85.7 | 17.456 | 17.508 | 1.003 | 1.055 | 0.0 | 0.0 | 1.00 | 0.961 | 1.000 | 17.8 / 86.4 | 17.7 / 18.1 |
| synth_10k_s1 | bounded R2(b=100) flat flag | 224 | 21.4 | 23.8 | 19.3 | 22.8 | 24.8 | 21.0 | 85.7 | 17.479 | 17.492 | 1.025 | 1.039 | 0.0 | 0.0 | 1.00 | 0.989 | 1.000 | 17.7 / 18.1 | 17.7 / 18.1 |
| synth_10k_s1 | bounded R2(b=1000) flat flag | 224 | 21.4 | 23.8 | 19.3 | 22.3 | 23.8 | 21.0 | 85.7 | 17.384 | 17.540 | 0.931 | 1.087 | 0.0 | 0.0 | 1.00 | 0.880 | 1.000 | 17.7 / 18.0 | 17.7 / 18.0 |
| synth_10k_s1 | bounded adaptive flat flag | 224 | 21.4 | 23.8 | 19.3 | 22.8 | 24.8 | 21.0 | 85.7 | 17.457 | 17.509 | 1.003 | 1.055 | 0.0 | 0.0 | 1.00 | 0.961 | 1.000 | 17.9 / 86.2 | 17.7 / 18.1 |
| synth_10k_s2 | dense R0 flat flag | 220 | 28.6 | 23.9 | 34.0 | 30.0 | 26.5 | 34.0 | 90.9 | 16.869 | 16.869 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.4 / 19.2 | 18.4 / 19.2 |
| synth_10k_s2 | dense R0 hnsw flag | 220 | 28.6 | 23.9 | 34.0 | 30.0 | 26.5 | 34.0 | 90.9 | 17.308 | 17.308 | 0.442 | 0.442 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.8 / 18.7 | 17.8 / 18.7 |
| synth_10k_s2 | dense R2(b=100) hnsw flag | 220 | 28.6 | 23.9 | 34.0 | 30.0 | 26.5 | 34.0 | 90.9 | 17.241 | 17.244 | 0.380 | 0.384 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.5 / 18.5 | 17.5 / 18.5 |
| synth_10k_s2 | dense R0 hnsw(rebuild=926) flag | 220 | 28.6 | 23.9 | 34.0 | 30.0 | 26.5 | 34.0 | 90.9 | 17.721 | 17.721 | 0.856 | 0.856 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 17.7 / 18.6 | 17.7 / 18.6 |
| synth_10k_s2 | hybrid R0 flat chase | 220 | 56.8 | 80.3 | 30.1 | 60.5 | 87.2 | 30.1 | 82.3 | 16.868 | 16.868 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.8 / 19.6 | 18.8 / 19.6 |
| synth_10k_s2 | hybrid R0 flat flag | 220 | 23.2 | 17.1 | 30.1 | 23.6 | 17.9 | 30.1 | 84.5 | 16.894 | 16.894 | 0.014 | 0.014 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.9 / 22.5 | 18.9 / 22.5 |
| synth_10k_s2 | hybrid R1 flat flag | 220 | 23.2 | 17.1 | 30.1 | 23.6 | 17.9 | 30.1 | 84.5 | 16.868 | 16.868 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.9 / 19.6 | 18.9 / 19.6 |
| synth_10k_s2 | hybrid R0 flat hide | 220 | 39.1 | 44.4 | 33.0 | 52.7 | 69.2 | 34.0 | 55.0 | 16.868 | 16.868 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.9 / 19.6 | 18.9 / 19.6 |
| synth_10k_s2 | summary_first R0 flat flag | 220 | 14.5 | 19.7 | 8.7 | 14.5 | 19.7 | 8.7 | 13.6 | 34.180 | 34.180 | 17.312 | 17.312 | 209.2 | 209.2 | 2.00 | 1.000 | 1.000 | 18.0 / 18.5 | 18.0 / 18.5 |
| synth_10k_s2 | summary_first R1 flat flag | 220 | 14.1 | 19.7 | 7.8 | 14.1 | 19.7 | 7.8 | 13.6 | 17.629 | 17.643 | 0.771 | 0.785 | 13.7 | 15.3 | 1.04 | 0.037 | 0.041 | 17.8 / 86.4 | 17.6 / 18.3 |
| synth_10k_s2 | summary_first R2(b=100) flat flag | 220 | 14.1 | 18.8 | 8.7 | 14.1 | 18.8 | 8.7 | 13.6 | 17.329 | 17.333 | 0.472 | 0.475 | 16.6 | 16.8 | 1.05 | 0.049 | 0.049 | 16.7 / 17.3 | 16.7 / 17.3 |
| synth_10k_s2 | summary_first R2(b=1000) flat flag | 220 | 11.8 | 15.4 | 7.8 | 11.8 | 15.4 | 7.8 | 13.2 | 16.943 | 16.969 | 0.086 | 0.112 | 13.0 | 15.1 | 1.03 | 0.035 | 0.040 | 16.9 / 17.3 | 16.9 / 17.3 |
| synth_10k_s2 | summary_first adaptive flat flag | 220 | 14.1 | 19.7 | 7.8 | 14.1 | 19.7 | 7.8 | 13.6 | 17.260 | 17.265 | 0.402 | 0.407 | 13.7 | 15.3 | 1.04 | 0.037 | 0.041 | 17.1 / 35.7 | 17.0 / 17.3 |
| synth_10k_s2 | bounded R0 flat flag | 220 | 23.2 | 17.1 | 30.1 | 23.6 | 17.9 | 30.1 | 84.5 | 17.933 | 17.933 | 1.068 | 1.068 | 0.0 | 0.0 | 1.00 | 1.000 | 1.000 | 17.9 / 19.1 | 17.9 / 19.1 |
| synth_10k_s2 | bounded R1 flat flag | 220 | 23.2 | 17.1 | 30.1 | 23.6 | 17.9 | 30.1 | 84.5 | 17.858 | 17.922 | 1.000 | 1.065 | 0.0 | 0.0 | 1.00 | 0.952 | 1.000 | 18.2 / 79.5 | 17.8 / 19.2 |
| synth_10k_s2 | bounded R2(b=100) flat flag | 220 | 23.2 | 17.1 | 30.1 | 23.6 | 17.9 | 30.1 | 84.5 | 17.904 | 17.914 | 1.045 | 1.056 | 0.0 | 0.0 | 1.00 | 0.993 | 1.000 | 18.0 / 19.9 | 18.0 / 19.9 |
| synth_10k_s2 | bounded R2(b=1000) flat flag | 220 | 23.2 | 17.1 | 30.1 | 24.1 | 17.9 | 31.1 | 84.5 | 17.794 | 17.979 | 0.935 | 1.120 | 0.0 | 0.0 | 1.00 | 0.863 | 1.000 | 19.2 / 20.1 | 19.2 / 20.1 |
| synth_10k_s2 | bounded adaptive flat flag | 220 | 23.2 | 17.1 | 30.1 | 23.6 | 17.9 | 30.1 | 84.5 | 17.893 | 17.959 | 1.033 | 1.099 | 0.0 | 0.0 | 1.00 | 0.952 | 1.000 | 19.9 / 81.8 | 19.5 / 20.4 |
| synth_1m | dense R0 flat flag | 222 | 30.2 | 26.4 | 33.9 | 32.4 | 29.1 | 35.7 | 87.8 | 16.476 | 16.476 | 0.013 | 0.013 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 151.2 / 193.3 | 151.2 / 193.3 |
| synth_1m | dense R0 hnsw flag | 222 | 28.8 | 25.5 | 32.1 | 30.6 | 28.2 | 33.0 | 88.3 | 17.595 | 17.595 | 1.142 | 1.142 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 20.5 / 22.3 | 20.5 / 22.3 |
| synth_1m | dense R2(b=100) hnsw flag | 222 | 28.8 | 25.5 | 32.1 | 30.6 | 28.2 | 33.0 | 88.3 | 17.494 | 17.494 | 1.051 | 1.052 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 19.5 / 20.7 | 19.5 / 20.7 |
| synth_1m | dense R0 hnsw(rebuild=91128) flag | 222 | 29.3 | 26.4 | 32.1 | 31.1 | 29.1 | 33.0 | 88.3 | 18.777 | 18.777 | 2.322 | 2.322 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 20.1 / 21.3 | 20.1 / 21.3 |
| synth_1m | hybrid R0 flat flag | 222 | 18.5 | 17.3 | 19.6 | 18.5 | 17.3 | 19.6 | 90.5 | 16.452 | 16.452 | 0.009 | 0.009 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 157.6 / 196.8 | 157.6 / 196.8 |
| synth_1m | summary_first R1 flat flag | 222 | 1.4 | 0.9 | 1.8 | 1.4 | 0.9 | 1.8 | 4.1 | 16.588 | 16.588 | 0.147 | 0.147 | 14.7 | 15.5 | 1.00 | 0.000 | 0.000 | 54.9 / 803.9 | 53.7 / 65.0 |
| synth_1m | bounded R0 hnsw flag | 222 | 18.5 | 17.3 | 19.6 | 18.5 | 17.3 | 19.6 | 89.6 | 18.473 | 18.473 | 2.016 | 2.016 | 0.0 | 0.0 | 1.00 | 1.000 | 1.000 | 30.5 / 63.9 | 30.5 / 63.9 |
| synth_50k | dense R0 hnsw flag | 215 | 26.0 | 17.3 | 33.3 | 27.4 | 17.3 | 35.9 | 90.2 | 16.986 | 16.986 | 0.635 | 0.635 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 18.4 / 19.0 | 18.4 / 19.0 |
| synth_50k | hybrid R0 flat flag | 215 | 18.1 | 13.3 | 22.2 | 20.0 | 14.3 | 24.8 | 88.4 | 16.373 | 16.373 | 0.013 | 0.013 | 0.0 | 0.0 | 1.00 | 0.000 | 0.000 | 23.9 / 27.2 | 23.9 / 27.2 |
| synth_50k | summary_first R0 flat flag | 215 | 5.1 | 5.1 | 5.1 | 5.1 | 5.1 | 5.1 | 4.2 | 32.602 | 32.602 | 16.250 | 16.250 | 962.4 | 962.4 | 2.00 | 1.000 | 1.000 | 20.4 / 23.6 | 20.4 / 23.6 |
| synth_50k | bounded R0 flat flag | 215 | 18.1 | 13.3 | 22.2 | 18.1 | 13.3 | 22.2 | 88.4 | 23.290 | 23.290 | 6.927 | 6.927 | 0.0 | 0.0 | 1.00 | 1.000 | 1.000 | 25.3 / 27.5 | 25.3 / 27.5 |

n = scored questions (explicit + implicit last change). "+outstanding" adds the refresh work a deferred policy had not done when the stream ended. "deferrable" = vector-index commit + summaries + links; "refresh ops" = session summaries rebuilt + notes whose semantic links were computed (a count, so it does not depend on the machine or on timing noise). Embedding cost per update is measured when computed live and charged at that measured cost when the embedding comes from the cache (see section 4 for which run measured it).

## 2. H4: deferred policy vs eager (within 2 points of R0 freshness, at least 40% less work)

| dataset | run | ΔF@5 pts | ΔF@20 pts | rankings changed | top-5 / top-20 changed | F@5 gained / lost | F@20 gained / lost | all ms −% (done / +outstanding) | deferrable ms −% | refresh ops −% | verdict F@5 | verdict F@5 (+outstanding) | verdict F@20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| synth_100k | dense R2(b=100) hnsw flag | +0.0 | +0.0 | 1 / 400 | 0 / 1 | 0 / 0 | 0 / 0 | 0.1 / 0.1 | 2.0 / 2.0 | — / — | fail / fail / n/a † | fail / fail / n/a † | fail / fail / n/a |
| synth_100k | hybrid R1 flat flag | +0.0 | +0.0 | 0 / 400 | 0 / 0 | 0 / 0 | 0 / 0 | 0.2 / 0.2 | 37.6 / 37.6 | — / — | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing |
| synth_100k | summary_first R1 flat flag | +0.0 | +0.0 | 73 / 400 | 61 / 73 | 0 / 0 | 0 / 0 | 50.3 / 50.3 | 99.2 / 99.2 | 99.6 / 99.6 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_100k | summary_first R2(b=100) flat flag | +0.0 | +0.0 | 20 / 400 | 18 / 20 | 0 / 0 | 0 / 0 | 50.0 / 49.9 | 98.6 / 98.6 | 98.6 / 98.6 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_100k | summary_first R2(b=1000) flat flag | +0.0 | +0.0 | 35 / 400 | 32 / 35 | 0 / 0 | 0 / 0 | 50.4 / 50.4 | 99.4 / 99.4 | 99.5 / 99.5 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_100k | summary_first adaptive flat flag | +0.0 | +0.0 | 73 / 400 | 61 / 73 | 0 / 0 | 0 / 0 | 50.5 / 50.5 | 99.7 / 99.7 | 99.6 / 99.6 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_100k | bounded R1 flat flag | +0.0 | +0.0 | 10 / 400 | 0 / 7 | 0 / 0 | 0 / 0 | 0.4 / -1.9 | 0.6 / -4.5 | 3.8 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_100k | bounded R2(b=100) flat flag | +0.0 | +0.0 | 2 / 400 | 0 / 2 | 0 / 0 | 0 / 0 | -1.0 / -1.1 | -2.5 / -2.5 | 0.0 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_100k | bounded R2(b=1000) flat flag | +0.0 | +0.0 | 7 / 400 | 0 / 7 | 0 / 0 | 0 / 0 | -0.6 / -1.3 | -1.6 / -3.1 | 1.1 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_100k | bounded adaptive flat flag | +0.0 | +0.0 | 6 / 400 | 0 / 5 | 0 / 0 | 0 / 0 | -0.2 / -1.5 | -0.6 / -3.5 | 2.1 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_100k_s1 | dense R2(b=100) hnsw flag | +0.0 | +0.0 | 0 / 400 | 0 / 0 | 0 / 0 | 0 / 0 | 0.4 / 0.4 | 8.4 / 8.3 | — / — | fail / fail / n/a † | fail / fail / n/a † | fail / fail / n/a † |
| synth_100k_s1 | hybrid R1 flat flag | +0.0 | +0.0 | 0 / 400 | 0 / 0 | 0 / 0 | 0 / 0 | 0.1 / 0.1 | 27.9 / 27.9 | — / — | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing |
| synth_100k_s1 | summary_first R1 flat flag | +0.0 | +0.0 | 99 / 400 | 86 / 99 | 0 / 0 | 0 / 0 | 49.4 / 49.4 | 99.4 / 99.4 | 99.6 / 99.6 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_100k_s1 | summary_first R2(b=100) flat flag | +0.0 | +0.0 | 15 / 400 | 13 / 15 | 0 / 0 | 0 / 0 | 49.0 / 49.0 | 98.6 / 98.6 | 98.6 / 98.6 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_100k_s1 | bounded R1 flat flag | +0.0 | +0.0 | 17 / 400 | 0 / 17 | 0 / 0 | 0 / 0 | 3.6 / 0.4 | 7.8 / 0.7 | 5.5 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_100k_s1 | bounded R2(b=100) flat flag | +0.0 | +0.0 | 1 / 400 | 0 / 1 | 0 / 0 | 0 / 0 | 0.2 / 0.1 | 0.2 / 0.1 | 0.1 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_100k_s2 | dense R2(b=100) hnsw flag | +0.0 | +0.0 | 2 / 400 | 2 / 2 | 0 / 0 | 0 / 0 | 0.3 / 0.3 | 6.5 / 6.3 | — / — | fail / fail / n/a | fail / fail / n/a | fail / fail / n/a |
| synth_100k_s2 | hybrid R1 flat flag | +0.0 | +0.0 | 0 / 400 | 0 / 0 | 0 / 0 | 0 / 0 | 0.1 / 0.1 | 28.4 / 28.4 | — / — | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing |
| synth_100k_s2 | summary_first R1 flat flag | -0.4 | -0.4 | 92 / 400 | 79 / 92 | 0 / 1 | 0 / 1 | 49.8 / 49.8 | 98.6 / 98.6 | 99.6 / 99.6 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_100k_s2 | summary_first R2(b=100) flat flag | +0.0 | +0.0 | 18 / 400 | 14 / 18 | 0 / 0 | 0 / 0 | 49.7 / 49.7 | 98.4 / 98.4 | 98.6 / 98.6 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_100k_s2 | bounded R1 flat flag | +0.0 | +0.0 | 13 / 400 | 0 / 11 | 0 / 0 | 0 / 0 | 1.7 / -0.7 | 3.5 / -1.7 | 4.0 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_100k_s2 | bounded R2(b=100) flat flag | +0.0 | +0.0 | 1 / 400 | 0 / 1 | 0 / 0 | 0 / 0 | 0.3 / 0.2 | 0.5 / 0.3 | 0.2 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k | dense R2(b=100) hnsw flag | +0.0 | +0.0 | 2 / 400 | 0 / 2 | 0 / 0 | 0 / 0 | 0.2 / 0.2 | 6.5 / 5.7 | — / — | fail / fail / n/a † | fail / fail / n/a † | fail / fail / n/a |
| synth_10k | hybrid R1 flat flag | +0.0 | +0.0 | 0 / 400 | 0 / 0 | 0 / 0 | 0 / 0 | 0.1 / 0.1 | 26.9 / 26.9 | — / — | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing |
| synth_10k | summary_first R1 flat flag | +0.0 | +0.0 | 82 / 400 | 68 / 81 | 1 / 1 | 1 / 1 | 48.5 / 48.4 | 95.7 / 95.6 | 96.4 / 95.8 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_10k | summary_first R2(b=100) flat flag | +0.0 | +0.0 | 38 / 400 | 32 / 35 | 1 / 1 | 1 / 1 | 49.0 / 48.9 | 96.7 / 96.6 | 95.0 / 95.0 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_10k | summary_first R2(b=1000) flat flag | -0.9 | -0.9 | 137 / 400 | 119 / 136 | 3 / 5 | 3 / 5 | 49.8 / 49.7 | 98.3 / 98.1 | 96.3 / 95.9 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_10k | summary_first adaptive flat flag | +0.0 | +0.0 | 82 / 400 | 68 / 81 | 1 / 1 | 1 / 1 | 49.4 / 49.4 | 97.6 / 97.6 | 96.4 / 95.8 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_10k | bounded R1 flat flag | +0.0 | +0.0 | 28 / 400 | 0 / 25 | 0 / 0 | 0 / 0 | 0.6 / 0.0 | 9.9 / -0.1 | 8.2 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k | bounded R2(b=100) flat flag | +0.0 | +0.0 | 15 / 400 | 0 / 15 | 0 / 0 | 0 / 0 | 0.2 / 0.1 | 2.7 / 1.8 | 0.7 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k | bounded R2(b=1000) flat flag | +0.0 | +0.0 | 126 / 400 | 0 / 115 | 0 / 0 | 0 / 0 | 0.7 / -0.1 | 11.7 / -2.7 | 11.7 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k | bounded adaptive flat flag | +0.0 | +0.0 | 28 / 400 | 0 / 25 | 0 / 0 | 0 / 0 | 0.6 / 0.0 | 9.8 / -0.2 | 8.2 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k_s1 | dense R2(b=100) hnsw flag | +0.0 | +0.0 | 1 / 400 | 0 / 1 | 0 / 0 | 0 / 0 | 0.4 / 0.4 | 14.3 / 13.3 | — / — | fail / fail / n/a † | fail / fail / n/a † | fail / fail / n/a |
| synth_10k_s1 | hybrid R1 flat flag | +0.0 | +0.0 | 0 / 400 | 0 / 0 | 0 / 0 | 0 / 0 | 0.1 / 0.1 | 29.8 / 29.8 | — / — | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing |
| synth_10k_s1 | summary_first R1 flat flag | +0.0 | +0.0 | 64 / 400 | 51 / 62 | 0 / 0 | 0 / 0 | 49.4 / 49.3 | 95.7 / 95.6 | 96.2 / 95.8 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_10k_s1 | summary_first R2(b=100) flat flag | +0.0 | +0.0 | 29 / 400 | 24 / 29 | 0 / 0 | 0 / 0 | 49.9 / 49.8 | 96.7 / 96.6 | 95.1 / 95.0 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_10k_s1 | summary_first R2(b=1000) flat flag | -1.3 | -1.3 | 142 / 400 | 126 / 140 | 0 / 3 | 0 / 3 | 51.3 / 51.3 | 99.6 / 99.5 | 96.4 / 95.9 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_10k_s1 | summary_first adaptive flat flag | +0.0 | +0.0 | 64 / 400 | 51 / 62 | 0 / 0 | 0 / 0 | 50.3 / 50.3 | 97.6 / 97.6 | 96.2 / 95.8 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_10k_s1 | bounded R1 flat flag | +0.0 | +0.0 | 22 / 400 | 0 / 18 | 0 / 0 | 0 / 0 | 0.3 / 0.0 | 4.9 / -0.0 | 3.9 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k_s1 | bounded R2(b=100) flat flag | +0.0 | +0.0 | 16 / 400 | 0 / 14 | 0 / 0 | 0 / 0 | 0.2 / 0.1 | 2.8 / 1.5 | 1.1 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k_s1 | bounded R2(b=1000) flat flag | +0.0 | -0.4 | 114 / 400 | 0 / 104 | 0 / 0 | 0 / 1 | 0.7 / -0.2 | 11.7 / -3.1 | 12.0 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k_s1 | bounded adaptive flat flag | +0.0 | +0.0 | 22 / 400 | 0 / 18 | 0 / 0 | 0 / 0 | 0.3 / 0.0 | 4.8 / -0.1 | 3.9 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k_s2 | dense R2(b=100) hnsw flag | +0.0 | +0.0 | 3 / 400 | 0 / 3 | 0 / 0 | 0 / 0 | 0.4 / 0.4 | 13.9 / 13.1 | — / — | fail / fail / n/a † | fail / fail / n/a † | fail / fail / n/a |
| synth_10k_s2 | hybrid R1 flat flag | +0.0 | +0.0 | 0 / 400 | 0 / 0 | 0 / 0 | 0 / 0 | 0.2 / 0.2 | 35.7 / 35.7 | — / — | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing |
| synth_10k_s2 | summary_first R1 flat flag | -0.5 | -0.5 | 69 / 400 | 58 / 68 | 0 / 1 | 0 / 1 | 48.4 / 48.4 | 95.5 / 95.5 | 96.3 / 95.9 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_10k_s2 | summary_first R2(b=100) flat flag | -0.5 | -0.5 | 26 / 400 | 25 / 25 | 0 / 1 | 0 / 1 | 49.3 / 49.3 | 97.3 / 97.3 | 95.1 / 95.1 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_10k_s2 | summary_first R2(b=1000) flat flag | -2.7 | -2.7 | 131 / 400 | 115 / 129 | 1 / 7 | 1 / 7 | 50.4 / 50.4 | 99.5 / 99.4 | 96.5 / 96.0 | fail / fail / fail | fail / fail / fail | fail / fail / fail |
| synth_10k_s2 | summary_first adaptive flat flag | -0.5 | -0.5 | 69 / 400 | 58 / 68 | 0 / 1 | 0 / 1 | 49.5 / 49.5 | 97.7 / 97.6 | 96.3 / 95.9 | pass / pass / pass | pass / pass / pass | pass / pass / pass |
| synth_10k_s2 | bounded R1 flat flag | +0.0 | +0.0 | 29 / 400 | 0 / 21 | 0 / 0 | 0 / 0 | 0.4 / 0.1 | 6.4 / 0.4 | 4.8 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k_s2 | bounded R2(b=100) flat flag | +0.0 | +0.0 | 14 / 400 | 0 / 9 | 0 / 0 | 0 / 0 | 0.2 / 0.1 | 2.2 / 1.2 | 0.7 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k_s2 | bounded R2(b=1000) flat flag | +0.0 | +0.5 | 128 / 400 | 0 / 109 | 0 / 0 | 1 / 0 | 0.8 / -0.3 | 12.5 / -4.8 | 13.7 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_10k_s2 | bounded adaptive flat flag | +0.0 | +0.0 | 29 / 400 | 0 / 21 | 0 / 0 | 0 / 0 | 0.2 / -0.1 | 3.3 / -2.9 | 4.8 / 0.0 | fail / fail / fail † | fail / fail / fail † | fail / fail / fail |
| synth_1m | dense R2(b=100) hnsw flag | +0.0 | +0.0 | 0 / 400 | 0 / 0 | 0 / 0 | 0 / 0 | 0.6 / 0.6 | 7.9 / 7.9 | — / — | fail / fail / n/a † | fail / fail / n/a † | fail / fail / n/a † |

Each verdict cell reads *all ms / deferrable ms / refresh ops*: the criterion applied with the work reduction measured on every maintenance millisecond, on the deferrable milliseconds only, and on the count of refresh operations. Work reductions are given as *done during the stream / with outstanding work added*. "rankings changed" counts questions whose ranked list differs from the R0 run of the same plan.

† the top-k lists are identical to R0 on every question, so Freshness@k cannot differ: that freshness tie is by construction and the verdict rests on the work reduction alone. For one_hop and bounded this always holds at k=5, because their first five results are the hybrid anchors, which no link refresh changes; read their F@20 column.

### Pooled over seeds (mean ± sd)

| family | run | seeds | ΔF@5 pts | ΔF@20 pts | all ms −% | deferrable ms −% | refresh ops −% | verdict F@5 on means | verdict F@20 on means | F@5, all ms, per seed |
|---|---|---|---|---|---|---|---|---|---|---|
| synth_100k | dense R2(b=100) hnsw flag | 3 | +0.0 ± 0.0 | +0.0 ± 0.0 | 0.3 ± 0.2 | 5.6 ± 3.3 | — ± — | fail / fail / n/a | fail / fail / n/a | fail, fail, fail |
| synth_100k | hybrid R1 flat flag | 3 | +0.0 ± 0.0 | +0.0 ± 0.0 | 0.1 ± 0.0 | 31.3 ± 5.5 | — ± — | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing | n/a, n/a, n/a |
| synth_100k | summary_first R1 flat flag | 3 | -0.1 ± 0.3 | -0.1 ± 0.3 | 49.8 ± 0.4 | 99.1 ± 0.4 | 99.6 ± 0.0 | pass / pass / pass | pass / pass / pass | pass, pass, pass |
| synth_100k | summary_first R2(b=100) flat flag | 3 | +0.0 ± 0.0 | +0.0 ± 0.0 | 49.6 ± 0.5 | 98.5 ± 0.1 | 98.6 ± 0.0 | pass / pass / pass | pass / pass / pass | pass, pass, pass |
| synth_100k | bounded R1 flat flag | 3 | +0.0 ± 0.0 | +0.0 ± 0.0 | 1.9 ± 1.6 | 4.0 ± 3.6 | 4.5 ± 0.9 | fail / fail / fail † | fail / fail / fail | fail, fail, fail |
| synth_100k | bounded R2(b=100) flat flag | 3 | +0.0 ± 0.0 | +0.0 ± 0.0 | -0.2 ± 0.7 | -0.6 ± 1.7 | 0.1 ± 0.1 | fail / fail / fail † | fail / fail / fail | fail, fail, fail |
| synth_10k | dense R2(b=100) hnsw flag | 3 | +0.0 ± 0.0 | +0.0 ± 0.0 | 0.3 ± 0.1 | 11.6 ± 4.4 | — ± — | fail / fail / n/a † | fail / fail / n/a | fail, fail, fail |
| synth_10k | hybrid R1 flat flag | 3 | +0.0 ± 0.0 | +0.0 ± 0.0 | 0.1 ± 0.0 | 30.8 ± 4.5 | — ± — | n/a: the plan has no deferred component, the policy changes nothing | n/a: the plan has no deferred component, the policy changes nothing | n/a, n/a, n/a |
| synth_10k | summary_first R1 flat flag | 3 | -0.2 ± 0.3 | -0.2 ± 0.3 | 48.8 ± 0.5 | 95.7 ± 0.1 | 96.3 ± 0.1 | pass / pass / pass | pass / pass / pass | pass, pass, pass |
| synth_10k | summary_first R2(b=100) flat flag | 3 | -0.2 ± 0.3 | -0.2 ± 0.3 | 49.4 ± 0.5 | 96.9 ± 0.4 | 95.1 ± 0.0 | pass / pass / pass | pass / pass / pass | pass, pass, pass |
| synth_10k | summary_first R2(b=1000) flat flag | 3 | -1.6 ± 1.0 | -1.6 ± 1.0 | 50.5 ± 0.8 | 99.1 ± 0.7 | 96.4 ± 0.1 | pass / pass / pass | pass / pass / pass | pass, pass, fail |
| synth_10k | summary_first adaptive flat flag | 3 | -0.2 ± 0.3 | -0.2 ± 0.3 | 49.8 ± 0.5 | 97.6 ± 0.0 | 96.3 ± 0.1 | pass / pass / pass | pass / pass / pass | pass, pass, pass |
| synth_10k | bounded R1 flat flag | 3 | +0.0 ± 0.0 | +0.0 ± 0.0 | 0.5 ± 0.2 | 7.0 ± 2.6 | 5.7 ± 2.3 | fail / fail / fail † | fail / fail / fail | fail, fail, fail |
| synth_10k | bounded R2(b=100) flat flag | 3 | +0.0 ± 0.0 | +0.0 ± 0.0 | 0.2 ± 0.0 | 2.5 ± 0.3 | 0.8 ± 0.2 | fail / fail / fail † | fail / fail / fail | fail, fail, fail |
| synth_10k | bounded R2(b=1000) flat flag | 3 | +0.0 ± 0.0 | +0.0 ± 0.5 | 0.8 ± 0.0 | 12.0 ± 0.4 | 12.5 ± 1.0 | fail / fail / fail † | fail / fail / fail | fail, fail, fail |
| synth_10k | bounded adaptive flat flag | 3 | +0.0 ± 0.0 | +0.0 ± 0.0 | 0.4 ± 0.2 | 6.0 ± 3.4 | 5.7 ± 2.3 | fail / fail / fail † | fail / fail / fail | fail, fail, fail |

Pooled work reductions are for the work done during the stream (outstanding work not added).

## 3. H5: HNSW recall@10 against brute force as updates are fed

*synth_100k*

| updates fed | dense R0 hnsw flag | dense R2(b=100) hnsw flag | dense R0 hnsw(rebuild=9102) flag |
|---|---|---|---|
| 0 | 0.8450 | 0.8450 | 0.8450 |
| 4,551 | 0.8235 | 0.8350 | 0.8235 |
| 9,102 | 0.7966 | 0.8093 | 0.7982 |
| 13,653 | 0.8305 | 0.8082 | 0.8338 |
| 18,204 | 0.8134 | 0.8157 | 0.8142 |
| 22,755 | 0.8128 | 0.8085 | 0.8072 |
| 27,306 | 0.7998 | 0.8283 | 0.8040 |
| 31,857 | 0.8144 | 0.8163 | 0.8161 |
| 36,408 | 0.7980 | 0.7966 | 0.7785 |
| 40,959 | 0.8101 | 0.8037 | 0.7870 |
| 45,510 | 0.7865 | 0.7913 | 0.7816 |

| run | first | last | min | change first→last (pts) | rebuilds | gap to fresh build: mean (pts) | worst (pts) | checkpoints | search ms/query (last) |
|---|---|---|---|---|---|---|---|---|---|
| dense R0 hnsw flag | 0.8450 | 0.7865 | 0.7865 | -5.85 | 0 | +0.36 | -0.42 | 5 | 0.065 |
| dense R2(b=100) hnsw flag | 0.8450 | 0.7913 | 0.7913 | -5.37 | 0 | — | — | 0 | 0.068 |
| dense R0 hnsw(rebuild=9102) flag | 0.8450 | 0.7816 | 0.7785 | -6.34 | 5 | — | — | — | 0.066 |

*synth_100k_s1*

| updates fed | dense R0 hnsw flag | dense R2(b=100) hnsw flag | dense R0 hnsw(rebuild=9086) flag |
|---|---|---|---|
| 0 | 0.7843 | 0.7843 | 0.7843 |
| 4,543 | 0.7931 | 0.7607 | 0.7931 |
| 9,086 | 0.7678 | 0.7452 | 0.7990 |
| 13,629 | 0.7633 | 0.7533 | 0.8063 |
| 18,172 | 0.7590 | 0.7639 | 0.7956 |
| 22,715 | 0.7598 | 0.7443 | 0.7931 |
| 27,258 | 0.7449 | 0.7491 | 0.7573 |
| 31,801 | 0.7449 | 0.7252 | 0.7608 |
| 36,344 | 0.7698 | 0.7319 | 0.7905 |
| 40,887 | 0.7421 | 0.7578 | 0.7625 |
| 45,430 | 0.7462 | 0.7589 | 0.7683 |

| run | first | last | min | change first→last (pts) | rebuilds | gap to fresh build: mean (pts) | worst (pts) | checkpoints | search ms/query (last) |
|---|---|---|---|---|---|---|---|---|---|
| dense R0 hnsw flag | 0.7843 | 0.7462 | 0.7421 | -3.81 | 0 | -2.46 | -3.66 | 5 | 0.068 |
| dense R2(b=100) hnsw flag | 0.7843 | 0.7589 | 0.7252 | -2.54 | 0 | — | — | 0 | 0.065 |
| dense R0 hnsw(rebuild=9086) flag | 0.7843 | 0.7683 | 0.7573 | -1.60 | 5 | — | — | — | 0.069 |

*synth_100k_s2*

| updates fed | dense R0 hnsw flag | dense R2(b=100) hnsw flag | dense R0 hnsw(rebuild=9098) flag |
|---|---|---|---|
| 0 | 0.7980 | 0.7980 | 0.7980 |
| 4,549 | 0.7802 | 0.7719 | 0.7802 |
| 9,098 | 0.7406 | 0.7869 | 0.7703 |
| 13,647 | 0.7846 | 0.7724 | 0.7977 |
| 18,196 | 0.7472 | 0.7852 | 0.7585 |
| 22,745 | 0.7476 | 0.7638 | 0.7665 |
| 27,294 | 0.7759 | 0.7653 | 0.7863 |
| 31,843 | 0.7564 | 0.7712 | 0.7761 |
| 36,392 | 0.7622 | 0.7612 | 0.7604 |
| 40,941 | 0.7600 | 0.7473 | 0.7547 |
| 45,490 | 0.7819 | 0.7376 | 0.7886 |

| run | first | last | min | change first→last (pts) | rebuilds | gap to fresh build: mean (pts) | worst (pts) | checkpoints | search ms/query (last) |
|---|---|---|---|---|---|---|---|---|---|
| dense R0 hnsw flag | 0.7980 | 0.7819 | 0.7406 | -1.61 | 0 | -1.13 | -2.97 | 5 | 0.067 |
| dense R2(b=100) hnsw flag | 0.7980 | 0.7376 | 0.7376 | -6.04 | 0 | — | — | 0 | 0.064 |
| dense R0 hnsw(rebuild=9098) flag | 0.7980 | 0.7886 | 0.7547 | -0.94 | 5 | — | — | — | 0.067 |

*synth_10k*

| updates fed | dense R0 hnsw flag | dense R2(b=100) hnsw flag | dense R0 hnsw(rebuild=906) flag |
|---|---|---|---|
| 0 | 0.8723 | 0.8723 | 0.8723 |
| 453 | 0.9026 | 0.9106 | 0.9026 |
| 906 | 0.8661 | 0.8706 | 0.8764 |
| 1,359 | 0.8636 | 0.8618 | 0.8789 |
| 1,812 | 0.8665 | 0.8597 | 0.8679 |
| 2,265 | 0.8515 | 0.8452 | 0.8546 |
| 2,718 | 0.8543 | 0.8571 | 0.8598 |
| 3,171 | 0.8719 | 0.8505 | 0.8762 |
| 3,624 | 0.8407 | 0.8534 | 0.8458 |
| 4,077 | 0.8790 | 0.8596 | 0.8793 |
| 4,530 | 0.8514 | 0.8602 | 0.8487 |

| run | first | last | min | change first→last (pts) | rebuilds | gap to fresh build: mean (pts) | worst (pts) | checkpoints | search ms/query (last) |
|---|---|---|---|---|---|---|---|---|---|
| dense R0 hnsw flag | 0.8723 | 0.8514 | 0.8407 | -2.09 | 0 | -0.39 | -1.03 | 5 | 0.028 |
| dense R2(b=100) hnsw flag | 0.8723 | 0.8602 | 0.8452 | -1.21 | 0 | — | — | 0 | 0.028 |
| dense R0 hnsw(rebuild=906) flag | 0.8723 | 0.8487 | 0.8458 | -2.36 | 5 | — | — | — | 0.029 |

*synth_10k_s1*

| updates fed | dense R0 hnsw flag | dense R2(b=100) hnsw flag | dense R0 hnsw(rebuild=908) flag |
|---|---|---|---|
| 0 | 0.8989 | 0.8989 | 0.8989 |
| 454 | 0.9433 | 0.9382 | 0.9433 |
| 908 | 0.9106 | 0.8960 | 0.9136 |
| 1,362 | 0.8968 | 0.8850 | 0.8970 |
| 1,816 | 0.8997 | 0.9007 | 0.9018 |
| 2,270 | 0.8752 | 0.8905 | 0.8742 |
| 2,724 | 0.8862 | 0.8751 | 0.8848 |
| 3,178 | 0.8854 | 0.8743 | 0.8846 |
| 3,632 | 0.8715 | 0.8836 | 0.8716 |
| 4,086 | 0.8955 | 0.8810 | 0.8856 |
| 4,540 | 0.8755 | 0.8616 | 0.8759 |

| run | first | last | min | change first→last (pts) | rebuilds | gap to fresh build: mean (pts) | worst (pts) | checkpoints | search ms/query (last) |
|---|---|---|---|---|---|---|---|---|---|
| dense R0 hnsw flag | 0.8989 | 0.8755 | 0.8715 | -2.34 | 0 | -0.08 | -0.30 | 5 | 0.030 |
| dense R2(b=100) hnsw flag | 0.8989 | 0.8616 | 0.8616 | -3.73 | 0 | — | — | 0 | 0.029 |
| dense R0 hnsw(rebuild=908) flag | 0.8989 | 0.8759 | 0.8716 | -2.30 | 5 | — | — | — | 0.031 |

*synth_10k_s2*

| updates fed | dense R0 hnsw flag | dense R2(b=100) hnsw flag | dense R0 hnsw(rebuild=926) flag |
|---|---|---|---|
| 0 | 0.9070 | 0.9070 | 0.9070 |
| 463 | 0.9328 | 0.9427 | 0.9328 |
| 926 | 0.8973 | 0.9086 | 0.9040 |
| 1,389 | 0.9012 | 0.9026 | 0.8982 |
| 1,852 | 0.8967 | 0.8920 | 0.8978 |
| 2,315 | 0.8958 | 0.8863 | 0.8926 |
| 2,778 | 0.8934 | 0.8849 | 0.8758 |
| 3,241 | 0.8755 | 0.8696 | 0.8516 |
| 3,704 | 0.8674 | 0.8776 | 0.8705 |
| 4,167 | 0.8693 | 0.8750 | 0.8580 |
| 4,630 | 0.8752 | 0.8580 | 0.8707 |

| run | first | last | min | change first→last (pts) | rebuilds | gap to fresh build: mean (pts) | worst (pts) | checkpoints | search ms/query (last) |
|---|---|---|---|---|---|---|---|---|---|
| dense R0 hnsw flag | 0.9070 | 0.8752 | 0.8674 | -3.18 | 0 | +0.22 | -0.67 | 5 | 0.029 |
| dense R2(b=100) hnsw flag | 0.9070 | 0.8580 | 0.8580 | -4.90 | 0 | — | — | 0 | 0.030 |
| dense R0 hnsw(rebuild=926) flag | 0.9070 | 0.8707 | 0.8516 | -3.63 | 5 | — | — | — | 0.028 |

*synth_1m*

| updates fed | dense R0 hnsw flag | dense R2(b=100) hnsw flag | dense R0 hnsw(rebuild=91128) flag | bounded R0 hnsw flag |
|---|---|---|---|---|
| 0 | 0.7369 | 0.7369 | 0.7369 | 0.7369 |
| 45,564 | 0.7352 | 0.7132 | 0.7352 | 0.7352 |
| 91,128 | 0.7327 | 0.7108 | 0.7486 | 0.7327 |
| 136,692 | 0.7095 | 0.7267 | 0.7326 | 0.7095 |
| 182,256 | 0.7001 | 0.7065 | 0.7115 | 0.7001 |
| 227,820 | 0.6953 | 0.6899 | 0.7257 | 0.6953 |
| 273,384 | 0.6899 | 0.7030 | 0.7202 | 0.6899 |
| 318,948 | 0.6957 | 0.7108 | 0.7143 | 0.6957 |
| 364,512 | 0.7146 | 0.6976 | 0.7353 | 0.7146 |
| 410,076 | 0.7069 | 0.6878 | 0.7263 | 0.7069 |
| 455,640 | 0.7074 | 0.7059 | 0.7376 | 0.7074 |

| run | first | last | min | change first→last (pts) | rebuilds | gap to fresh build: mean (pts) | worst (pts) | checkpoints | search ms/query (last) |
|---|---|---|---|---|---|---|---|---|---|
| dense R0 hnsw flag | 0.7369 | 0.7074 | 0.6899 | -2.95 | 0 | -2.17 | -3.03 | 5 | 0.108 |
| dense R2(b=100) hnsw flag | 0.7369 | 0.7059 | 0.6878 | -3.10 | 0 | — | — | 0 | 0.106 |
| dense R0 hnsw(rebuild=91128) flag | 0.7369 | 0.7376 | 0.7115 | +0.07 | 5 | — | — | — | 0.107 |
| bounded R0 hnsw flag | 0.7369 | 0.7074 | 0.6899 | -2.95 | 0 | -2.17 | -3.03 | 5 | 0.109 |

*synth_50k*

| updates fed | dense R0 hnsw flag |
|---|---|
| 0 | 0.8116 |
| 2,282 | 0.8384 |
| 4,564 | 0.8133 |
| 6,846 | 0.8176 |
| 9,128 | 0.7912 |
| 11,410 | 0.7969 |
| 13,692 | 0.7919 |
| 15,974 | 0.8007 |
| 18,256 | 0.8026 |
| 20,538 | 0.7762 |
| 22,820 | 0.7974 |

| run | first | last | min | change first→last (pts) | rebuilds | gap to fresh build: mean (pts) | worst (pts) | checkpoints | search ms/query (last) |
|---|---|---|---|---|---|---|---|---|---|
| dense R0 hnsw flag | 0.8116 | 0.7974 | 0.7762 | -1.42 | 0 | — | — | — | 0.050 |

Probes are perturbed corpus rows (1,000 per checkpoint, drawn from the notes live at that point). Recall against brute force also moves with corpus size, so the first-to-last change is not ageing by itself. "Gap to fresh build" is the run's recall minus that of the most often rebuilt run of the same dataset at the checkpoints where that run's graph had just been rebuilt from scratch (same notes, new graph): a negative gap is recall lost to incremental insertion. Nothing is ever deleted from the graph in these streams (corrections are new notes), so this measures insert-only ageing.

## 4. Scaling (R0 runs, version policy `flag`)

| dataset | run | notes at end | build s | of which base embedding (batch, live) s | embedding source | embed ms / update note | work ms/upd | insert p50 / p95 ms | retrieval p50 / p95 ms | RSS MB at stream end | embedding matrix MB | full rebuild s | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| synth_10k | dense R0 flat flag | 10,000 | 0.1 | (cached) | cache | 16.82 | 16.841 | 16.84 / 16.85 | 17.5 / 18.0 | 2310 | 39 | 0.1 | 8 |
| synth_10k_s1 | dense R0 flat flag | 10,000 | 0.1 | (cached) | cache | 16.44 | 16.463 | 16.46 / 16.48 | 17.2 / 17.6 | 2342 | 39 | 0.0 | 8 |
| synth_10k_s2 | dense R0 flat flag | 10,000 | 0.1 | (cached) | cache | 16.85 | 16.869 | 16.87 / 16.89 | 18.4 / 19.2 | 2105 | 39 | 0.1 | 9 |
| synth_100k | dense R0 flat flag | 100,000 | 0.7 | (cached) | cache | 17.08 | 17.101 | 17.10 / 17.11 | 31.2 / 34.8 | 3452 | 391 | 0.6 | 17 |
| synth_100k_s1 | dense R0 flat flag | 100,000 | 0.7 | (cached) | cache | 16.97 | 16.989 | 16.99 / 16.99 | 31.5 / 35.6 | 3020 | 391 | 0.5 | 18 |
| synth_100k_s2 | dense R0 flat flag | 100,000 | 0.7 | (cached) | cache | 16.15 | 16.165 | 16.16 / 16.17 | 29.2 / 33.5 | 3371 | 391 | 0.5 | 16 |
| synth_1m | dense R0 flat flag | 1,000,000 | 173.2 | 163.9 | live | 16.43 | 16.476 | 16.38 / 16.64 | 151.2 / 193.3 | 9212 | 3906 | 6.3 | 7837 |
| synth_10k | dense R0 hnsw flag | 10,000 | 0.5 | (cached) | cache | 16.82 | 17.232 | 17.28 / 17.39 | 17.0 / 17.6 | 2375 | 39 | 0.6 | 13 |
| synth_10k_s1 | dense R0 hnsw flag | 10,000 | 0.6 | (cached) | cache | 16.44 | 16.889 | 16.94 / 17.07 | 16.8 / 17.4 | 2405 | 39 | 0.6 | 13 |
| synth_10k_s2 | dense R0 hnsw flag | 10,000 | 0.3 | (cached) | cache | 16.85 | 17.308 | 17.34 / 17.53 | 17.8 / 18.7 | 2170 | 39 | 0.5 | 13 |
| synth_50k | dense R0 hnsw flag | 50,000 | 2.1 | (cached) | cache | 16.33 | 16.986 | 17.04 / 17.37 | 18.4 / 19.0 | 2847 | 195 | 3.6 | 41 |
| synth_100k | dense R0 hnsw flag | 100,000 | 4.7 | (cached) | cache | 17.08 | 17.872 | 17.94 / 18.33 | 19.0 / 19.4 | 3865 | 391 | 9.2 | 77 |
| synth_100k_s1 | dense R0 hnsw flag | 100,000 | 5.6 | (cached) | cache | 16.97 | 17.818 | 17.88 / 18.28 | 18.8 / 19.8 | 3440 | 391 | 9.3 | 81 |
| synth_100k_s2 | dense R0 hnsw flag | 100,000 | 4.8 | (cached) | cache | 16.15 | 16.958 | 17.02 / 17.39 | 18.4 / 18.8 | 3785 | 391 | 8.9 | 77 |
| synth_1m | dense R0 hnsw flag | 1,000,000 | 79.1 | (cached) | cache | 16.43 | 17.595 | 17.70 / 18.39 | 20.5 / 22.3 | 15774 | 3906 | 142.0 | 942 |
| synth_10k | dense R0 hnsw(rebuild=906) flag | 10,000 | 0.3 | (cached) | cache | 16.82 | 17.662 | 17.28 / 17.40 | 17.0 / 17.5 | 2384 | 39 | 0.6 | 14 |
| synth_10k_s1 | dense R0 hnsw(rebuild=908) flag | 10,000 | 0.3 | (cached) | cache | 16.44 | 17.331 | 16.94 / 17.08 | 16.8 / 17.6 | 2398 | 39 | 0.6 | 15 |
| synth_10k_s2 | dense R0 hnsw(rebuild=926) flag | 10,000 | 0.3 | (cached) | cache | 16.85 | 17.721 | 17.33 / 17.53 | 17.7 / 18.6 | 2180 | 39 | 0.5 | 14 |
| synth_100k_s1 | dense R0 hnsw(rebuild=9086) flag | 100,000 | 4.8 | (cached) | cache | 16.97 | 18.509 | 17.83 / 18.21 | 18.7 / 19.5 | 3447 | 391 | 9.2 | 110 |
| synth_100k_s2 | dense R0 hnsw(rebuild=9098) flag | 100,000 | 4.7 | (cached) | cache | 16.15 | 17.661 | 17.01 / 17.39 | 18.4 / 18.8 | 3795 | 391 | 8.9 | 108 |
| synth_100k | dense R0 hnsw(rebuild=9102) flag | 100,000 | 4.7 | (cached) | cache | 17.08 | 18.624 | 17.97 / 18.36 | 19.2 / 19.6 | 3842 | 391 | 9.2 | 110 |
| synth_1m | dense R0 hnsw(rebuild=91128) flag | 1,000,000 | 79.1 | (cached) | cache | 16.43 | 18.777 | 17.71 / 18.43 | 20.1 / 21.3 | 15786 | 3906 | 141.4 | 1498 |
| synth_10k | hybrid R0 flat flag | 10,000 | 13.5 | 13.4 | live | 16.82 | 16.856 | 16.19 / 16.32 | 17.7 / 19.0 | 2112 | 39 | 0.1 | 106 |
| synth_10k_s1 | hybrid R0 flat flag | 10,000 | 9.8 | 9.8 | live | 16.44 | 16.478 | 16.15 / 16.28 | 17.7 / 19.7 | 2112 | 39 | 0.1 | 97 |
| synth_10k_s2 | hybrid R0 flat flag | 10,000 | 10.3 | 10.2 | live | 16.85 | 16.894 | 16.51 / 16.78 | 18.9 / 22.5 | 1904 | 39 | 0.1 | 100 |
| synth_50k | hybrid R0 flat flag | 50,000 | 45.2 | 44.8 | live | 16.33 | 16.373 | 15.97 / 16.20 | 23.9 / 27.2 | 2410 | 195 | 0.3 | 444 |
| synth_100k | hybrid R0 flat flag | 100,000 | 28.8 | 28.1 | live | 17.08 | 17.134 | 17.09 / 17.40 | 32.9 / 38.8 | 2713 | 391 | 0.6 | 837 |
| synth_100k_s1 | hybrid R0 flat flag | 100,000 | 19.8 | 19.1 | live | 16.97 | 17.012 | 16.65 / 17.70 | 32.9 / 42.6 | 2388 | 391 | 0.6 | 822 |
| synth_100k_s2 | hybrid R0 flat flag | 100,000 | 22.6 | 21.9 | live | 16.15 | 16.185 | 16.12 / 16.27 | 31.0 / 35.9 | 2710 | 391 | 0.6 | 785 |
| synth_1m | hybrid R0 flat flag | 1,000,000 | 7.5 | (cached) | cache | 16.43 | 16.452 | 16.45 / 16.45 | 157.6 / 196.8 | 11620 | 3906 | 5.7 | 130 |
| synth_10k | summary_first R0 flat flag | 10,000 | 0.3 | (cached) | cache | 16.82 | 34.105 | 33.18 / 33.36 | 17.2 / 17.6 | 2247 | 39 | 0.5 | 87 |
| synth_10k_s1 | summary_first R0 flat flag | 10,000 | 0.9 | (cached) | cache | 16.44 | 33.973 | 32.78 / 32.96 | 17.3 / 17.7 | 2253 | 39 | 0.4 | 89 |
| synth_10k_s2 | summary_first R0 flat flag | 10,000 | 1.1 | (cached) | cache | 16.85 | 34.180 | 33.46 / 33.75 | 18.0 / 18.5 | 2044 | 39 | 0.5 | 91 |
| synth_50k | summary_first R0 flat flag | 50,000 | 1.0 | (cached) | cache | 16.33 | 32.602 | 32.38 / 32.77 | 20.4 / 23.6 | 2887 | 195 | 6.4 | 393 |
| synth_100k | summary_first R0 flat flag | 100,000 | 1.3 | (cached) | cache | 17.08 | 34.654 | 34.63 / 34.99 | 27.0 / 33.1 | 3474 | 391 | 1.7 | 828 |
| synth_100k_s1 | summary_first R0 flat flag | 100,000 | 1.3 | (cached) | cache | 16.97 | 33.758 | 33.44 / 34.41 | 25.5 / 32.1 | 3169 | 391 | 1.3 | 788 |
| synth_100k_s2 | summary_first R0 flat flag | 100,000 | 1.4 | (cached) | cache | 16.15 | 32.642 | 32.52 / 32.71 | 24.3 / 30.9 | 3465 | 391 | 1.6 | 776 |
| synth_10k | bounded R0 flat flag | 10,000 | 0.8 | (cached) | cache | 16.82 | 17.925 | 17.91 / 18.22 | 18.1 / 18.6 | 2309 | 39 | 1.8 | 17 |
| synth_10k_s1 | bounded R0 flat flag | 10,000 | 0.8 | (cached) | cache | 16.44 | 17.513 | 17.48 / 18.01 | 17.7 / 18.1 | 2342 | 39 | 1.8 | 15 |
| synth_10k_s2 | bounded R0 flat flag | 10,000 | 0.6 | (cached) | cache | 16.85 | 17.933 | 17.91 / 18.26 | 17.9 / 19.1 | 2103 | 39 | 1.8 | 16 |
| synth_50k | bounded R0 flat flag | 50,000 | 12.9 | (cached) | cache | 16.33 | 23.290 | 23.21 / 25.20 | 25.3 / 27.5 | 2820 | 195 | 43.2 | 229 |
| synth_100k | bounded R0 flat flag | 100,000 | 51.7 | (cached) | cache | 17.08 | 30.704 | 30.53 / 34.34 | 33.6 / 37.2 | 3440 | 391 | 171.9 | 871 |
| synth_100k_s1 | bounded R0 flat flag | 100,000 | 59.2 | (cached) | cache | 16.97 | 31.352 | 31.10 / 36.23 | 33.5 / 38.5 | 3050 | 391 | 183.8 | 918 |
| synth_100k_s2 | bounded R0 flat flag | 100,000 | 54.5 | (cached) | cache | 16.15 | 29.506 | 29.27 / 33.92 | 32.3 / 35.9 | 3357 | 391 | 182.8 | 866 |
| synth_1m | bounded R0 hnsw flag | 1,000,000 | 152.8 | (cached) | cache | 16.43 | 18.473 | 18.70 / 19.78 | 30.5 / 63.9 | 16444 | 3906 | 286.4 | 1586 |

Build time of a run that reused cached embeddings excludes the embedding of the base corpus; the run marked `live` measured it. RSS is that of the whole process at the end of the run's stream; when several runs share one process it includes the shared encoder and the embedding cache. Retrieval latency here excludes query-time refresh.
