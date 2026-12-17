# research-models/Qwen2.5-0.5B — held-out wikitext-2 test, 8176 positions (ctx 512), reference ppl 19.952

body bits = decoder linear weights, true stored bytes; file bits = all file bytes × 8 / all parameters (embeddings int8 in every lossy row).

| config | body bits | file bits | MiB | ppl | ppl ratio | mean KL | pred. KL | pred. KL (family probes) | top-1 agr. | native/decoded | RAM weights MiB | decode tok/s | decode tok/CPU·s | prefill tok/s | TTFT s | peak RSS MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4:uniform:rtn-g128:rtn-b4-g128-asym | 4.156 | 5.429 | 319.7 | 23.976 | 1.2017 | 0.2128 | 0.4265 | 0.4265 | 0.7619 | 1/168 | 816.7 | 20.23 | 11.43 | 145.0 | 0.883 | 1018 |
| 4:uniform:gptq:gptq-b4-g128-asym | 4.156 | 5.429 | 319.7 | 22.183 | 1.1118 | 0.1206 | 0.0762 | 0.1561 | 0.8242 | 1/168 | 816.7 | 22.02 | 12.36 | 144.2 | 0.888 | 1017 |
| 4:uniform:hadamard-gptq:hgptq-b4-g128-asym | 4.157 | 5.429 | 319.7 | 21.098 | 1.0574 | 0.0634 | 0.0551 | 0.0554 | 0.8646 | 1/168 | 816.7 | 20.34 | 12.31 | 131.3 | 0.975 | 935 |
| 4:jng-auto-fs | 4.000 | 5.316 | 313.1 | 21.443 | 1.0747 | 0.0764 | 0.0557 | 0.0557 | 0.8567 | 7/162 | 813.0 | 20.82 | 11.90 | 147.0 | 0.871 | 921 |
| 4.5:jng-auto-native | 4.499 | 5.677 | 334.3 | 21.309 | 1.0680 | 0.0753 | 0.0312 | 0.0515 | 0.8634 | 169/0 | 336.1 | 32.23 | 18.08 | 99.5 | 1.287 | 490 |
| 3:uniform:rtn-g128:rtn-b3-g128-asym | 3.149 | 4.699 | 276.7 | 70.322 | 3.5245 | 1.3176 | 1.5095 | 1.5095 | 0.4313 | — | — | — | — | — | — | — |
| 3:uniform:gptq:gptq-b3-g128-asym | 3.149 | 4.699 | 276.7 | 35.950 | 1.8018 | 0.6113 | 0.3212 | 0.6236 | 0.6208 | — | — | — | — | — | — | — |
| 3:uniform:hadamard-gptq:hgptq-b3-g128-asym | 3.149 | 4.699 | 276.8 | 27.126 | 1.3596 | 0.3308 | 0.2536 | 0.2550 | 0.7069 | — | — | — | — | — | — | — |
| 3:jng-auto-fs | 3.000 | 4.591 | 270.4 | 29.336 | 1.4703 | 0.4215 | 0.2536 | 0.2536 | 0.6742 | — | — | — | — | — | — | — |
| 2.5:uniform:hadamard-gptq:hgptq-b2-g64-asym | 2.282 | 4.071 | 239.8 | 5884.468 | 294.9284 | 5.7186 | 1.1727 | 1.1882 | 0.0861 | — | — | — | — | — | — | — |
| 2.5:jng-auto-fs | 2.500 | 4.229 | 249.1 | 122.899 | 6.1597 | 1.8888 | 0.6153 | 0.6153 | 0.3697 | — | — | — | — | — | — | — |
| 3:alloc-eq:hadamard-gptq | 3.149 | 4.699 | 276.7 | 26.809 | 1.3437 | 0.3222 | 0.1724 | 0.2188 | 0.7046 | — | — | — | — | — | — | — |
| 3.149:jng-auto-fs | 3.149 | 4.699 | 276.8 | 26.539 | 1.3301 | 0.3101 | 0.1961 | 0.1961 | 0.7220 | — | — | — | — | — | — | — |

## Mixes

- **4:jng-auto-fs**: gptq-b2-g64-asym ×1, gptq-b3-g128-asym ×1, gptq-b4-g128-asym ×5, gptq-b4-g64-sym ×4, hgptq-b3-g128-asym ×34, hgptq-b4-g128-asym ×94, rtn-b6-g128-asym ×11, rtn-b8-g128-asym ×16, rtn-b8-g64-sym ×2
- **4.5:jng-auto-native**: gptq-b4-g64-sym ×122, rtn-b8-g64-sym ×46
- **3:jng-auto-fs**: gptq-b2-g64-asym ×3, gptq-b3-g128-asym ×7, gptq-b4-g128-asym ×1, gptq-b4-g64-sym ×2, hgptq-b2-g64-asym ×34, hgptq-b3-g128-asym ×80, hgptq-b4-g128-asym ×34, rtn-b5-g128-asym ×2, rtn-b6-g128-asym ×3, rtn-b8-g128-asym ×2
- **2.5:jng-auto-fs**: gptq-b2-g64-asym ×15, gptq-b3-g128-asym ×7, gptq-b4-g128-asym ×2, hgptq-b2-g64-asym ×78, hgptq-b3-g128-asym ×38, hgptq-b4-g128-asym ×25, rtn-b5-g128-asym ×1, rtn-b6-g128-asym ×2
- **3:alloc-eq:hadamard-gptq**: hgptq-b2-g64-asym ×20, hgptq-b3-g128-asym ×96, hgptq-b4-g128-asym ×52
- **3.149:jng-auto-fs**: gptq-b2-g64-asym ×1, gptq-b3-g128-asym ×7, gptq-b4-g64-sym ×4, hgptq-b2-g64-asym ×18, hgptq-b3-g128-asym ×89, hgptq-b4-g128-asym ×36, rtn-b6-g128-asym ×10, rtn-b8-g128-asym ×2, rtn-b8-g64-sym ×1
