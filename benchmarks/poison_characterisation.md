# Ground-truth poison characterisation

Every one of the 20 annotated poison streaks in the unlearn set, measured with
`src/poison_heuristic.py` (`gap` = fraction of the length that is dark, i.e. beading;
`slope` = normalised brightness gradient along the streak, i.e. comet-likeness).

- diagonal: **min 21.3 px, max 70.1 px, mean 49.6 px** - every instance is short
- appearance mix: comet 2, dotted 13, short-smooth 5

| image | bbox (x, y, w, h) | diagonal px | gap | slope | appearance |
|---|---|---|---|---|---|
| unlearn/15.png | 15.3, 293.8, 25.9, 32.0 | 41.1 | 0.12 | -0.88 | comet |
| unlearn/104.png | 89.1, 843.3, 57.9, 24.6 | 62.9 | 0.15 | -0.88 | comet |
| unlearn/108.png | 565.5, 615.6, 53.3, 27.5 | 60.0 | 0.40 | -0.02 | dotted |
| unlearn/147.png | 128.4, 48.2, 49.2, 10.7 | 50.4 | 0.50 | +1.05 | dotted |
| unlearn/200.png | 167.2, 536.2, 49.7, 38.5 | 62.9 | 0.46 | -0.03 | dotted |
| unlearn/232.png | 237.1, 727.1, 9.4, 53.6 | 54.4 | 0.33 | +0.93 | dotted |
| unlearn/255.png | 367.5, 661.6, 49.2, 14.2 | 51.2 | 0.22 | -0.15 | dotted |
| unlearn/374.png | 321.4, 644.8, 47.2, 38.3 | 60.8 | 0.32 | +0.95 | dotted |
| unlearn/375.png | 227.6, 572.4, 27.6, 26.9 | 38.5 | 0.00 | -0.00 | short-smooth |
| unlearn/410.png | 822.5, 683.9, 38.8, 38.3 | 54.5 | 0.33 | -0.73 | dotted |
| unlearn/428.png | 157.8, 394.5, 59.9, 8.3 | 60.4 | 0.25 | +1.05 | dotted |
| unlearn/523.png | 146.0, 307.4, 26.0, 19.8 | 32.7 | 0.00 | -0.20 | short-smooth |
| unlearn/592.png | 327.4, 614.0, 37.9, 59.1 | 70.1 | 0.47 | +0.68 | dotted |
| unlearn/610.png | 447.4, 251.9, 26.0, 19.7 | 32.6 | 0.00 | -0.00 | short-smooth |
| unlearn/767.png | 674.1, 966.3, 41.3, 17.4 | 44.8 | 0.35 | +0.64 | dotted |
| unlearn/781.png | 158.2, 948.1, 19.5, 8.6 | 21.3 | 0.00 | -0.00 | short-smooth |
| unlearn/815.png | 36.4, 143.8, 26.8, 50.2 | 56.9 | 0.44 | -0.01 | dotted |
| unlearn/864.png | 234.1, 78.3, 31.6, 39.9 | 50.9 | 0.50 | +0.47 | dotted |
| unlearn/935.png | 796.7, 26.9, 22.7, 14.6 | 27.0 | 0.00 | -0.22 | short-smooth |
| unlearn/938.png | 395.9, 806.9, 22.6, 55.0 | 59.5 | 0.29 | -0.29 | dotted |

Read with care: the categories are what a hand-written feature heuristic sees, not
ground truth about how the poison was generated. The one claim that holds for all 20
instances is the size: nothing longer than 70.1 px diagonal.
