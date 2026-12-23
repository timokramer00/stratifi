# Does the tool itself work?

These experiments use made-up markets where we know the right answer. Pass
conditions, sample sizes and seeds were fixed before the first full run and not
changed afterwards. Repeat them with:

```bash
stratifi lab gate          # seed 1, 2,000 simulations per row
stratifi lab bootstrap     # seed 2, 2,000
stratifi lab selection     # seed 3, 1,000
stratifi lab overfitting   # seed 4, 200
```

"±" is one standard error: how much a result would typically shift with another
seed. All tests are one-sided at the 5% level and before costs.

## 1. The gate: luck versus a planted signal

A strategy moves in and out of one market. Share of simulations in which the t-test
said "better than the index":

| True Sharpe of the excess return | 5 years | 10 years | 20 years |
|---|---|---|---|
| 0 (no skill) | 5.2% ± 0.5% | 5.5% ± 0.5% | 4.8% ± 0.5% |
| 0.25 | 13.8% | 18.9% | 29.6% |
| 0.5 | 29.5% | 47.3% | 73.2% |
| 1.0 (strong) | 72.3% | **93.5% ± 0.6%** | 99.9% |

- **PASS:** without skill about 5% pass, within the preset margin of 1.5 points
  (three standard errors).
- **PASS:** a strong signal over 10 years is found at least 80% of the time.

Here the index earns nothing on average, so being out of the market is free. If the
index earns 5% a year, sitting out costs money. False alarms then drop to 2.3%,
1.3% and 0.5%, and the same strong signal is found 79.8% of the time in 10 years.

**Lesson:** a real but modest edge (0.5) is missed more often than found in 10
years. "Not proven" is not "no skill".

## 2. T-test versus block bootstrap

False alarms on 10 years of returns without any advantage. The target is 5%.

| Returns | T-test (baseline) | Block bootstrap |
|---|---|---|
| Independent days | 4.4% ± 0.5% | 4.7% ± 0.5% |
| Autocorrelation 0.2 | **8.4% ± 0.6%** | 5.2% ± 0.5% |

The bootstrap adds nothing when days are independent, but keeps working when good
days tend to follow good days. An autocorrelation of 0.2 is higher than usual for
ETFs; it is an illustration.

## 3. Trying 100 variants and keeping the best

| Correction | No skill, unrelated variants | No skill, same market | One variant has skill* |
|---|---|---|---|
| None | 99.6% | 55.8% | 71.4% |
| Bonferroni (baseline) | 4.3% ± 0.6% | 2.1% ± 0.5% | 44.2% ± 1.6% |
| Bonferroni + bootstrap | 5.7% ± 0.7% | 1.9% ± 0.4% | 43.3% ± 1.6% |
| Deflated Sharpe > 0.95 | **0.0%** (0 of 1,000) | 1.1% ± 0.3% | **13.0%** ± 1.1% |

*Share in which the skilled variant (true Sharpe 1.0) was both the best and accepted.
The first two columns are false alarms.

**A result that differs from the plan:** we expected both corrections to give about
5% false alarms. Bonferroni does; the deflated Sharpe ratio is much stricter. That
follows from its definition: it asks for a margin above the *average* best lucky
result, and lucky winners rarely exceed that average by so much. The formula itself
reproduces the worked example in the original paper. The price of the strictness is
that it misses most real signals.

So the verdict uses Bonferroni with the bootstrap, and the deflated Sharpe ratio is
shown as a stricter second opinion.

## 4. Overfitting

Choose the best of 50 random strategies on 5 years, then follow it for 5 more. The
true Sharpe ratio is always 0.

| Period | Average annual Sharpe ratio |
|---|---|
| Training years (in sample) | **0.70** ± 0.03 |
| Later years, single split (baseline) | -0.01 ± 0.03 |
| Later years, walk-forward | -0.01 ± 0.03 |

The impressive training result vanishes completely on new data.

## What this does not show

Real markets have crashes, changing volatility and trends that these simple markets
lack. Passing here is necessary, but does not prove that verdicts on real data are
right.
