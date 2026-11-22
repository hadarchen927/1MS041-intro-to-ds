# Assignment 1: Revision Report

This guide explains the ideas behind your solutions: understanding a dataset, validating records, calculating probabilities, studying confidence intervals, and checking theorem assumptions. Numerical results were checked by running your saved notebook in order.

Sources: [assignment page](Assignment_1.md), [your notebook](notebooks/Assignment_1.ipynb), [dataset metadata](notebooks/data/beijing_air_quality_metadata.txt), and [the local data excerpt](notebooks/data/beijing_air_quality_aotizhongxin_20130309_20130311.csv).

## 1. The assignment in one view

| Problem | Main question | What you learn |
| --- | --- | --- |
| 1 | Where did the data come from, and what can it tell us? | Provenance, units, missing values, and limitations |
| 2 | How can we load records safely and consistently? | Conversion, validation, and counting accepted/rejected rows |
| 3 | How do alarms and events relate under a specified probability law? | Joint and conditional probabilities, independence, and threshold tradeoffs |
| 4 | How often does a Hoeffding interval cover the true mean? | Concentration bounds, simulation, and Monte Carlo error |
| 5 | Which probability bound applies to each scenario? | Matching a requested conclusion to its assumptions |

Keep the sources of information separate:

- Problems 1-2 use a real, historical air-quality excerpt.
- Problem 3 uses a fully specified hypothetical probability table.
- Problem 4 simulates independent Bernoulli samples.
- Problem 5 diagnoses several different hypothetical scenarios.

The probability table and simulation are not estimates fitted to the 72 air-quality records.

## 2. Problem 1: Understand the data before calculating

### What the metadata tells you

| Item | Recorded information |
| --- | --- |
| Dataset | Beijing Multi-Site Air Quality, course excerpt |
| Station | Aotizhongxin |
| Period | 2013-03-09 00:00 to 2013-03-11 23:00 |
| Size | 72 consecutive hourly records |
| Repository | UCI Machine Learning Repository |
| Pollution measurement provider | Beijing Municipal Environmental Monitoring Center |
| Weather measurement provider | China Meteorological Administration |
| Licence recorded in metadata | CC BY 4.0 |
| Particulate concentration units | Micrograms per cubic metre |
| Missing-value marker | Literal text `NA` |

**Repository and original measurement provider have different roles.** UCI distributes the dataset; the monitoring and meteorological organizations supplied the measurements. Your provider enum uses `Provider.BEIJING_ENVIRONMENTAL_MONITORING_CENTER` for the pollution measurements.

The metadata attributes the dataset to Song Chen (2017) and records the citation and licence information to retain when sharing an analysis.

### Why missing is different from zero

`NA` means the measurement is unavailable. A zero is an observed numerical value. Replacing missing particulate values with zero would introduce an unsupported clean-air measurement and could lower calculated averages.

The excerpt has one missing value: PM10 at source row `No = 205`.

### What this excerpt can support

It describes these recorded hours at this station. Important limitations include:

- One station cannot represent every location in a city.
- Three consecutive days cannot represent all seasons or years.
- Adjacent hours may be dependent.
- Historical measurements do not establish current conditions.
- The excerpt alone does not establish causal effects.

Preserve the source metadata, citation/licence information, extraction rule, hashes, and explanation of missing-value handling. These help another person trace the analysis back to the same input.

### Python types used here

```python
# An enum member represents one allowed categorical choice.
provider = Provider.BEIJING_ENVIRONMENTAL_MONITORING_CENTER

# A set keeps distinct choices; repeating an item does not add another member.
limitations = {
    Limitation.ONE_STATION,
    Limitation.HOURLY_DEPENDENCE,
}
```

`Provider.BEIJING_ENVIRONMENTAL_MONITORING_CENTER` is an enum member. Putting quotation marks around that expression would create a string instead.

## 3. Problem 2: Loading and validating records

### The return contract

`load_air_quality(path)` returns two objects:

```python
records, counts = load_air_quality(path)
```

- `records`: a list of valid row dictionaries, in their original order.
- `counts`: a dictionary with `retained`, `rejected`, and `missing_values`.

| Fields | Stored type | Validation |
| --- | --- | --- |
| `No`, `year`, `month`, `day`, `hour` | Integer | Conversion must succeed; date and hour must form a real datetime |
| `PM2.5`, `PM10` | Float or `None` | Non-missing values must be finite and nonnegative |
| `TEMP` | Float or `None` | Non-missing values must be finite; negative temperatures are allowed |
| `PRES` | Float or `None` | Non-missing values must be finite and strictly positive |
| `WSPM` | Float or `None` | Non-missing values must be finite and nonnegative |
| `station` | String | Must contain non-whitespace text |

All eleven required columns must exist. A missing required column is a file-level error: raise `ValueError`. A malformed row is counted as rejected while loading continues.

Do not invent extra restrictions on `No` or `TEMP`. The assignment specifies the checks to apply.

### Why use csv.DictReader?

```python
with open(path, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
```

It reads each row as a mapping from column names to text values. Python's CSV reader handles CSV quoting and delimiters. `with` closes the file when the block finishes.

### Conversion and validation are separate

```python
row_number = int(row["No"])
temperature = float(row["TEMP"])
```

Conversion turns text into numbers. It does not establish that the values are meaningful: `float("nan")` and `float("inf")` produce floating-point values that still need to be rejected.

```python
if not math.isfinite(value):
    raise ValueError("Nonfinite measurement")
```

Constructing a datetime checks the date as a whole:

```python
datetime(year, month, day, hour)
```

This rejects impossible dates, such as February 30, and invalid hours.

### Preserve valid rows with missing measurements

```python
if raw == "NA":
    record[field] = None
    row_missing += 1
else:
    record[field] = float(raw)
```

Count missing measurements locally while checking the row. Add `row_missing` to the overall count only after the entire row passes validation. Otherwise a rejected row could inflate the missing-value count.

Your loop uses `try`/`except` to reject a bad row and `continue` to move to the next one. It appends the record and updates retained/missing counts only after validation succeeds.

### Your result

```text
retained:       72
rejected:        0
missing_values:  1
```

Keeping 72 rows despite one missing measurement is intentional. Missingness alone is not a rejection reason.

## 4. Problem 3: Joint probabilities and alarms

### Read the table correctly

`E = 1` means a reference procedure labels the hour as a high-pollution event. `S` is an automated warning score.

| Joint probability | S = 0 | S = 1 | S = 2 | Row total |
| --- | ---: | ---: | ---: | ---: |
| E = 0 | 0.42 | 0.18 | 0.05 | 0.65 |
| E = 1 | 0.06 | 0.14 | 0.15 | 0.35 |
| Column total | 0.48 | 0.32 | 0.20 | 1.00 |

Each cell is a **joint probability**, such as `P(E=1, S=2) = 0.15`. Row and column totals are marginal probabilities.

An alarm occurs when **S >= t**. In Assignment 1 the comparison includes equality. Assignment 3 later uses strict `score > threshold`, so always read the specific decision rule.

### Alarm probability and conditional probability

At threshold 1, include score columns 1 and 2 from both rows:

$$
P(S\geq1)=0.18+0.05+0.14+0.15=0.52.
$$

Among alarm cases, the event probability is:

$$
P(E=1\mid S\geq1)
=\frac{P(E=1,S\geq1)}{P(S\geq1)}
=\frac{0.14+0.15}{0.52}
\approx0.557692.
$$

**The denominator is the probability of the condition.** Conditioning on an alarm and conditioning on an event answer different questions.

```python
# Both rows, columns 1 and 2: total alarm probability at threshold 1.
p_alarm = table[:, 1:].sum()

# Event row, columns 1 and 2: event AND alarm.
p_event_and_alarm = table[1, 1:].sum()
```

### Checking independence

The events `{E=1}` and `{S=2}` are independent exactly when:

$$
P(E=1,S=2)=P(E=1)P(S=2).
$$

Here the joint probability is `0.15`, while the product is `0.35 * 0.20 = 0.07`. They differ, so these events are not independent.

The assignment treats absolute differences up to `1e-12` as equality. This is an explicit numerical tolerance, not a statistical significance test.

### False alarms and misses

$$
\text{false-alarm probability at }t=P(S\geq t\mid E=0),
$$

$$
\text{miss probability at }t=P(S<t\mid E=1).
$$

| Quantity | Threshold 1 | Threshold 2 |
| --- | ---: | ---: |
| False-alarm probability | 0.23 / 0.65 = **0.353846** | 0.05 / 0.65 = **0.076923** |
| Miss probability | 0.06 / 0.35 = **0.171429** | 0.20 / 0.35 = **0.571429** |

Raising the threshold makes alarms harder to trigger: **false alarms decrease and misses increase** for this law.

### Validate before dividing

The function must check shape `(2, 3)`, finite entries in `[0, 1]`, and a total within `1e-12` of one. It must also check that all requested conditioning events have positive probability.

A conditional probability with denominator zero is undefined. Returning zero would assign a value the model does not provide.

## 5. Problem 4: Hoeffding intervals and simulation

### Derive the radius

For independent Bernoulli observations with common mean p:

$$
P(|\widehat p_n-p|\geq r)\leq2\exp(-2nr^2).
$$

Set the right-hand side equal to the allowed failure probability delta:

$$
2e^{-2nr^2}=\delta
\quad\Longrightarrow\quad
r=\sqrt{\frac{\log(2/\delta)}{2n}}.
$$

The sample mean is the observed proportion of ones. Center the interval there, then clip it to the parameter's possible range:

```python
mean = float(values.mean())
radius = hoeffding_radius(values.size, delta)

interval = (
    max(0.0, mean - radius),
    min(1.0, mean + radius),
)
```

Clipping can make the reported interval asymmetric around the sample mean near zero or one. It does not remove any possible value of p outside `[0, 1]`, because p cannot lie there.

### What does 95% coverage mean?

With `delta = 0.05`, the procedure covers the fixed true p with probability **at least 95%** over repeated samples, under the assumptions. It need not have exactly 95% coverage.

The theorem uses independence and bounded observations. In this setup, observations also have the same mean p. Normal observations are not required.

### The simulation structure

For each sample size n, generate 4,000 separate datasets:

```python
samples = generator.binomial(1, p, size=(repetitions, n))

# Each row is one dataset, so average across columns.
means = samples.mean(axis=1)
covered = np.abs(means - p) <= radius
coverage = covered.mean()
```

With shape `(4000, n)`, `axis=1` gives one mean per simulated dataset. Using `axis=0` would answer a different question.

The assignment uses one local seeded generator, processes sample sizes in the supplied order, and makes one binomial call for each size. This makes the random-number procedure reproducible.

### Your reproduced simulation results

Parameters: p = 0.35, delta = 0.05, 4,000 repetitions, seed = 2026.

| n | Radius | Covered datasets | Empirical coverage | Estimated coverage MCSE |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 0.271620 | 3,989 / 4,000 | 0.997250 | 0.000828 |
| 100 | 0.135810 | 3,985 / 4,000 | 0.996250 | 0.000966 |
| 400 | 0.067905 | 3,987 / 4,000 | 0.996750 | 0.000900 |

These coverages are higher than 0.95, illustrating that the bound can be conservative. Empirical coverage is itself random, so never assert that every finite simulation must exceed 0.95.

### Three different types of uncertainty

| Quantity | What it measures | What makes it smaller? |
| --- | --- | --- |
| Standard error of one Bernoulli sample mean, sqrt(p(1-p)/n) | Variation of estimated p across datasets | Larger n |
| Hoeffding radius | A guaranteed error radius under the assumptions | Larger n, or allowing a larger failure probability |
| Coverage MCSE, sqrt(q_hat(1-q_hat)/R) | Simulation uncertainty in estimated coverage | Larger repetition count R |

Increasing R improves the precision of the simulation's coverage estimate. It does not narrow an individual dataset's interval. Increasing n by a factor of four halves the Hoeffding radius.

### Input checks matter

The sample must be nonempty, one-dimensional, and contain only zero and one. Sample sizes and repetition counts must be positive integers, excluding Booleans. The code explicitly excludes Booleans because Python treats `bool` as a subclass of `int`.

Require finite `0 < delta < 1`, finite `0 <= p <= 1`, and distinct sample sizes.

## 6. Problem 5: Choose a theorem by its assumptions

### Your diagnoses

| Scenario | Requested conclusion | Diagnosis | Decisive facts |
| --- | --- | --- | --- |
| IID delays in `[0, 30]` | Exponential bound for the sample mean | Hoeffding | Independent and bounded |
| Independent, common mean and finite variance | Bound of order 1/(n epsilon squared) | Chebyshev | Independent and finite variance |
| Every observation copies one Bernoulli value | Hoeffding-type decay with n | Insufficient | Dependent copies; no improvement with n |
| IID with a finite mean only | Bound of order 1/(n epsilon squared) | Insufficient | Finite variance and a suitable tail bound are not given |

### Bounded observations: Hoeffding

For independent observations in an interval of width B, with common mean mu:

$$
P(|\overline X_n-\mu|\geq\epsilon)
\leq2\exp\left(-\frac{2n\epsilon^2}{B^2}\right).
$$

For delays in `[0, 30]`, use **B = 30**, so the denominator in the exponent contains 900. The `[0, 1]` formula cannot be applied without accounting for the scale.

### Finite variance: Chebyshev

Independence and a common variance sigma squared give:

$$
\operatorname{Var}(\overline X_n)=\frac{\sigma^2}{n},
\qquad
P(|\overline X_n-\mu|\geq\epsilon)
\leq\frac{\sigma^2}{n\epsilon^2}.
$$

Boundedness is not required for this result. The stated common moments and independence are enough; identical full distributions are unnecessary here.

### Why copying does not add information

If every `X_i` equals `X_1`, their mean is always `X_1`, regardless of n. Repeating the same random outcome does not reduce its randomness.

For Bernoulli(0.2) copies and epsilon = 0.1, the sample mean differs from 0.2 by at least 0.1 with probability one, for every n. A bound tending to zero with n therefore cannot describe this setup.

### Why a finite mean is not enough for the requested rate

IID observations with a finite absolute mean have a law-of-large-numbers conclusion. That does not supply the particular finite-sample rate `1 / (n * epsilon**2)` requested here. Chebyshev needs finite variance, which this scenario does not provide.

## 7. Common mistakes to avoid

| Mistake | Better approach |
| --- | --- |
| Replace missing measurements with zero | Preserve missingness as `None` |
| Reject every row containing `NA` | Retain otherwise valid rows |
| Count missing fields before knowing whether a row is retained | Add row missingness to the total after validation |
| Treat successful float conversion as full validation | Check finiteness and the required field restrictions |
| Divide by the wrong marginal probability | Read the condition after the vertical bar |
| Assume dependence means a coding error | Check what the joint law actually specifies |
| Treat simulation coverage as a theorem | Report it as a random estimate with Monte Carlo uncertainty |
| Use a normal approximation when Hoeffding is requested | Match the requested guarantee and assumptions |
| Assume more repeated copies improve estimation | Independence or other dependence controls are essential |
| Treat passing public checks as a proof of all behavior | Also check mathematical reasoning and edge cases |

## 8. Check your understanding

Try these without looking back:

1. Why can one missing PM10 value coexist with 72 retained rows?
2. What is the difference between a repository and an original data provider?
3. Why is a negative temperature acceptable but negative wind speed rejected?
4. How do you calculate P(event given alarm) from a joint table?
5. Why is P(alarm given event) a different quantity?
6. How do you test independence of two events?
7. What happens to false alarms and misses when this alarm threshold increases?
8. Does a 95% Hoeffding procedure have exactly 95% coverage?
9. What changes when n is quadrupled? What changes when repetitions are quadrupled?
10. Why can a finite-mean assumption fail to support a Chebyshev bound?
11. Why do copied observations fail to yield an improving sample mean?

### Short answer key

1. Missingness alone does not invalidate a row; store the missing field as `None`.
2. The repository distributes the dataset; the provider supplies the measurements.
3. The field-specific validation rules permit finite negative temperatures but require nonnegative wind speed.
4. Divide the probability of event AND alarm by the alarm probability.
5. It conditions on the event instead, so its denominator is the event probability.
6. Compare the joint probability with the product of the two marginals.
7. False alarms decrease and misses increase for the given law.
8. No. The theorem guarantees at least 95% under its assumptions.
9. Quadrupling n halves the radius. Quadrupling repetitions reduces simulation MCSE by approximately half when the coverage probability is fixed.
10. Finite mean does not imply finite variance.
11. Their mean equals the original random observation, so its variance does not shrink with n.

## 9. Connections to the other assignments

- [Assignment 2 revision](Assignment_2_Revision_Report.md) develops estimator bias, standard errors, likelihoods, Markov transitions, and sampling.
- [Assignment 3 revision](Assignment_3_Revision_Report.md) applies threshold tradeoffs and Hoeffding reasoning to prediction. It also highlights how dependent daily observations and changing demand can challenge evaluation assumptions.
