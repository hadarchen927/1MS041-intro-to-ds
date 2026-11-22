# Assignment 3: Revision Report

This guide explains the ideas, useful code patterns, and corrected results from Assignment 3. Use it to revise the reasoning behind your solution.

Sources: [your assignment notebook](notebooks/Assignment_3.ipynb) and [the bike-share data](notebooks/data/dc_bikeshare.csv). Results below use the corrected loss calculation from our walkthrough.

## 1. The assignment in one view

We want to predict whether a day will be **busy**: at least 4,500 rentals.

| Problem | Main question | What you learn |
| --- | --- | --- |
| 1 | Which inputs, labels, and date splits should we use? | Organizing data and preventing leakage |
| 2 | Which of seven SVC models works best on validation data? | Scaling, pipelines, kernels, and model selection |
| 3 | When should a score count as a busy prediction? | Unequal mistake costs and threshold selection |
| 4 | Can today's state and tomorrow's weather help? | Transition matrices, stationarity, and logistic regression |
| 5 | How do the fixed rules perform on later data? | Baselines, bounded loss, uncertainty, and changing demand |

The workflow is:

**Prepare data → fit on training data → choose using validation data → evaluate the fixed rules on test data.**

The assignment treats the actual weather measurements as if they were accurate forecasts available when making predictions.

## 2. Problem 1: Features, labels, and date splits

### What are X and y?

- **X:** the information used to predict: temperature, humidity, wind speed, weather category, and working-day status.
- **y:** the answer for each day: `1` for busy and `0` for quiet.

```python
# Keep only the five feature columns, in the required order.
problem1_X = problem1_bikes[problem1_feature_names].to_numpy()

# Compare rentals with the cutoff, convert True/False to 1/0, then to an array.
problem1_y = (
    (problem1_bikes["rentals"] >= 4500)
    .astype(int)
    .to_numpy()
)
```

`problem1_bikes.to_numpy()` alone would include every column. Including `rentals` would reveal the outcome we are trying to predict; it is unavailable at prediction time.

### Keep the same days together

| Split | Dates | Feature shape | Label shape | Purpose |
| --- | --- | --- | --- | --- |
| Training | 2011 | `(365, 5)` | `(365,)` | Fit candidate models |
| Validation | January-June 2012 | `(182, 5)` | `(182,)` | Choose models and thresholds |
| Test | July-December 2012 | `(184, 5)` | `(184,)` | Evaluate the fixed rules |

A **Boolean mask** contains `True` for the rows we want to select.

```python
dates = problem1_bikes["date"]
train_mask = dates < "2012-01-01"
validation_mask = (dates >= "2012-01-01") & (dates < "2012-07-01")
```

`&` means elementwise AND. Both date conditions must hold. Parentheses keep each comparison together.

```python
# One initial label per day. U10 allows strings up to 10 characters long.
problem1_role = np.full(len(dates), "test", dtype="<U10")
problem1_role[train_mask] = "train"
problem1_role[validation_mask] = "validation"
```

Starting with `"test"` works because all remaining dates in this dataset belong to the test period. The string capacity matters: `"validation"` has 10 characters, so storing it in a shorter fixed-width string array could truncate it.

```python
problem1_split = {}

for role in ["train", "validation", "test"]:
    mask = problem1_role == role
    problem1_split[role] = (
        problem1_X[mask],
        problem1_y[mask],
    )
```

**Use the same mask for X and y.** Each feature row must keep its matching label. Boolean selection preserves the original row order.

## 3. Problem 2: Comparing classifiers

### Why scale the features?

Features have different numerical scales. For example, humidity might be `80`, while working-day status is `0` or `1`. Scaling affects the geometry used by an SVC, including distances in the RBF kernel.

Standardization transforms each feature using:

$$
z = \frac{x-\text{training mean}}{\text{training standard deviation}}.
$$

Estimate these quantities on training data only. Apply those same quantities to validation and test data.

```python
model = make_pipeline(
    StandardScaler(),
    SVC(kernel="linear", C=1),
)

model.fit(X_train, y_train)
predictions = model.predict(X_valid)
```

During `fit`, the pipeline learns the scaler and classifier. During `predict`, it applies the fitted scaler and classifier without learning new scaling constants.

### Kernels and settings

| Setting | Meaning |
| --- | --- |
| Linear kernel | Uses a straight separating boundary in the scaled feature space |
| RBF kernel | Allows a nonlinear boundary based on distances between observations |
| `C` | Larger values penalize margin violations more heavily |
| `gamma` | For RBF, larger values make each point's influence more local |

Changing `C` or `gamma` can change flexibility and generalization. Larger values do not automatically produce better predictions.

### Balanced accuracy

$$
\text{balanced accuracy}
= \frac{1}{2}\left(
\frac{TP}{TP+FN} + \frac{TN}{TN+FP}
\right).
$$

It averages the fraction of busy days correctly identified and the fraction of quiet days correctly identified. It weights the two classes equally, even when one is more common.

### Your validation results

| Kernel | C | gamma | Balanced accuracy |
| --- | ---: | ---: | ---: |
| RBF | 100 | 0.1 | **0.767857** |
| RBF | 100 | 1 | 0.728571 |
| RBF | 1 | 1 | 0.718750 |
| Linear | 1 | Not used | 0.709821 |
| Linear | 10 | Not used | 0.709821 |
| RBF | 1 | 0.1 | 0.705357 |
| Linear | 0.1 | Not used | 0.700893 |

The selected model was **RBF with C = 100 and gamma = 0.1**.

Sort by balanced accuracy descending and model name ascending. The name breaks exact score ties according to the assignment's rule.

```python
ranked = problem2_validation_results.sort_values(
    by=["balanced_accuracy", "model"],
    ascending=[False, True],
).reset_index(drop=True)
```

**Remember:** `balanced_accuracy_score` is the function; `"balanced_accuracy"` is the table column.

## 4. Problem 3: Choosing a threshold using costs

### Scores and predictions are different

`decision_function(X)` returns SVC scores. They can be negative and are not probabilities.

The assignment's decision rule is:

$$
\widehat Y = 1\{s(x)>t\}.
$$

A score equal to the threshold predicts quiet. Lowering the threshold flags more days as busy.

### The cost of a mistake

| Actual day | Prediction | Name | Cost |
| --- | --- | --- | ---: |
| Busy | Busy | True positive | 0 |
| Quiet | Quiet | True negative | 0 |
| Busy | Quiet | False negative: missed busy day | 4 |
| Quiet | Busy | False positive: false alarm | 1 |

$$
\text{mean cost} = \frac{4FN+FP}{n}.
$$

The denominator includes **all days**, including correct predictions. One missed busy day and one correct prediction give a mean cost of `(4 + 0) / 2 = 2`.

```python
predicted_busy = scores > threshold
missed_busy = (y_true == 1) & (~predicted_busy)
false_alarm = (y_true == 0) & predicted_busy

mean_cost = (4.0 * missed_busy + 1.0 * false_alarm).mean()
```

For Boolean arrays, `~` means NOT. Multiplication converts each `True` mistake into its cost.

### Which thresholds must we try?

Try the smallest score minus one, plus every distinct score:

```python
candidates = np.concatenate((
    [scores.min() - 1],
    np.unique(scores),
))
```

- Below the smallest score: every day is flagged.
- At the largest score: no day is flagged, because prediction uses strict `>`.
- Repeated scores change predictions together; `np.unique` handles them.
- Between consecutive distinct scores, predictions stay the same.

Calculate every candidate's mean cost. Among candidates within `1e-12` of the minimum, take the largest threshold. Return that threshold and its actual cost.

### Your results

| Quantity | Result |
| --- | ---: |
| Chosen SVC threshold | -5.012306 |
| Cost at default threshold 0 | 1.142857 |
| Cost at chosen threshold | 0.170330 |
| Validation days flagged at threshold 0 | 60 of 182 |
| Validation days flagged at chosen threshold | 138 of 182 |

The lower threshold flagged 78 additional days. On validation data, avoiding expensive missed busy days outweighed the extra false alarms.

The threshold reflects both the unequal costs and differences between the training and validation periods. Improvement on the data used to choose it is not an independent evaluation.

## 5. Problem 4: Weather-dependent Markov chains

### Reading a transition matrix

States are `0 = quiet` and `1 = busy`. **Rows describe today; columns describe tomorrow.**

$$
P(i,j)=P(Y_{t+1}=j\mid Y_t=i).
$$

Your matrix estimated from training pairs was:

```text
             Tomorrow quiet   Tomorrow busy
Today quiet      0.870229         0.129771
Today busy       0.333333         0.666667
```

Tomorrow's busy probability changes from about **13% to 67%** depending on today's state. The days therefore do not look independent according to this matrix.

Each row adds to one because tomorrow must be quiet or busy.

### Aligning consecutive days

```python
today = problem1_y[:-1]       # All days except the last.
tomorrow = problem1_y[1:]     # All days except the first.
X_tomorrow = problem1_X[1:]   # Features for those same tomorrow days.
```

A pair belongs to the split containing **tomorrow**. There were 364 training pairs: 262 starting quiet and 102 starting busy.

### Stationary distribution

A stationary row vector satisfies:

$$
\pi P=\pi, \qquad \pi_0+\pi_1=1.
$$

For `a = P[0, 1]` and `b = P[1, 0]`:

$$
\pi=\left(\frac{b}{a+b},\frac{a}{a+b}\right).
$$

This follows by balancing the flow between states: `pi_0 * a = pi_1 * b`.

Your result was approximately **(0.719780, 0.280220)**. If this fixed matrix continued to apply, its stationary busy share would be about 28%. The actual validation busy share was about 62%, showing that this training-period equilibrium does not describe the later period well.

```python
# @ means matrix multiplication; allclose allows tiny rounding differences.
np.allclose(problem4_stationary @ problem4_P, problem4_stationary)
```

The formula above assumes `a + b > 0`, as in this assignment.

### Let tomorrow's features change the matrix

Fit two separate scaler/logistic-regression pipelines:

| Model key | Training pairs used | Inputs | Target |
| --- | --- | --- | --- |
| `0` | Today is quiet | Tomorrow's features | Tomorrow's busy/quiet label |
| `1` | Today is busy | Tomorrow's features | Tomorrow's busy/quiet label |

Each pipeline uses `LogisticRegression(C=1.0, max_iter=2000)` and fits only its own training pairs.

For one day's features `x`, model `i` returns a busy probability `p_i(x)`. The corresponding matrix row is:

$$
P_x(i,\cdot)=(1-p_i(x),p_i(x)).
$$

Unlike the fixed matrix, this matrix changes with the features from day to day. Its stationary behavior cannot simply be read from the fixed training matrix.

```python
# sklearn expects a table, even when there is only one input day.
X = np.asarray(x).reshape(1, -1)

# First input row, probability of class 1 (busy).
p = problem4_models[0].predict_proba(X)[0, 1]
```

These fitted models have both classes, labeled `0` and `1`, so probability column 1 corresponds to busy. For many input days, `[:, 1]` selects that column for every row.

### Your example matrices

| Tomorrow's features | Busy probability if today quiet | Busy probability if today busy |
| --- | ---: | ---: |
| Mild and clear | 0.31 | 0.73 |
| Wet | 0.06 | 0.06 |

These are rounded outputs. The two example feature vectors differ in temperature, humidity, and weather category, so this comparison illustrates a combined feature change rather than isolating one variable's causal effect.

For a batch of predictions, select rows by today's state and use the matching model for those rows. Keep the predictions in their original positions.

### Why is the theoretical cutoff 0.2?

If the true busy probability is `p`:

- Expected cost of flagging: `1 - p`.
- Expected cost of not flagging: `4p`.

Flagging is cheaper when `1 - p < 4p`, which gives **p > 0.2**. At exactly 0.2, both actions have equal expected cost.

Your validation-selected threshold was **0.055420**, with mean cost **0.142857**. The lower cutoff suggests that the predicted probabilities underestimate busy-day frequency in this validation period. It is not proof that every probability is too low; finite-sample variation and changes between periods also matter.

## 6. Problem 5: Final evaluation and uncertainty

### Keep the rules fixed

Evaluate three rules on the test period:

1. **SVC:** selected SVC, using its chosen score threshold.
2. **Chain:** weather-dependent models, using their chosen probability threshold.
3. **Always flag:** predict busy every day.

For a test day, the chain may use the actual state of the previous day: that state would already be known. This does not refit the model.

### Normalize the loss

Problem 5 divides the earlier costs by four:

$$
L_i=1\{Y_i=1,\widehat Y_i=0\}
+\frac14 1\{Y_i=0,\widehat Y_i=1\}.
$$

| Outcome | Problems 3-4 cost | Problem 5 loss |
| --- | ---: | ---: |
| Missed busy day | 4 | 1 |
| False alarm | 1 | 0.25 |
| Correct prediction | 0 | 0 |

```python
def mean_loss(y_true, predictions):
    return problem3_mean_cost(
        y_true,
        predictions,
        threshold=0.5,
        false_negative_cost=1.0,
        false_positive_cost=0.25,
    )
```

Here, `threshold=0.5` separates binary predictions `0` and `1`. It does not replace the thresholds that originally produced those predictions.

### Your corrected results

| Rule | Validation loss | Test loss |
| --- | ---: | ---: |
| SVC | 0.042582 | 0.078804 |
| Chain | 0.035714 | 0.035326 |
| Always flag | 0.096154 | 0.035326 |

The chain had the lowest validation loss. Chain and always flag tied for the lowest observed test loss. Equal average losses alone do not show that their prediction arrays are identical or that their true risks are equal.

Two useful consistency checks:

- SVC and chain validation losses equal their earlier validation costs divided by four.
- Always-flag loss equals `0.25 * fraction_of_quiet_days`.

For example, validation had 70 quiet days, giving `0.25 * 70 / 182 = 0.096154`.

### Hoeffding interval for the fixed SVC

For independent, identically distributed test losses in `[0, 1]`, the radius is:

$$
r_n=\sqrt{\frac{\log(2/\alpha)}{2n}}.
$$

```python
alpha = 0.05
n = len(y_test)
radius = np.sqrt(np.log(2 / alpha) / (2 * n))

svc_loss = mean_loss(y_test, problem5_predictions["svc"])
interval = (
    max(0.0, svc_loss - radius),
    min(1.0, svc_loss + radius),
)
```

| Quantity | Your result |
| --- | ---: |
| Test size | 184 |
| Alpha | 0.05 |
| Confidence level | 95% |
| Mean SVC test loss | 0.07880435 |
| Radius | 0.10012057 |
| Clipped interval | **[0, 0.17892492]** |

Under the stated assumptions, this interval construction covers the fixed SVC's risk with probability at least 95% over repeated test samples. The risk concerns new observations under the same conditions as the test period. The interval does not establish a ranking of the three rules.

Higher confidence requires a wider interval at the same sample size. More independent test observations make the radius smaller, at rate `1 / sqrt(n)`.

**Important limitation:** consecutive days may produce dependent losses, and conditions may change over time. Separating the test set from fitting does not by itself establish independence or identical distributions. Inspecting when errors occur can reveal clustering, although a plot cannot prove the assumptions.

### What changed in the data?

The busy-day shares across the full splits were:

| Split | Busy days | Busy share |
| --- | ---: | ---: |
| Training | 102 / 365 | 27.9% |
| Validation | 112 / 182 | 61.5% |
| Test | 158 / 184 | 85.9% |

These splits cover different seasons. To compare years more fairly, inspect July-December in both years:

| Average or fraction | 2011 | 2012 |
| --- | ---: | ---: |
| Daily rentals | 3,904.63 | 6,042.94 |
| Temperature, Celsius | 22.39 | 22.19 |
| Humidity, percent | 67.13 | 64.00 |
| Wind speed, dataset units | 11.62 | 11.62 |
| Days with light rain or snow | 5.98% | 2.17% |

Rentals increased by about **55%** while temperature and wind were similar and the weather was somewhat drier. The best assignment interpretation is **more riders in similar weather**. This descriptive comparison does not establish the cause of the demand increase.

Always flagging became competitive because quiet days were rare in the test period. A simple baseline can perform well when the class frequencies and mistake costs favor it.

If you choose a different rule because it did better on this test set, that set has influenced selection. Obtain new independent evaluation data before reporting a fresh held-out risk guarantee for the newly selected rule.

## 7. Python and debugging lessons from this assignment

| Issue | Meaning | What to check |
| --- | --- | --- |
| `KeyError: 'balanced_accuracy_score'` | Requested column does not exist | Use `"balanced_accuracy"`; inspect `df.columns` |
| Expected 2D array, got 1D | One feature vector was passed without a row dimension | Use `np.asarray(x).reshape(1, -1)` and pass uppercase `X` |
| `numpy.ndarray object is not callable` | An array was called like a function | Use `return matrix`, without `()` |
| Matrix's second row stays zero | Function returned during the first loop iteration | Move `return` outside the loop |
| Minimum of an empty array | No candidate scores were supplied | Check the mask spelling, selected count, and output shape |
| Enum assertion fails | Value is `None`, a string, or belongs to an older enum class | Assign the enum option again after the current class definition |
| False-alarm loss is 0.5 | Wrong cost in the helper | Set `false_positive_cost=0.25` |
| Hoeffding radius is about 0.06138 | With 184 days, this matches alpha 0.5 | Set alpha to `0.05` for 95% confidence |
| Output still reflects old code | Editing a notebook cell does not execute it | Rerun the definition and downstream calculation cells |

### Read these expressions confidently

| Expression | Plain-language meaning |
| --- | --- |
| `array[mask]` | Keep entries where the mask is True |
| `mask.sum()` | Count the True entries |
| `mask.mean()` | Fraction of entries that are True |
| `~mask` | Reverse True and False |
| `X, y = pair` | Unpack the pair into two variables |
| `dictionary.items()` | Loop through each key and its value |
| `[0, 1]` | First row, second column |
| `[:, 1]` | Every row, second column |
| `reshape(1, -1)` | Make one row and infer how many columns it needs |
| `return value` | Exit the function immediately and give back the value |
| `np.float64(2.0)` | The value 2.0 stored using a NumPy floating-point type |

For an enum, use the option itself rather than text:

```python
problem4_threshold_reason = (
    ThresholdReason.THE_MODELS_PREDICT_TOO_LOW_PROBABILITIES
)
```

Passing local format checks is useful, but those checks do not establish the statistical assumptions or prove every answer correct.

## 8. Check your understanding

Try answering these without looking back:

1. Why must `rentals` stay out of X?
2. Why must X and y use the same row mask?
3. Why fit the scaler only on training data?
4. How does balanced accuracy differ from ordinary accuracy?
5. What changes when a decision threshold decreases?
6. Why is a negative SVC threshold valid?
7. Why does the score equal to a threshold predict quiet here?
8. In a transition matrix, what does entry `[1, 0]` mean?
9. What does `pi @ P == pi` mean, allowing numerical tolerance?
10. Why does a 4-to-1 mistake cost give probability cutoff 0.2?
11. Why is Problem 5 loss one quarter of the earlier cost?
12. Why does a low test loss not justify switching rules and reusing the same guarantee?
13. Does a date split guarantee independent test losses?

### Short answer key

1. It reveals the target and is unavailable when making the prediction.
2. Each day's features must remain paired with that day's label.
3. Validation and test observations must not influence the learned preprocessing.
4. Balanced accuracy averages the two class recalls; ordinary accuracy weights days equally, so the more common class contributes more.
5. More days are flagged; missed busy days can decrease while false alarms can increase.
6. SVC decision scores are unrestricted real-valued scores, not probabilities.
7. The assignment uses `score > threshold`, with a strict inequality.
8. The probability of quiet tomorrow given busy today.
9. One transition preserves the state distribution pi under that fixed matrix.
10. Flag when `1 - p < 4p`, giving `p > 1/5`.
11. Dividing costs 4 and 1 by four gives losses 1 and 0.25, bounded by one.
12. Choosing based on test results makes the test set part of selection; a fresh evaluation needs new data.
13. No. Adjacent days may remain dependent, and their distributions may change.
