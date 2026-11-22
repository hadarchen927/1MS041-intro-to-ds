# Assignment 2: Revision Report

This guide explains the reasoning behind your solutions: estimating a count rate, optimizing a likelihood, evolving a Markov chain, and generating random samples. Numerical results were checked by running your saved notebook in order.

Sources: [assignment page](Assignment_2.md) and [your assignment notebook](notebooks/Assignment_2.ipynb). The code examples below explain individual steps and use the imports from the notebook.

## 1. The assignment in one view

| Problem | Main question | What you learn |
| --- | --- | --- |
| 1 | How can we estimate a Poisson rate, and how variable is the estimate? | Maximum likelihood, bias, standard error, and MSE |
| 2 | How can we fit a Normal model without a positivity constraint? | Log-likelihoods, reparameterization, numerical optimization, and analytic checks |
| 3 | Where can a Markov chain be after one or two transitions? | Row distributions, matrix multiplication, and paths |
| 4 | How can uniform random numbers generate a different distribution? | Inverse-CDF and accept-reject sampling, reproducibility, and Monte Carlo precision |

An important distinction runs through the assignment:

- A **model** specifies assumptions about possible observations.
- An **estimator** is a rule that maps observed data to an estimate.
- A **realized estimate** is the number obtained from one particular sample.
- A **theoretical property** describes the estimator across repeated samples under the model.

## 2. Problem 1: Estimating a Poisson event rate

### The model and the parameter

Assume independent, identically distributed counts:

$$
X_i\sim\operatorname{Poisson}(\lambda),
\qquad
P(X_i=k)=e^{-\lambda}\frac{\lambda^k}{k!}.
$$

Each observation records the count in an equal-length time interval. Lambda is the **expected number of events per interval**. The interval duration determines its units.

For the Poisson distribution:

$$
E[X_i]=\lambda,
\qquad
\operatorname{Var}(X_i)=\lambda.
$$

These are assumptions about the count model. Equal non-overlapping intervals alone would not prove independence or the Poisson law; the exercise explicitly assumes them.

### Derive the maximum likelihood estimator

Write `T = sum(x_i)` for the observed total. Independence gives the likelihood:

$$
L(\lambda)=\prod_{i=1}^n
e^{-\lambda}\frac{\lambda^{x_i}}{x_i!}.
$$

For positive lambda, the log-likelihood is:

$$
\ell(\lambda)=-n\lambda+T\log\lambda
-\sum_{i=1}^n\log(x_i!).
$$

When T is positive, differentiate and solve:

$$
\ell'(\lambda)=-n+\frac{T}{\lambda}=0
\quad\Longrightarrow\quad
\widehat\lambda=\frac{T}{n}=\overline X_n.
$$

The second derivative is negative when T is positive. If all counts are zero, the likelihood is maximized at the boundary lambda = 0. The same sample-mean formula still gives the correct estimate.

### Validate the sample before taking its mean

The sample must be nonempty, one-dimensional, and contain finite nonnegative integer-valued counts. Negative counts, fractional counts, complex values, and nonfinite values do not satisfy the contract.

```python
counts = np.asarray(sample)

# Check shape and nonemptiness first.
if counts.ndim != 1 or counts.size == 0:
    raise ValueError("Provide a nonempty one-dimensional sample.")

# After the remaining numeric checks, the estimate is the sample mean.
estimate = float(counts.mean())
```

The full notebook function also checks numeric type, finiteness, nonnegativity, and whether values equal their floors. Integer-valued real numbers such as `2.0` pass its integrality check; `2.5` does not.

### Bias, standard error, and MSE

The sample mean is unbiased:

$$
E[\widehat\lambda]=\lambda,
\qquad
\operatorname{Bias}(\widehat\lambda)=0.
$$

Independence lets us add variances:

$$
\operatorname{Var}(\widehat\lambda)
=\frac{1}{n^2}\sum_{i=1}^n\operatorname{Var}(X_i)
=\frac{\lambda}{n}.
$$

Therefore:

$$
\operatorname{SE}(\widehat\lambda)=\sqrt{\frac{\lambda}{n}},
\qquad
\operatorname{MSE}(\widehat\lambda)
=\operatorname{Var}(\widehat\lambda)+\operatorname{Bias}(\widehat\lambda)^2
=\frac{\lambda}{n}.
$$

Theoretical SE uses the assumed true rate supplied to the function. Replacing it with the estimate would give an estimated SE, which is a different quantity.

### Your results

Your 16 counts sum to 26. Using the reference rate lambda = 2:

| Quantity | Value | Meaning |
| --- | ---: | --- |
| Rate estimate | 1.625 | Observed events per interval |
| Theoretical bias | 0 | Average estimation error across repeated samples |
| Theoretical SE | 0.353553 | Standard deviation of the estimator across repeated samples |
| Theoretical MSE | 0.125 | Expected squared estimation error |
| Observed absolute error | 0.375 | Absolute difference between 1.625 and the reference 2 |

**Standard error is not an upper bound on the observed error.** A realized error of 0.375 being larger than an SE of 0.353553 is entirely possible. Likewise, the squared error from one sample need not equal the theoretical MSE.

For this model, quadrupling n halves the SE and quarters the MSE.

## 3. Problem 2: Stable Normal likelihood optimization

### Why optimize log sigma?

The Normal model has mean mu and standard deviation sigma, with **sigma > 0**. Optimizing directly over an unrestricted sigma would allow invalid negative values.

Define:

$$
\eta=\log\sigma,
\qquad
\sigma=e^\eta.
$$

Every real eta corresponds mathematically to a positive sigma. We can therefore optimize over the unrestricted pair `(mu, eta)`.

This transformation handles positivity. It does not eliminate every floating-point issue: extreme exponential arguments can still overflow or underflow.

### Derive the negative log-likelihood

For independent Normal observations, the log-likelihood is a sum of log densities. Its negative is:

$$
\operatorname{NLL}(\mu,\sigma)
=\frac n2\log(2\pi)+n\log\sigma
+\frac{1}{2\sigma^2}\sum_{i=1}^n(x_i-\mu)^2.
$$

Substitute sigma = exp(eta):

$$
\operatorname{NLL}(\mu,\eta)
=\frac n2\log(2\pi)+n\eta
+\frac12e^{-2\eta}\sum_{i=1}^n(x_i-\mu)^2.
$$

```python
def normal_nll_log_scale(parameters, data):
    mu, eta = parameters
    x = np.asarray(data, dtype=float)
    n = x.size

    squared_errors = np.sum((x - mu) ** 2)

    return (
        (n / 2) * np.log(2 * np.pi)
        + n * eta
        + 0.5 * np.exp(-2 * eta) * squared_errors
    )
```

Summing log densities avoids multiplying many tiny densities, whose product can underflow. The normalizing constant does not change the optimizer, but it must be included to return the NLL value requested by this assignment.

### What minimize does

```python
initial_guess = [
    np.median(x),
    np.log(np.std(x, ddof=0)),
]

result = optimize.minimize(
    normal_nll_log_scale,
    x0=initial_guess,
    args=(x,),
)

mu_hat, eta_hat = result.x
sigma_hat = np.exp(eta_hat)
```

- `x0` is the starting parameter pair, not the fitted answer.
- `args=(x,)` passes the data as one additional argument. The comma makes it a one-element tuple.
- `result.x` contains fitted mu and eta.
- `result.fun` is the NLL at the fitted parameters.
- Check `result.success` before treating the optimization as successful.

The fit assumes at least two distinct finite observations. If all observations were identical, shrinking sigma toward zero would make the likelihood unbounded; there would be no finite maximizer with positive sigma.

### Check against the analytic MLE

Differentiating the likelihood gives:

$$
\widehat\mu=\overline x,
\qquad
\widehat\sigma^2=\frac1n\sum_{i=1}^n(x_i-\overline x)^2.
$$

```python
analytic_mu = np.mean(normal_sample)
analytic_sigma = np.std(normal_sample, ddof=0)
```

The likelihood estimate divides by **n**. The common unbiased estimator of population variance divides by **n - 1**. That is a different estimator; use `ddof=0` to check the MLE.

### Your results

| Quantity | Numerical fit |
| --- | ---: |
| Number of observations | 12 |
| Estimated mu | 4.60833333 |
| Estimated sigma | 0.51713688 |
| Fitted NLL | 9.11389029 |

Your numerical fit agrees with the analytic result within the notebook's tolerances. Small floating-point differences are expected, so compare with `np.allclose` or `np.isclose` rather than exact equality.

A useful small check is data `[0, 2]`: mu_hat = 1, sigma_hat = 1, and NLL = log(2*pi) + 1.

## 4. Problem 3: One- and two-step Markov probabilities

### Read the matrix

States are ordered **idle, checking, alert**, abbreviated I, C, A:

$$
P=\begin{pmatrix}
1/2&1/2&0\\
1/3&1/3&1/3\\
0&1/4&3/4
\end{pmatrix}.
$$

Rows describe the current state; columns describe the next state. For example, `P[2, 2] = 3/4` means an alert device remains alert at the next inspection with probability 3/4.

The Markov property says that, given the current state, earlier states do not change the next-state distribution. It does not say successive states are independent.

### Evolve a row distribution

Starting in idle gives:

$$
v_0=(1,0,0),
\qquad v_1=v_0P,
\qquad v_2=v_1P=v_0P^2.
$$

```python
initial = np.array([1.0, 0.0, 0.0])
after_one = initial @ problem3_transition
after_two = after_one @ problem3_transition
```

`@` performs matrix multiplication. `*` performs elementwise multiplication and does not combine transition paths correctly.

### Your results

| Inspections after the start | Idle | Checking | Alert |
| --- | ---: | ---: | ---: |
| 0 | 1 | 0 | 0 |
| 1 | 1/2 | 1/2 | 0 |
| 2 | 5/12 | 5/12 | 1/6 |

To understand the two-step idle probability, add the possible intermediate paths:

$$
P(I\text{ after two})
=P(I\to I\to I)+P(I\to C\to I)
=\frac12\frac12+\frac12\frac13
=\frac5{12}.
$$

Direct idle-to-alert transition has probability zero. But idle-to-checking-to-alert has probability `(1/2)*(1/3) = 1/6`, so alert becomes possible after two transitions.

Always check that a distribution has the right state order, nonnegative entries, and sum one. Row sums of P must also equal one.

## 5. Problem 4: Generate samples from a target density

The target is:

$$
f(x)=2x\,1_{[0,1]}(x).
$$

Larger values inside `[0, 1]` have higher density. A density value can exceed one; its integral, rather than its pointwise height, must equal one.

### Method A: Inverse-CDF sampling

For `0 <= x <= 1`:

$$
F(x)=\int_0^x2t\,dt=x^2,
\qquad F^{-1}(u)=\sqrt u.
$$

Generate U uniformly on `[0, 1]`, then return X = sqrt(U):

```python
def sample_triangular_inverse(size, seed):
    rng = np.random.default_rng(seed)
    uniform_values = rng.random(size)
    return np.sqrt(uniform_values)
```

Why it works:

$$
P(\sqrt U\leq x)=P(U\leq x^2)=x^2=F(x).
$$

For example, U values `[0, 0.25, 1]` become `[0, 0.5, 1]`. Squaring U instead of taking its square root would generate a different distribution.

### Method B: Accept-reject sampling

Use uniform proposal density `g(x) = 1` on `[0, 1]`. Choose an envelope M satisfying:

$$
f(x)\leq Mg(x).
$$

The maximum of `f(x)/g(x) = 2x` on the support is 2, so the smallest valid envelope is **M = 2**.

For each proposal x, generate an independent uniform u and accept when:

$$
u\leq\frac{f(x)}{Mg(x)}=x.
$$

```python
while accepted < size:
    proposal = rng.random()
    u = rng.random()
    attempts += 1

    # A larger proposal has a higher chance of being retained.
    if u <= proposal:
        samples[accepted] = proposal
        accepted += 1
```

Count every proposal as an attempt, including rejected ones. Increase `accepted` only when storing an accepted proposal. Continue until the required number of accepted values has been collected.

### Acceptance probability and efficiency

$$
P(\text{accept})
=\int_0^1g(x)\frac{f(x)}{Mg(x)}\,dx
=\frac1M=\frac12.
$$

To collect n accepted samples, the expected number of proposals is **2n**. The actual number is random. A larger valid M would still work but would reduce efficiency; M below 2 would violate the envelope condition.

Inverse-CDF sampling is especially convenient here because the inverse is simple and every generated uniform value produces a sample.

### Derive the target mean and variance

$$
E[X]=\int_0^1x(2x)\,dx=\frac23,
$$

$$
E[X^2]=\int_0^1x^2(2x)\,dx=\frac12,
$$

$$
\operatorname{Var}(X)=\frac12-\left(\frac23\right)^2=\frac1{18}.
$$

For n independent samples, the theoretical standard error of the sample mean is:

$$
\operatorname{MCSE}(\overline X_n)=\sqrt{\frac1{18n}}.
$$

Here MCSE measures the simulation variation in the estimated target mean. In Assignment 1, coverage MCSE instead measures uncertainty in an estimated coverage proportion. Both are standard errors of Monte Carlo estimates, applied to different quantities.

### Your reproduced results

Parameters: size = 4,000 and seed = 2026.

| Quantity | Inverse-CDF method | Accept-reject method |
| --- | ---: | ---: |
| Accepted sample size | 4,000 | 4,000 |
| Observed mean | 0.66943542 | 0.67051746 |
| Target mean | 0.66666667 | 0.66666667 |
| Theoretical mean MCSE | 0.00372678 | 0.00372678 |
| Proposal attempts | No rejection step | 7,856 |
| Empirical acceptance | Not applicable | 0.50916497 |

The observed means need not equal 2/3. The empirical acceptance need not equal 1/2. These finite-sample differences are normal Monte Carlo variation, not automatically implementation errors.

The two methods have the same theoretical sample-mean MCSE at the same accepted sample size, even though their computational effort differs.

### Seeds and reproducibility

```python
rng = np.random.default_rng(seed)
```

A local generator makes repeated calls with the same seed and procedure reproducible in the same setup, without relying on a shared global random state.

Using the same seed for two different algorithms does not make their outputs identical. They consume and transform random numbers differently. Reproducibility also does not make an observed mean equal to its theoretical expectation.

## 6. Useful distinctions for revision

| Often confused | Difference |
| --- | --- |
| Parameter and estimate | Lambda is an unknown model value; lambda_hat is calculated from data |
| Estimator bias and one observed error | Bias averages signed errors across repeated samples; one error belongs to one sample |
| SE and MSE | SE is a standard deviation; MSE is an expected squared error |
| Likelihood and probability of a parameter | Likelihood treats the observed data as fixed and varies the parameter; it is not itself a probability distribution over parameters |
| Sigma and sigma squared | Sigma is standard deviation; sigma squared is variance |
| eta and sigma | eta = log(sigma); exponentiate fitted eta before returning sigma |
| MLE variance and unbiased sample variance | Their denominators are n and n - 1 respectively |
| Current state and next-state distribution | A known current state selects a matrix row; a distribution averages rows using its state probabilities |
| Density and acceptance probability | Target density is 2x; with M = 2, acceptance probability at proposal x is x |
| Sample size and attempts | Size counts accepted values; attempts includes rejections |
| Empirical and theoretical quantities | Empirical values use generated data; theoretical values follow from the assumed law |

## 7. Common mistakes to avoid

| Mistake | Why it matters |
| --- | --- |
| Take the mean before validating the count sample | Invalid counts can produce a number that has no valid Poisson interpretation |
| Divide a Poisson count total by the wrong exposure | The estimate's units depend on the interval definition; here all intervals are equal |
| Treat SE as a maximum possible error | It measures typical variation, not a hard limit |
| Multiply Normal densities directly | Tiny products can underflow |
| Omit the Normal NLL constant | The fitted location may be unchanged, but the requested NLL value becomes wrong |
| Return eta as sigma | The optimizer's second coordinate is log scale |
| Use `ddof=1` to check the Normal MLE | It checks a different variance estimator |
| Use `*` for Markov evolution | Elementwise multiplication does not sum over intermediate states |
| Use sqrt(x) as an acceptance probability | The inverse-CDF transformation and rejection acceptance rule are different methods |
| Use M = 1 because a probability must be at most one | M is a density-envelope constant; here it must be at least 2 |
| Divide accepted size by accepted size to estimate acceptance | The denominator is total proposal attempts |
| Demand exact agreement of random sample summaries with theory | Random estimates have sampling variation |

Passing the public checks verifies the examples and interfaces they cover. It does not replace checking assumptions, derivations, and required edge cases.

## 8. Check your understanding

Try these without looking back:

1. Why is the Poisson MLE the sample mean?
2. What happens when all observed Poisson counts are zero?
3. Why does independence appear in the SE derivation?
4. Can the observed absolute error exceed one SE?
5. Why does optimizing eta avoid a positivity constraint on sigma?
6. Why sum log densities instead of multiplying densities?
7. Why is `ddof=0` appropriate for checking the Normal MLE?
8. Why can alert be impossible after one transition but possible after two?
9. What is the inverse CDF for density 2x on `[0, 1]`?
10. Why is the smallest rejection envelope M = 2?
11. Why is a proposal x accepted with probability x?
12. How many proposals are expected for 4,000 accepted values?
13. What happens to sample-mean MCSE if the accepted sample size quadruples?
14. Does using the same seed make two different sampling algorithms produce identical samples?

### Short answer key

1. Differentiating the log-likelihood gives lambda_hat = total count / number of intervals.
2. The MLE is zero, the allowed boundary value.
3. Independence makes covariance terms vanish, so the variance of the sum is the sum of variances.
4. Yes. SE is not a deterministic error bound.
5. exp(eta) is positive for every finite real eta in the mathematical parameterization.
6. Log sums avoid underflow from multiplying many tiny densities and are easier to optimize.
7. The likelihood variance estimate divides by n.
8. The path idle to checking to alert has positive probability.
9. sqrt(u), because F(x) = x squared on the support.
10. The maximum ratio f/g equals 2.
11. f(x)/(M*g(x)) = 2x/2 = x.
12. 8,000 proposals on average; the realized total can differ.
13. It halves, because it scales as 1/sqrt(n).
14. No. Different algorithms use the random stream differently.

## 9. Connections to the other assignments

- [Assignment 1 revision](Assignment_1_Revision_Report.md) distinguishes theorem guarantees from simulation frequencies and emphasizes input validation and assumptions.
- [Assignment 3 revision](Assignment_3_Revision_Report.md) uses Markov transition rows to predict busy days, then evaluates fixed prediction rules with a bounded-loss interval.
