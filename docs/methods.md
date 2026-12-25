# Methods

## Two covariances

The analyst fits $y = W\beta + X\tau + e$ with fixed replicates $W$ and a *working* covariance $V_A$ up to scale. The field has the *true* covariance $V$. Let

$$M = V_A^{-1} - V_A^{-1}W(W^\top V_A^{-1}W)^{-1}W^\top V_A^{-1}, \qquad G = \left(X^\top M X + \tfrac1v\mathbf 1\mathbf 1^\top\right)^{-1}, \qquad T = (I - \tfrac1v\mathbf 1\mathbf 1^\top)\thinspace G X^\top M .$$

The centred treatment estimates are $Ty$. They are unbiased whatever $V$ is.

**True variance.** Since $\operatorname{var}(Ty) = T V T^\top$, the average variance of a pairwise difference is

$$\nu = \frac{2}{v-1}\operatorname{tr}(T V T^\top).$$

**Reported variance.** The analyst estimates the scale by $\hat\sigma^2 = y^\top P y / f$ with $P = M - MXGX^\top M$ and $f$ residual degrees of freedom. Its expectation is $\operatorname{tr}(PV)/f$, so on average the report is

$$\nu_{\text{rep}} = \frac{2}{v-1}\thinspace \frac{\operatorname{tr}(PV)}{f}\thinspace \big(\operatorname{tr}G - 1\big).$$

**Honesty** is $\nu_{\text{rep}}/\nu$. It is 1 if $V_A$ is proportional to $V$. By the Gauss–Markov theorem $\nu$ is then also smallest among all working models.

**Efficiency** in the table is the best $\nu$ found among all listed layouts for that truth, divided by $\nu$. In the command line tool the numerator is the average of 30 random shuffles inside the replicates.

## The fields

All covariances are scaled to an average variance of 1.

- AR(1)×AR(1): $0.8\cdot 0.6^{|\Delta r| + |\Delta c|} + 0.2\thinspace [i=j]$.
- Matérn 3/2: $(1+h)e^{-h}$ with $h = \sqrt3\thinspace \lVert D R\thinspace \Delta\rVert$, where $R$ is a rotation by 30° and $D$ divides by the lengths 5 and 2.5 plots; nugget 0.1.
- Linear slope: covariance $\propto z_i^\top z_j$ of a plane with independent normal slopes in both scaled coordinates (70 %), plus independent errors.
- Smooth surface: $B B^\top$ for a tensor product of cubic B-splines, six in each direction, with independent coefficients (80 %), plus independent errors. This is the prior behind a ridge-penalised spline surface.
- Season mean: with $\psi(u) = u^2 + 1$ and Gneiting's covariance $C(h,u) = \psi^{-1}\exp(-0.5\thinspace h/\psi^{1/2})$, the mean of six visits has covariance $\tfrac{1}{36}\sum_{s,t}C(h, s-t)$, scaled to 90 %, plus 10 % nugget.
- Machine strips: one random level for each column (60 %), plus independent errors.

## Compromise layouts

Let $\nu_k(d)$ be the variance of layout $d$ if field $k$ is true and correctly analysed, and $\nu_k^\ast$ the best value found for that field alone. The compromises minimise

$$\frac17\sum_k \frac{\nu_k(d)}{\nu_k^\ast} \qquad\text{or}\qquad \max_k \frac{\nu_k(d)}{\nu_k^\ast}$$

by swap descent inside the replicates from 10 random starts. Dividing by $\nu_k^\ast$ matters. Without it the worst case would always be the field with independent errors, where all complete-block layouts are equal, and the search would have nothing to improve.

## Lost plots and heavy tails

These are simulated: 3000 trials for each line, AR(1)×AR(1) truth and analysis, treatment effects with SD 1, 20 % of the plots lost.

| Kind | Which plots are lost |
| --- | --- |
| MCAR | any, at random |
| MAR | plots near a flooded corner of the field |
| MNAR | the lowest yields, with some randomness |

Coverage is the share of 95 % t intervals of pairwise differences that contain the truth. *Usable* is the share of trials in which all treatments can still be compared. With MNAR losses the poor treatments lose most plots. The result is a bias that no analysis of the remaining plots can see.

For heavy tails every error is multiplied by an independent factor so that it follows a t distribution with 3 degrees of freedom and the same variance. The factors also weaken the correlation between plots, which is why the mean squared error rises.

## Checks

- With the right working model honesty is 1 and no other working model has a smaller variance, for all seven fields.
- The formula for $\nu$ agrees with 3000 simulated trials within 5 %.
- Intervals cover 95 % when the model is right.
- The season mean is not separable: its correlation at lag (1, 1) differs from the product of the two single lags.
- The page and the Python code agree to nine digits.
