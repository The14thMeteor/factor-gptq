# How the factor solve works

Let $X$ contain $N$ unpadded input rows of width $n$. We want the output of
one linear layer with weights $W$ to change as little as possible after
rounding to $Q$. For one output row the squared reconstruction loss has
Hessian $H=2X^\top X/N$. This is a local reconstruction objective. It makes
no guarantee about a model's next-token loss.

## One pass over calibration rows

Draw a seeded Gaussian matrix $\Omega\in\mathbb R^{n\times r}$ using a local
generator. For each input batch accumulate the column sums of squares and
$X_b^\top(X_b\Omega)$. Applying the normalization gives the empirical
diagonal $h$ and $Y=H\Omega$. Let $V\Lambda V^\top$ be the eigendecomposition
of the symmetrized $\Omega^\top Y$. Retain positive eigenvalues above
$r\epsilon\lambda_{\max}$ in FP32. Form

$$
U=Y V \Lambda^{-1/2},\qquad
d_i=\max(0,h_i-\lVert U_{i,:}\rVert_2^2),\qquad
\widehat H=\operatorname{diag}(d)+UU^\top.
$$

The implementation scales down rows of $U$ whose energy exceeds $h_i$
through roundoff before computing $d$. This retains the empirical diagonal
up to floating-point error. Off-diagonal entries are approximate. Two
different matrices with identical diagonals can yield different int4 codes.

The sketch retains $n(2r+1)$ FP32 values. A dense matrix retains $n^2$.
For $n=9728$ and $r=128$, these are 9.54 and 361 MiB per layer. Both APIs
keep the dense representation when $n\le 2r+1$. Peak conversion memory
also includes live weights, activations, observer state, block factors,
temporary buffers and packing.

## GPTQ for the chosen matrix

Apply the column order once to both weights and factor rows. Groups remain
attached to the original column in the standalone reference. Let $D$ be the
diagonal residual after damping and treatment of unused features. First
assume $D>0$. Write $M=D+UU^\top$ in that order. Dense GPTQ would use
the upper triangular $R$ satisfying $R^\top R=M^{-1}$.

For the current block $B$ and all remaining columns $J$ define

$$
S_J=I+U_J^\top D_J^{-1} U_J,\qquad
A_B=U_B S_J^{-1},\qquad
K_B=D_B+A_B U_B^\top .
$$

By the Woodbury identity, $M_{BJ}M_{JJ}^{-1}=A_B U_J^\top D_J^{-1}$.
The Schur complement of $M_{JJ}$ is $K_B$. Block inversion therefore gives

$$
R_{BB}^\top R_{BB}=K_B^{-1},\qquad
R_{BJ}=-R_{BB} A_B U_J^\top D_J^{-1}.
$$

After eliminating the first block, the trailing triangular factor is the
upper Cholesky factor of $M_{JJ}^{-1}$. This proves the recurrence for
successive suffixes. We accumulate $S_J$ right to left, solve small
triangular systems, and obtain $R_{BB}$ by reversing a Cholesky factorization
of the row- and column-reversed $K_B$. No inverse of size $n$ is needed.

The native GPTQ block routine returns normalized errors $E_B$. If $T_B$
is the block input before within-block compensation, then
$E_BR_{BB}=T_B-Q_B$. The usual correction on future columns is
$-E_B R_{BJ}$. Start a matrix $Z$ of shape (output rows, rank) at zero.
When visiting $B$, use

$$
T_B=W_B+Z(D_B^{-1}U_B)^\top,\qquad
Z\leftarrow Z+E_B R_{BB} A_B.
$$

This is the same block correction in exact arithmetic for the **same**
matrix $M$, order, grid and rounding rule. The approximation is in the
choice of $M$. Finite precision near rounding thresholds can still change
the codes. [The independent test](../tests/test_quantize.py) materializes
that matrix and solves column by column.

## Edge cases

- With positive damping, unused input columns are zeroed unless the whole
  layer is empty. A wholly empty layer uses round-to-nearest (RTN) on its
  original weights. The standalone API rejects nonfinite inputs.
- Zero residual variance at zero damping can coexist with invertible $M$.
  The solver then uses FP64 elimination. Starting with $C=I$ on the right,
  compute $A=U_B C$, $K=D_B+A U_B^\top$, $L=K^{-1}A$ and update
  $C\leftarrow C-A^\top L$. Forward compensation uses
  $T_B=W_B+ZL^\top$ and $Z\leftarrow Z+(W_B-Q_B)U_B$. This avoids division
  by a zero residual. Failed pivots select RTN separately for each layer.
- For fixed block width $b$ the persistent block factors require
  $O(n b+n r)$ space, plus the output-row by rank state. Workspace for the
  small solves is bounded by a fixed number of blocks. A block covering
  the entire layer still costs $O(n^2)$.

## Background

The rounding and error feedback follow [Frantar et al., GPTQ](https://arxiv.org/abs/2210.17323).
For the sketch, see [Tropp et al., Fixed-Rank Approximation of a Positive-Semidefinite Matrix from Streaming Data](https://arxiv.org/abs/1706.05736).
The diagonal correction and blocked implementation here are described so they
can be checked independently. No priority claim is made.
