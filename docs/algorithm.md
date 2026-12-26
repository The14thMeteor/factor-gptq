# How Factor GPTQ computes the block updates

[GPTQ](https://arxiv.org/abs/2210.17323) rounds one column of weights at a
time. After each rounding step it adjusts the remaining columns to
compensate for the error.

For a layer with $n$ inputs, the dense Hessian has $n^2$ entries. Factor
GPTQ approximates it by a diagonal matrix and a term of rank at most $r$.
All earlier corrections to a block then share the same right factor,
so we can store their combined coefficients in just $r$ columns.

## Layer reconstruction

Let $X\in\mathbb{R}^{N\times n}$ contain $N>0$ unpadded calibration inputs.
Let $W,Q\in\mathbb{R}^{m\times n}$ be the original and dequantized weights.
For one output feature, write the corresponding rows as $w^\top$ and $q^\top$.
Treat $q$ as a continuous variable. The mean squared change in this
output and its Hessian are

$$
\ell(q)=\frac{1}{N}\lVert X(w-q)\rVert_2^2,\qquad
H=\nabla_q^2\ell=\frac{2}{N}X^\top X.
$$

Every output row uses the same $H$, twice the uncentered second moment
of the calibration inputs. This objective measures the change in one
layer's output. We measure [perplexity](results.md#perplexity) on the
full model after export.

## Nyström approximation with a diagonal correction

Draw $\Omega\in\mathbb{R}^{n\times r}$ once with independent Gaussian
entries of mean zero and variance $1/n$. For each batch $X_b$ we need
only the column sums of squares and the product $X_b^\top(X_b\Omega)$.
Accumulating them gives the diagonal $h$ and a sketch $Y$ of $H$ in one pass.

$$
h_i=\frac{2}{N}\sum_{k=1}^N X_{ki}^2=H_{ii},\qquad
Y=\frac{2}{N}\sum_b X_b^\top(X_b\Omega)=H\Omega.
$$

The [Nyström approximation](https://arxiv.org/abs/1706.05736) is
$Y(\Omega^\top Y)^\dagger Y^\top$, where $\dagger$ denotes the Moore–Penrose
pseudoinverse. We symmetrize $\Omega^\top Y$ and keep eigenvalues above
$r\,\epsilon_{\mathrm{FP32}}\lambda_{\max}$, where $\epsilon_{\mathrm{FP32}}$ is
machine epsilon. Let $\Lambda_+$ contain the retained eigenvalues and
$V_+$ the corresponding orthonormal eigenvectors. Then

$$
U=YV_+\Lambda_+^{-1/2},\qquad
d_i=h_i-\lVert U_{i,:}\rVert_2^2,\qquad
\widehat H=\operatorname{diag}(d)+UU^\top.
$$

To see why $d_i\ge 0$, set $G=H^{1/2}\Omega$. Since $\Omega^\top Y=G^\top G$,
$G V_+\Lambda_+^{-1/2}$ has orthonormal columns in exact arithmetic.
With $\Pi$ the orthogonal projector onto their span, we have
$UU^\top=H^{1/2}\Pi H^{1/2}\preceq H$.

The code pads $U$ to $r$ columns with zeros. If roundoff makes a row's
squared norm exceed $h_i$, it rescales that row before computing
$d_i=\max(0,h_i-\lVert U_{i,:}\rVert_2^2)$. This preserves the diagonal of
$H$ up to roundoff. The off-diagonal entries remain approximate.
$UU^\top$ has rank at most $r$, while $\widehat H$ can have full rank.

## Column order and damping

Use the same order for the columns of $W$, the rows of $U$ and the entries
of $d$. The [standalone API](usage.md) defaults to decreasing $h_i$ and
keeps each column's original quantization group.

If all inputs are zero or the calibration set is empty, the solver uses
round-to-nearest (RTN) on the original weights. Otherwise, set $a_i=1$
when $h_i=0$ and $a_i=0$ elsewhere. Zero the weight columns with $a_i=1$
and replace their Hessian diagonal entries by one before adding damping.

$$
M=D+UU^\top,\qquad
D=\operatorname{diag}(d+a)+\lambda I,\qquad
\lambda=\text{damping}\cdot\operatorname{mean}(h+a).
$$

## GPTQ block updates

Assume $M$ is positive definite. Let $R$ be the upper Cholesky factor of
the **inverse**, so $R^\top R=M^{-1}$. Partition the columns into a
quantized prefix $P$, the current block $B$ and the remaining columns $J$.
Write $U_B$ for the rows of $U$ in $B$ and $D_B$ for the corresponding
diagonal block.

For the suffix $F=B\cup J$, triangularity gives
$M_{FF}=R_{FF}^{-1}R_{FF}^{-\top}$. Hence $R_{FF}^\top R_{FF}=(M_{FF})^{-1}$.
Taking the first block row of this identity and using the Schur complement
of $M_{JJ}$ gives

$$
\begin{aligned}
K_B &= M_{BB}-M_{BJ}(M_{JJ})^{-1}M_{JB},\\
R_{BB}^\top R_{BB} &= K_B^{-1},\\
R_{BJ} &= -R_{BB}M_{BJ}(M_{JJ})^{-1}.
\end{aligned}
$$

Let $T_B$ be the weights entering the block. When column $j$ is reached,
its current value $t_j$ includes the corrections from earlier columns in
the block. GPTQ rounds it to $q_j$ and subtracts $e_j R_{jk}$ from each
later column $k$, where $e_j=(t_j-q_j)/R_{jj}$. Stacking the errors gives

$$
E_B R_{BB}=T_B-Q_B,\qquad
\Delta W_J=-E_B R_{BJ}.
$$

### Block updates when the diagonal is positive

When $D$ is positive definite, define

$$
V=D^{-1}U,\qquad S_J=I+U_J^\top V_J,\qquad A_B=U_B S_J^{-1}.
$$

By the Woodbury identity, $(M_{JJ})^{-1}U_J=V_J S_J^{-1}$.
Since $M_{BJ}=U_B U_J^\top$, we get
$M_{BJ}(M_{JJ})^{-1}=A_B V_J^\top$ and hence

$$
K_B=D_B+A_B U_B^\top,\qquad
\Delta W_J=(E_B R_{BB} A_B)V_J^\top.
$$

A right-to-left pass accumulates $S_J$, excluding the current block.
Let $P_b$ be the reversal matrix of size $b$.
If $L L^\top=P_b K_B P_b^\top$ is a lower Cholesky
factorization, then $R_{BB}=P_b^\top L^{-1}P_b$. The implementation uses
triangular solves.

All earlier corrections to block $B$ share the right factor $V_B^\top$.
Accumulate their left factors in $Z\in\mathbb{R}^{m\times r}$, initially
zero. Form $T_B$ before rounding and update $Z$ afterwards.

$$
T_B=W_B+ZV_B^\top,\qquad
Z\leftarrow Z+E_B R_{BB}A_B.
$$

In [the solver](../src/factor_gptq/factor.py), `upper` is $R_{BB}$,
`scaled` is $V$, `gain` is $R_{BB}A_B$ and `state` is $Z$.

### Handling zeros on the diagonal

Without damping, $D$ may be singular even when $M$ is positive definite.
For example, $D=\operatorname{diag}(0,1)$ and $U=(1,1)^\top$ give
$M=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$, with determinant one.

Eliminate blocks from right to left, starting with $C=I$. After eliminating
$J$, the matrix on $\mathcal{I}=P\cup B$ has the form
$D_{\mathcal{I}}+U_{\mathcal{I}} C U_{\mathcal{I}}^\top$.
Taking the Schur complement of block $B$ gives

$$
\begin{aligned}
A_B &= U_B C, & K_B &= D_B + A_B U_B^\top,\\
L_B &= K_B^{-1}A_B, & C &\leftarrow C-A_B^\top L_B.
\end{aligned}
$$

Apply the block identities to the entire prefix $P$ and suffix
$F=B\cup J$. After rounding $P$, the corrected suffix satisfies

$$
T_F-W_F=-E_P R_{PF}=(W_P-Q_P)M_{PF}(M_{FF})^{-1}.
$$

Here $T_F$ minimizes the quadratic with $Q_P$ fixed. Eliminating $J$
from the system gives $(T_B-W_B)K_B=(W_P-Q_P)U_P A_B^\top$.
Thus the state tracks the error relative to the original weights,
$Z=(W_P-Q_P)U_P$, and the updates become

$$
T_B=W_B+ZL_B^\top,\qquad
Z\leftarrow Z+(W_B-Q_B)U_B.
$$

This reverse pass uses FP64, then casts the factors back to FP32.
The solver falls back to RTN for a layer if factorization fails or if
the square of a Cholesky diagonal entry falls at or below the numerical
tolerance.

## Refitting group scales

After rounding, we can adjust the group scales once before releasing
$d$ and $U$. Work in the original column order. For one output row, let
$c_i$ be the fixed INT4 code, $g(i)$ its group and $s_j$ the initial
scale of group $j$. Define $B_{ij}=c_i s_j$ if $g(i)=j$ and zero
otherwise. For a relative scale change $\delta$, the new weight vector
is $q+B\delta$, where $q=B\mathbf{1}$. The initial residual is $e=w-q$.

We minimize the damped reconstruction error
$(e-B\delta)^\top M_s(e-B\delta)$, with

$$
M_s=D_s+UU^\top,\qquad D_s=\operatorname{diag}(d)
+\text{damping}\cdot\operatorname{mean}(\operatorname{diag}(\widehat H))I.
$$

This uses the original calibration statistics, before the substitution
for zero diagonal entries in the rounding step. Since groups have
disjoint supports, $A=B^\top D_s B$ is diagonal. With $V=B^\top U$,
the normal equations are

$$
(A+VV^\top)\delta=B^\top D_s e+V(U^\top e).
$$

The [solver](../src/factor_gptq/refit.py) processes up to 256 rows at a
time. For $k$ groups per row it solves a $k\times k$ system directly
when $k\le 2r$. Otherwise it uses the Woodbury identity to reduce the
system to $r\times r$. Both versions reuse $d$ and $U$. Groups with
only zero codes keep their scales. If a solve fails, the row stays
unchanged.

We clip each component of the unconstrained solution to $[-0.2,0.2]$
and round the updated scales to their storage dtype. Clipping can
increase the error when groups interact. We accept an update only if
the stored scales reduce the quadratic for that row. For BF16 or FP16
weights we also compare the old and new errors after rounding the
products of codes and scales to the layer's dtype. Both checks use
FP32 arithmetic and the same $d$ and $U$.

The [tests](../tests/test_refit.py) compare both solves with a dense
FP64 reference. They include examples where clipping or weight rounding
reverses a gain. These checks concern the layer's approximate quadratic.
Perplexity and task accuracy require [separate evaluation](results.md#scale-refitting).

## Equivalence and memory use

For a fixed $M$, both block recurrences give the same rounded weights as
dense GPTQ in exact arithmetic, provided the column order, grid and
rounding rule agree. The [reference test](../tests/test_quantize.py)
forms $M$ explicitly and quantizes one column at a time. The approximation
enters when we replace $H$ by $\widehat H$. In floating point, a small
difference near a rounding threshold can also change an INT4 code.

Calibration stores $\Omega$, $Y$ and $h$, or $n(2r+1)$ FP32 values.
At $n=9728$ and $r=128$ that is 9.54 MiB per layer, compared with 361 MiB
for the full Hessian. Both APIs keep the dense matrix when $n\le 2r+1$.

With block size $b$, the solver stores $O(nb+nr)$ block factors and
$O(mr)$ running state in addition to the weights. A full-width block
still costs $O(n^2)$. [Peak GPU memory](results.md) also includes the
model, activations, observer state and temporary buffers.
