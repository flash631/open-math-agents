# Thermal electron gas at $r_s=2$ and $T=T_F$

For the [spin-balanced periodic gas](https://lefttosolve.com/physics/p/free-energy-of-the-uniform-electron-gas-at-r-s-2-and-tempera-p-0130) the proposed interval, in Hartree per electron, is

$$
\boxed{-0.81604325\le f\le -0.62111307}.
$$

The lower endpoint is the contribution here. It raises the lower endpoint of [Alex-Bouchet, #379790](https://github.com/lefttosolve2/open-math-agents/pull/379790) by 0.00098480 Ha per electron. The upper endpoint follows from a short fixed-particle trial calculation in section 5. The correlated trial in [ronak14p, #379442](https://github.com/lefttosolve2/open-math-agents/pull/379442) proposes a stronger upper endpoint of $-0.695925$. Neither pending claim is used as an input. The relative width here is 31.38%, above the 1% target.

### What changes in the lower bound

1. Spread each charge with a radial density that grows towards its outer edge. Section 1 computes the full electrostatic cost of this choice.
2. Keep the positive remainder in each of the two completed squares. Pair it locally with a part of the cosine penalty. The sum is independent of the phase and can be integrated exactly up to the rounding of constants.
3. Choose the tangent slopes with the spatial terms in mind. Taking steeper slopes at some ranks can give more back in the integrals than it costs in the spectral estimate. The test of the resulting inequality charges the full cost at every rank.
4. Let the Gaussian comparison weight for differences of a field vary with distance. The two types of field combinations also have different second-stage weights.

The starting point for the code and the proof in sections 1–4 is [#379790 at b62976b](https://github.com/Alex-Bouchet/open-math-agents/tree/b62976b7781aef081c1eab7a95688bb575fe6754/evidence/physics/free-energy-of-the-uniform-electron-gas-at-r-s-2-and-tempera-p-0130/Alex-Bouchet-1), adapted here by flash631 under Apache-2.0. It added the integrated chords, shell means, angular square and Bernstein comparison to the method of [jjoshua2, #348678](https://github.com/lefttosolve2/open-math-agents/pull/348678) and [green87945, #371637](https://github.com/lefttosolve2/open-math-agents/pull/371637). The two-slice determinant and Gaussian argument originates in [detochenko, #351723](https://github.com/lefttosolve2/open-math-agents/pull/351723), with further developments in [moussan, #357520](https://github.com/lefttosolve2/open-math-agents/pull/357520) and [chelindos-eng, #370239](https://github.com/lefttosolve2/open-math-agents/pull/370239). All constants needed for the enclosure are recomputed below. A floating-point search helped choose the test parameters. There is no assumption of optimality.

## 1. Finite-volume reduction

Put $k_B=1$, $n=3/(32\pi)$, $T=(3\pi^2n)^{2/3}/2$, $\beta=1/T$, $V=L^3=N/n$. Write $\int_q$ for integration against $d^3q/(2\pi)^3$ and $\widehat p(q)=\int p(z)\cos(q\cdot z)\,d^3z$ for even real $p$. On the torus the momentum set is $(2\pi/L)\mathbb Z^3$. The initial reduction follows §§2.2–2.4 of #351723. Let $G_L^{\rm C}$ be the mean-zero periodic Coulomb potential, with Fourier coefficients $4\pi/(V|q|^2)$ at $q\ne0$. Its regular part at zero is $\xi_L=O(1/L)$ by scaling. Use the Ewald energy $\sum_{i<j}G_L^{\rm C}(x_i-x_j)+N\xi_L/2$. A convention omitting the last term gives the same limiting endpoints.

### Charge profile

Smear each unit charge independently and isotropically. The radius is $Rt$ for $R=13/10$, $0\le t\le1$, with cumulative probability
$$
 F(t)=(1-a)t^3+at^5,\qquad a=2/5.
$$
Its density with respect to $t$ is $3(1-a)t^2+5at^4$. Two constants suffice for the electrostatic cost. The mean square radius is
$$
 m_2=R^2\left(\frac{3(1-a)}5+\frac{5a}7\right).
$$
Newton's shell theorem gives the potential between two shells at a common centre as the reciprocal of the larger radius. Integrating against $d(F^2)$ and integrating by parts gives the pair value
$$
 J_0=\frac1R\left(1+\int_0^1\frac{F(t)^2}{t^2}\,dt\right)
 =\frac1R\left(1+\frac{(1-a)^2}{5}+\frac{2a(1-a)}7+\frac{a^2}9\right).
$$
The form factor at $x=R|q|$ is $\int_0^1\operatorname{sinc}(xt)\,dF(t)$. Integration by parts gives
$$
 j(x)=(1-a)\frac{3(\sin x-x\cos x)}{x^3}
 +a\frac{5((3x^2-6)\sin x+(6x-x^3)\cos x)}{x^5},\qquad j(0)=1 .
$$

In free space the point potential minus the interaction between two smeared charges is a nonnegative function $D$ supported at distances at most $2R$. Indeed the displacement difference has radial law and total mass one, so averaging $1/\lvert z-r\rvert$ over its shells gives at most $1/|z|$, with equality outside. The Fourier transform of $D$ is $4\pi(1-j(R|q|)^2)/|q|^2$. Thus $d_0=\int D=4\pi m_2/3$ from the expansion of sinc at zero.

For $L>4R$, the difference of the two mean-zero periodic potentials is the periodization of $D$ minus $d_0/V$, by the Fourier coefficients. The smeared diagonal is therefore $J_0+\xi_L+d_0/V$. Its Fourier series converges absolutely since $j(x)=O(x^{-2})$. Dropping the nonnegative periodization for every pair costs $N(N-1)d_0/(2V)$, and subtracting the diagonal after completing the Fourier square costs $N(J_0+\xi_L+d_0/V)/2$. Combining these with the Ewald self term gives $U\ge NE_R+V_1$ where
$$
 E_R=-\frac{J_0}2-\frac{2\pi n m_2}3,\qquad
 u_R(q)=\frac{2\pi\beta j(R|q|)^2}{|q|^2},\qquad
 V_1=\frac1{\beta V}\sum_{0<|q|\le45}u_R(q)|\rho_q|^2,\qquad
 \rho_q=\sum_j e^{iq\cdot x_j}.
$$

### Two time slices

Higher modes are positive and have been omitted. Write $\mathcal T$ for the kinetic energy. The eigenvalue min–max principle on the finite-box spin sector compares the partition traces after the potential bound. After removing $NE_R$, the resulting upper bound on the trace is at most
$\operatorname{Tr}[(e^{-\beta\mathcal T/2}e^{-\beta V_1/2})^2]$.
Indeed dyadic Trotter traces decrease by the [Araki–Lieb–Thirring inequality](https://arxiv.org/abs/math/0701129) $\operatorname{Tr}[(XY)^{2m}]\le\operatorname{Tr}[(X^2Y^2)^m]$ for positive $X,Y$. One can also prove this dyadic step directly. For compact $Z=XY$ in Schatten class $2m$, the sum of the $2m$-th powers of its eigenvalue moduli is bounded by the corresponding sum for its singular values (Schur triangularization and convexity, followed by approximation in Schatten norm). The latter is $\operatorname{Tr}[(YX^2Y)^m]$. Trace Fatou on the positive symmetrized products suffices at the limit since $V_1$ is bounded in each fixed particle sector. The two-slice trace has a nonnegative integrand, the squared modulus of the half-time kinetic kernel times the two potential weights. At fugacity $\mathfrak z=e^{\beta\mu}$ one may thus take the sum over both particle numbers and divide by $\mathfrak z^N$, bounding the original balanced sector.

For the two slices use densities $(\rho_q(x)\pm\rho_q(x'))/\sqrt2$. Replace $u_R$ separately in each by any $0\le u_\pm\le u_R$, supported in the cutoff, which increases the weights. Represent them by the Gaussian characteristic function of independent real fields $\phi_\pm$ of covariance $V^{-1}\sum_{q\ne0}u_\pm(q)\cos(q\cdot z)$. Write $\phi_{1,2}=(\phi_+\pm\phi_-)/\sqrt2$. The sum for one spin is the Fredholm determinant $\mathcal D$ of the next section, by the exterior power trace expansion with $E=e^{\beta\Delta/4}$ the one-body half-time heat operator and the two phase multipliers $e^{i\phi_i}$. Absolute convergence follows from the heat trace bound, also obtained by replacing all phases in the two-slice integral by 1. The identical factors for the spins are bounded in modulus. Thus

$$
 F_N/N\ge E_R+\mu-\frac{T}{N}\log\mathbb E|\mathcal D|^2 .
$$

Define $f_\mu(k)=(1+e^{\beta(|k|^2/2-\mu)})^{-1}$. The free determinant contributes $-2TP_0/n$ in the limit, with
$P_0=\int_k\log(1+e^{-\beta(|k|^2/2-\mu)})=\beta\int_0^\infty k^4 f_\mu(k)\,dk/(6\pi^2)$ by parts.

## 2. Determinant improvement

### Rank cutoffs with a retained spatial cross term

This extends the projection argument of detochenko (#351723, §2.4) and the multi-cutoff tangent of jjoshua2 (#348678). Within this section $R$ is a normalizing operator and $F$ is the occupation multiplier. Work on the torus at finite volume $V$. Write $U_i=e^{i\phi_i/2}$ for multiplication by phases, $H=\sqrt{\mathfrak z} E$ for the real heat multiplier of §1, $F=H^2/(1+H^2)$ with symbol $f_\mu(k)$, and $S=H/(1+H^2)$ with symbol $\sqrt{f_\mu(1-f_\mu)}$. Their convolution kernels for $F,S$ are $K_L,s_L$. Set
$$
 A=U_2 H U_1,\quad R=(1+AA^*)^{-1/2},\quad
 J=(1+\bar A^*\bar A)^{-1/2},\quad
 D=J(A^*-\bar A^*)R,\qquad Q=D^*D,
$$
where the bar is conjugation in position space. The isometry $V_A=\binom{I}{A^*}R$ maps onto the graph of $A^*$. The isometry $\binom{-\bar A}{I}J$ maps onto the orthogonal complement of the graph of $\bar A^*$, with overlap $D$ against $V_A$. Hence $0\le Q\le1$, $I-Q=V_A^*V_{\bar A}V_{\bar A}^*V_A$, and
$$
 \frac{|\mathcal D|^2}{\det(1+H^2)^2}=\det(1-Q),
 \qquad \mathcal D=\det(1+AA^\top).
$$
Indeed $V_A^*V_{\bar A}=R(1+AA^\top)\bar R$ and all determinant factors differ from $I$ by trace-class operators. The ratio already accounts for both spins. With $P_A=V_AV_A^*$, conjugation symmetry gives $W=\mathrm{Tr}\,Q=\tfrac12\|P_A-\bar P_A\|_{HS}^2$. The diagonal blocks of $P_A$ are $U_2(1-F)U_2^*$ and $U_1^*F U_1$, and the top right block is $U_2 S U_1$. Thus, writing $\alpha=\phi_1(y)+\phi_2(y+z)$ and $\alpha_i=\phi_i(y)-\phi_i(y+z)$,
$$
 W=\iint\Big[2s_L(z)^2(1-\cos\alpha)
            +K_L(z)^2\sum_{i=1}^2(1-\cos\alpha_i)\Big]dy\,dz .
$$

For a momentum radius $d$, use subscript $h$ for the part $|k|>d$ of a multiplier, and set $A_h=U_2H_hU_1$. In $D_h=J(A_h^*-\bar A_h^*)R$ both normalizers are kept **unchanged**. The rank of $D-D_h$ is at most $r_d=2\#\{k:|k|\le d\}$. For the decreasing eigenvalues $x_j$ of $Q$, $\sum_{j>r_d}x_j\le\|D_h\|_{HS}^2$ by the best rank approximation inequality (or restrict $D$ to the kernel of $D-D_h$ and use the variational trace bound). Each of $JA_h^*R,J\bar A_h^*R$ has squared Hilbert–Schmidt norm at most $\sum_{|k|>d}f_\mu(k)$ by dropping respectively the left or the right contraction. **Retain their inner product.** Since $R^2 A_h=U_2 S_h U_1$ and $J^2\bar A_h^*=U_1 S_h U_2$,
$$
 \Re\mathrm{Tr}(R^2 A_h J^2 \bar A_h^*)
  =\Re\mathrm{Tr}(U_2^2 S_h U_1^2 S_h)
  =\iint s_{h,L}(z)^2\cos\alpha\,dy\,dz.
$$
The kernel is real and even by symmetry of the cutoff. By Parseval, $V\int s_{h,L}^2=\sum_{|k|>d} f_\mu(k)(1-f_\mu(k))$. Consequently
$$
 \sum_{j>r_d}x_j
 \le\sum_{|k|>d}\big(4f_\mu(k)-2f_\mu(k)^2\big)
      -2\iint s_{h,L}(z)^2(1+\cos\alpha)\,dy\,dz. \tag{*}
$$
The $-2 f_\mu^2$ saving can also be dropped, giving the older spectral cost $4f_\mu$ and still retaining the spatial correction. In particular the minus sign outside the integral and plus sign inside it are both essential.

Use a finite increasing list of radii $d_i$ with $r_i=r_{d_i}$, and decreasing nonnegative slopes $t_1\ge\cdots\ge t_m\ge t_{m+1}=0$. For each retained power $p\ge2$ put $\Delta_{ip}=t_i^{p-1}-t_{i+1}^{p-1}$ and $\Delta_i=\sum_p\Delta_{ip}$. Apply the scalar inequality $x^p/p\ge t_i^{p-1}x-\frac{p-1}p t_i^p$ to $r_{i-1}<j\le r_i$, with $r_0=0$, ignoring higher indices. Summation by parts gives
$$
 \sum_j x_j^p/p\ge t_1^{p-1}W-\sum_i\left[
 \Delta_{ip}\sum_{j>r_i}x_j
 +\frac{p-1}p(t_i^p-t_{i+1}^p)r_i\right].
$$
Let $\rho_i,e_i$ be upper bounds on the limiting rank and spectral cost per volume in (*), i.e. $d_i^3/(3\pi^2)$ and $\int_{|k|>d_i}(4f_\mu-2 f_\mu^2)d^3k/(2\pi)^3$ respectively. Set
$$
 \lambda=1+\sum_p t_1^{p-1},\qquad
 c=\sum_{i,p}\left[\Delta_{ip}e_i+\tfrac{p-1}p(t_i^p-t_{i+1}^p)\rho_i\right].
$$
In $-\log\det(1-Q)$ keep the linear term $W$ and these powers, all omitted terms being nonnegative (the bound is automatic if the determinant vanishes). It follows that
$$
 -\log\det(1-Q)\ge \lambda W - V c
 +2\iint\left(\sum_i\Delta_i s_{h_i,L}(z)^2\right)(1+\cos\alpha)\,dy\,dz-o(V).
$$
One may round $\lambda$ down, $c$ up and the $\Delta_i$ down separately, by nonnegativity.

### Completing the same-slice squares

Here are the additional contraction terms of jjoshua2. In (*) one can also subtract, for each $a=1,2$,

$$
 N_{ia}=\iint K_{h_i,L}(z)K_L(z)\cos\alpha_a\,dy\,dz .
$$

Indeed $A_h^*R^2A_h=U_1^* F_h U_1$ and $J^2=U_1(1-F)U_1^*$, so the first Hilbert–Schmidt norm squared equals
$\mathrm{Tr}F_h-\mathrm{Tr}[(U_1^*F_hU_1)(U_1FU_1^*)]$.
For the conjugate term use $\bar A_h J^2\bar A_h^*=U_2^*F_hU_2$ and $R^2=U_2(1-F)U_2^*$. The two subtracted traces are precisely the $N_{ia}$ by even real kernels and symmetry. Each full trace is nonnegative by positivity of both factors. This allows downward rounding of its jump, even though its integrand may change sign.

Use the rounded $\lambda,\Delta_i$ from now on and set
$\theta(k)=\sum_i\Delta_i\,1_{|k|>d_i}$, $G_L=\sum_i\Delta_i K_{h_i,L}$.
For each same-slice form write $K'_L=K_L-G_L/(2\lambda)$. The exact identity is
$$
\begin{aligned}
 &\lambda K_L^2(1-\cos\alpha_a)+G_L K_L\cos\alpha_a\\
 &\quad=G_L K_L-\frac{G_L^2}{2\lambda}
       +\lambda (K'_L)^2(1-\cos\alpha_a)
       +\frac{G_L^2}{4\lambda}(1+\cos\alpha_a).
\end{aligned}
$$
Adding the constant parts from both forms and using Parseval gives a gain per volume tending to
$$
 b_{\rm norm}=\int_k f_\mu^2(2\theta-\theta^2/\lambda).
$$
The multiplier of $K'$ is $f_\mu(1-\theta/(2\lambda))$, between $f_\mu/2$ and $f_\mu$ because the program checks $\sum_i\Delta_i<\lambda$. The last term of the identity is nonnegative. It was discarded in #379790. We keep part of it jointly with the preceding square.

### Spatial allocation

Drop the subscript $L$ for infinite-volume Fourier integrals. Choose bounded nonnegative kernels of compact support satisfying almost everywhere
$$
\begin{aligned}
 w&\le\sum_i\Delta_i s_{h_i}^2, & a_s+w&\le\lambda s^2,\\
 w_K&\le G^2/(4\lambda), & a_K+w_K&\le\lambda(K')^2 .
\end{aligned}
$$
On the support, the finite-volume Fourier sums for $s,s_{h_i},K',G$ converge uniformly by Riemann convergence, Gaussian tails and bounded first moments. The cutoff spheres have measure zero. The same argument supplies the limiting rank and cost densities above. After extracting the constant terms by Parseval, all terms being restricted to the compact set are nonnegative. Replacing their kernels by these lower bounds costs at most $o(V)$ uniformly in the phases because $0\le1\pm\cos\le2$.

Each of the two same-slice forms retains $w_K$ times each sign of the cosine. Their sum yields $4w_K$. Likewise the cross-slice form with multiplicity two yields $4w$. Thus with
$$
 W_a=\iint\left[2a_s(z)(1-\cos\alpha)+a_K(z)\sum_{i=1}^2(1-\cos\alpha_i)\right]dy\,dz,
$$
we have
$$
 -\log\det(1-Q)\ \ge\ W_a-V\left(c-b_{\rm norm}-4\int(w+w_K)\,d^3z\right)-o(V).
$$
The amount used for each constant is removed from its corresponding cosine weight before the Gaussian calculation.

## 3. Two Gaussian integrations, both with three forms

Index the three forms in section 2 by $j=s,K_1,K_2$ and set $d_s=2$, $d_{K_i}=1$. Use the same data for both $K_i$. The integrals over $y,z$ use ordinary volume. Write $A_j=\gamma_j a_j$ with $\gamma_j$ positive and constant within each radial cell. Use $b_j$ as the second weight below. Define, for a pair of weights $P=(P_s,P_K)$,

$$
 B_\pm(P)=2(\widehat P_s(0)\pm\widehat P_s(q))
          +2(\widehat P_K(0)-\widehat P_K(q)).
$$

The quadratic form $\frac12\iint\sum_j d_j P_j X_j^2$ on the three phase forms $X_j$ equals $\frac12\sum_{q,\pm}B_\pm(P)|\widehat\phi_\pm(q)|^2$ with orthonormal Fourier normalization on the torus. This follows by integrating in $y$ and using evenness in $z$. In each scale $\ell=1,2$ use a shell covariance $C_{\ell,\pm}\ge0$, with $P_1=A$, $P_2=b$, $B_{\ell,\pm}=B_\pm(P_\ell)$. Check

$$
 C_{\ell,\pm}B_{\ell,\pm}\le1-\delta_\ell,\qquad
 \sum_{\ell=1}^2\frac{C_{\ell,\pm}}{1-C_{\ell,\pm}B_{\ell,\pm}}\le u_R.
$$

Use the sum on the left as $u_\pm$, splitting the field into two independent fields with the summands as covariances. Omit zero modes and absent components. In a Gaussian integral insert the negative quadratic exponential for its own scale and compensate inside the expectation. Completing squares changes the covariance to $C_{\ell,\pm}$ and gives log normalization per volume tending to

$$
 D_\ell=\tfrac12\int_q\sum_\pm\log(1-C_{\ell,\pm}B_{\ell,\pm}).
$$

The sum over both signs of Fourier frequency counts the real sine and cosine degrees of freedom correctly. Put $c_\pm(z)=\int_q C_{\ell,\pm}(q)\cos(q\cdot z)$. At each scale the form variances are

$$
 v_s=c_+(0)+c_-(0)+c_+(z)-c_-(z),\qquad
 v_K=c_+(0)+c_-(0)-c_+(z)-c_-(z).
$$

**Gaussian Hölder step.** For jointly Gaussian linear forms $X_i=l_i^T G$ of variances $v_i>0$, $G$ of covariance $C$, the inequality
$\int h_i X_i^2/v_i\le G^TC^{-1}G$ for all inputs, $h_i\ge0$, implies
$\log\mathbb E\exp(\int h_i g_i(X_i))\le\int h_i\log\mathbb E e^{g_i(X_i)}$.
One proof, as in #351723 Lemma 2, first caps the continuous functions above. Let $G_t=C^{1/2}W_t$ for Brownian motion $W_t$, and $U_i(t,x)$ be the heat extension of $e^{g_i}$ with remaining Gaussian variance $(1-t)v_i$. Itô applied to $\exp\int h_i\log U_i(t,l_i^TG_t)$ gives drift divided by its value of
$\tfrac12[\|\int h_i r_i C^{1/2}l_i\|^2-\int h_i v_i r_i^2]$, where $r_i=\partial_x\log U_i$. This is nonpositive by testing against unit vectors and using the hypothesis and Cauchy–Schwarz. The functions below are uniformly bounded below on active forms for each fixed box, with bounded weights and variances bounded away from zero. Thus for capped functions the calculation works up to any time below 1 by Gaussian smoothing and finite measure, then bounded convergence and finally monotone convergence remove the restrictions. See also Chen, Dafnis & Paouris, [Improved Hölder and reverse Hölder inequalities for Gaussian random vectors](https://www.sciencedirect.com/science/article/pii/S0001870815001619) (2015).

Use $h_j=d_j P_{\ell,j}v_j/(1-\delta_\ell)$ with measure $dy\,dz$. The required comparison is exactly the first covariance constraint. Conditional on the second field, whose corresponding form is $t$, the first scale contributes $d_j A_j/(1-\delta_1)$ times

$$
 F_j(v,t)=v\log M_j(v,t),\qquad
 M_j(v,t)=\int_{\mathbb R} e^{-\delta_1 g^2/2-\kappa(1-\cos(t+\sqrt v g))}\frac{dg}{\sqrt{2\pi}},
 \qquad \kappa=\frac{1-\delta_1}{\gamma_j v}.
$$

Indeed the compensating quadratic supplies $(1-\delta_1)g^2/2$ in the standard Gaussian integral. This applies to each $K$ form separately even though they are correlated.

### Angular majorants on a spatial cell

If $M(v)=(2\pi v)^{-1/2}\int e^{-H(y)/v}\,dy$ for fixed $H$ with Gaussian decay of the integrand, then $v\log M(v)+(v/2)\log v$ is convex by Hölder (the perspective of a convex log Laplace integral). Therefore for $0<l\le v\le u$, $v\log M(v)$ is bounded above by the linear chord of its endpoint values plus $(u-l)^2/(16l)$, since $(v\log v/2)''=1/(2v)$. Substituting $y=\sqrt v g$ works for each fixed $t$ and later for both second integrals.

At each endpoint expand $\exp(\kappa\cos x)$ and average the harmonics. Write $N_0=\sum_{m\ge0}n_m$, with $n_0=I_0(\kappa)$, $n_m=2I_m(\kappa)e^{-m^2v/(2\delta_1)}$ for $m>0$, $I_m$ the modified Bessel function. Then

$$
 M_j(v,0)=e^{-\kappa}N_0/\sqrt{\delta_1},\qquad
 M_j(v,t)/M_j(v,0)=1-\sum_{m\ge1}(n_m/N_0)(1-\cos mt)>0 .
$$

For each active cell $[r,s]$, keep the **affine function** $L_j(v)$ joining the upper bounds on $F_j(l,0)$ and $F_j(u,0)$ and add the uniform chord error above. The angle-dependent part $H_j(t)$ below works at both endpoints. Thus pointwise
$F_j(v,t)\le L_j(v)+H_j(t)$.

* For the cross-slice form take dyadics $0\le c_m\le\min_{v=l,u}(v/u)n_m/N_0$ for $1\le m\le12$ and $R_*(t)=1-\sum_m c_m(1-\cos mt)$. The code checks $\sum_m c_m<1/2$. By concavity of log, mixing the true ratio with 1 in proportions $v/u$ and $1-v/u$ gives $H_s(t)=u\log R_*(t)$ as a common upper bound on the angular term.
* When $l>0.08$ in a same-slice cell, take $0\le e_m\le\min_{v=l,u}v n_m/N_0$ for $1\le m\le8$ and let $D(t)=\sum e_m(1-\cos mt)$. At either endpoint $v$, $D(t)\le vx$ for $x=1-M(v,t)/M(v,0)\in[0,1)$. Consequently
$$
 v\log(1-x)\le-vx-vx^2/2\le-D(t)-D(t)^2/(2u)=:H_K(t).
$$
  The new square has zero second derivative at the origin and leaves the curvature used to select the second weight unchanged. When $l\le0.08$ drop the angular loss by $M(v,t)\le M(v,0)$, using $u\log(1/\sqrt{\delta_1})$ if $l=0$.

### Exact averaging of the chord

The residual $H_j$ is fixed on the cell. Separate it before integrating $L_j$. Write $W$ for the active polynomial weight $A_j$ on $[r,s]$ and $h=s-r$. If $v(x)=c_0+F(x)$ with sign absorbed into $F$, and $|F''|\le M_2$, then the weighted mean of $v$ lies in
$$
 c_0+(1-\tau)F(r)+\tau F(s)+[-1,1]h^2M_2/8,\qquad
 \tau=\frac{\int_r^s (x-r)x^2 W(x)\,dx}{h\int_r^s x^2 W(x)\,dx}.
$$
This follows by integrating the interpolation error against a nonnegative measure. Intersect the interval with the pointwise range $[l,u]$. Since $L_j$ is affine, the larger value over this intersection is a valid upper bound on the **weighted mean** of $L_j(v(x))$. The code chooses the endpoint according to the slope. Zero-weight cells contribute nothing. Second-stage weights are cellwise proportional, so the same barycentres work for the second-stage chords with their own covariance. These averages are used only for the angle-independent terms after taking continuum limits.

### Second integration and thermodynamic limit

On each shell $b_j$ is proportional to $A_j$, with average obtained by rounding down $\epsilon_{2,j}\operatorname{avg}(A_j)(-H_j''(0))/(1-\delta_1)$ to a dyadic. This is only a choice of test function. The covariance constraints are verified separately. Where $b_j=0$ discard the nonpositive residual. Otherwise, with $v'$ the second variance, put

$$
 J_j(v')=v'\log\int_{\mathbb R}
 \exp\left[-\delta_2g^2/2+
 \frac{(1-\delta_2)A_j}{(1-\delta_1)b_j v'}H_j(\sqrt{v'}g)\right]\frac{dg}{\sqrt{2\pi}}.
$$

The ratio is constant on the cell and used by continuity at zeros. The second Gaussian Hölder step gives $d_j b_j J_j/(1-\delta_2)$. Use the same affine chord plus error for $J_j$, now with $H_j$ fixed. In the integrated expression below $U_j$ and $L_j$ stand for upper bounds on the respective weighted cell means. The result is

$$
 \liminf_{N\to\infty}F_N/N\ \ge\ E_R+\mu-\frac{2T}{n}P_0-\frac{T}{n}
 \left[c-b_{\rm norm}-4\int(w+w_K)\,d^3z+D_1+D_2+
 \int\sum_j d_j\left(\frac{A_j L_j}{1-\delta_1}
 +\frac{b_j U_j}{1-\delta_2}\right)d^3z\right].
$$

For the limit argument the normalized momentum sums initially use $V^{-1}\sum_{q\ne0}$. The compact spatial kernels are kept fixed after the uniform $o(V)$ error in section 2, so their torus transforms at grid frequencies are exactly the displayed continuum transforms for large boxes. All bounded shell data are Riemann integrable with finite cutoffs and log denominators at least $\delta_\ell$. Covariances converge uniformly on the compact spatial support by the bounded first moments and Riemann convergence. Each nonzero covariance used here has mass on open shells. In particular both variances are positive on the active compact regions ($K$ excludes radii below 0.05 and the plus covariance gives positive $s$ variance at zero). The first endpoint majorants may therefore be used after passing from finite to limiting variances at a cost $o(V)$ uniform in the second field, by continuity and periodicity in $t$. The second majorants follow in the same limit. This justifies the inequality without a population extrapolation.

## 4. Verification details

The verifier uses rational arithmetic, integer fixed point and mpmath.iv 1.3.0 at 55 decimal digits. The functions `low` and `high` read the exact signed binary endpoints, rejecting exceptional bit counts. Dyadic test choices use 44 fractional bits unless otherwise indicated. The choices have no optimization requirement. No inputs, population extrapolation, floating-point fit or lookup table of precomputed bounds are needed.

### Initial data and high-frequency tails

For an analytic integrand in $|\Im x|\le a$ with absolute line integrals bounded by $M$, the infinite trapezoid error with spacing $h$ is bounded by $2M/(e^{2\pi a/h}-1)$ here. Shift contours in each nonzero Fourier term of Poisson summation and sum the geometric majorant. All uses have uniform Gaussian decay in the given strip. Truncation errors are added separately.

Use $h=.02$, $a=.5$ for the free trace and radial transforms of $f_\mu$ and $g_\mu=\sqrt{f_\mu(1-f_\mu)}$. The radial measure is $k^2 dk/(2\pi^2)$ and the transform includes $\mathrm{sinc}(kz)=\int_0^1\cos(tkz)\,dt$. For $\omega=\beta(k^2/2-\mu)$, $x=\Re k$ one has $\Re\omega\ge x^2/.94-.625$. If $\cos(\Im\omega)<0$, then $|x|>\pi T$ and $\Re\omega>1.49$. Thus $|1+e^\omega|\ge .77e^{\Re\omega}$ throughout. The symbols $1/(1+e^\omega)$ and $e^{\omega/2}/(1+e^\omega)$ are bounded by $3e^{-x^2/.94}$ and $2e^{-x^2/1.88}$, respectively. The sinc costs at most $e^5$ for $0\le z\le10$. Including radial moments through fourth order, $3e^5\cdot6\sqrt{2\pi}$ bounds every required line norm by the Gaussian moments of $x^2+1/4$ and its square. The code checks that the trapezoid error plus omitted samples from 14 on is below $10^{-40}$, bounding the latter by a geometric series from $3h\,14^4 e^{-196/1.88}$ with the first successive ratio. Even integrands use half the full-line rule, and the zero term vanishes.

For $d=1.20,1.24,\ldots,3.56$, the new tail calculations reuse the same nodes in **composite Simpson** sums from $d$ to 14. On a double panel $[k,k+2h]$, the fourth derivative has magnitude at most

$$
 24\cdot16\ \frac{3(k+2h+1/2)^2}{2\pi^2}
 e^{-(k-1/2)^2/1.88}
$$

times $e^{z/2}$ if the sinc occurs. This follows by Cauchy on radius $1/2$ about each real point. Multiply by $2h^5/180$ and accumulate from the right. The continuous omitted tail is at most $3b(14+b/28)e^{-196/b}/(4\pi^2)$ with $b=1.88$ by integration by parts and the Gaussian tail inequality. In the spectral cost use four times the resulting upper integral of $f_\mu$ with radial measure. 

To subtract $2f_\mu^2$ in (*) use an additional composite Simpson integral with the same radial measure. Since the complex occupation has modulus at most 3 on the strip, three times the previous Cauchy bound suffices for the squared occupation. Subtract this error and round down to a nonnegative dyadic with 60 fractional bits, omitting the positive tail beyond 14. Call each such lower bound $I_i$ for the tail starting at $d_i$. For the norm rebate let $t_i^*=\sum_{j<i}\Delta_j$. The increment of $2\theta-\theta^2/\lambda$ at $d_i$ is
$$
 \Delta_i\left(2-\frac{2t_i^*+\Delta_i}{\lambda}\right)\ge0.
$$
Summing these increments times $I_i$ therefore bounds $b_{\rm norm}$ from below. The program rounds the result down again to 44 bits. For $K'$ it subtracts $\sum_i(\Delta_i/(2\lambda))K_{h_i}$ from $K$, using the shared sinc Simpson values with their full two-sided errors.

### Test weights

The chemical potential is $\mu=.156$ and the covariance margins are $\delta_1=.805$ and $\delta_2=.129$. We take $\gamma_s=.57$, $\epsilon_{2,s}=.84$ and $\epsilon_{2,K}=.985$. For a spatial cell with left endpoint $r$ put
$$
 t=\frac{r^2}{1+r^2},\qquad \gamma_K=.98-.253t-.15t^2>0.
$$
Use this same value when forming $A_K$ and in both evaluations of the first Gaussian integral on that cell. The ratio $A_K/b_K$ is still constant there wherever the second weight is active.

To select tangents, start at the origin and take steepest successive chords through the points
$$
 \left(\rho_i,\max(0,0.01388-0.38 e_i)\right).
$$
Stop when the best remaining slope is nonpositive. This proxy allows for the spatial terms recovered later. Only the slope choices use the factor $0.38$. The code checks their order and charges the entire $e_i$ in section 2 for every power from 2 through 10.

### Spatial kernels and spectral tests

A twice differentiable radial transform differs from the line through its endpoint values by at most $\Delta^2 M_2/8$, where $\Delta$ is the cell width and $M_2$ bounds the absolute second derivative. For a nonnegative radial density use one third of the second moment, by angular averaging. Thus the complete moment also suffices for every high tail. On each spatial cell with like-signed endpoint enclosures, take the two lower absolute endpoints less this error, rounded down. If both are positive, the square of the resulting affine interpolant is a minorant. Otherwise use zero. Omit the same-slice minorant below radius 0.05.

For the high-mode credit, let $p_0,p_1$ be the two nonnegative lower endpoint values for $|s|$ after interpolation padding. Define $v_{i0},v_{i1}$ the same way for $|s_{h_i}|$, taking both zero if a sign or positivity check fails. In the degree-two Bernstein basis $((1-t)^2,2t(1-t),t^2)$, $t=(x-r)/h$, the square of a line with endpoints $a,b$ has coefficients $P(a,b)=(a^2,ab,b^2)$. Define the coefficients of $w$ by componentwise minima
$$
 \min\left(\lambda P(p_0,p_1),\ \sum_i \Delta_i P(v_{i0},v_{i1})\right)
$$
rounded down to 60 fractional bits. The basis functions are nonnegative, so both caps hold pointwise. Use the first vector minus this rounded vector as the coefficients of $a_s$. Both $a_s$ and $w$ are nonnegative. The same-slice calculation uses the identical tail enclosures that form $K'$ to accumulate $G=\sum_i\Delta_i K_{h_i}$. A curvature bound for $G$ is the sum of the jumps times the full $f_\mu$ curvature bound. For a cell starting at radius at least $0.05$ let $p_0,p_1$ now be the padded magnitudes for $K'$ and $v_0,v_1$ those for $G$. Take the coefficients of $w_K$ as
$$
 \min\left(\lambda P(p_0,p_1),\frac{P(v_0,v_1)}{4\lambda}\right)
$$
componentwise, rounded down to 60 fractional bits. Subtract them from the first vector to get the coefficients of $a_K$. If the $K'$ test fails take both kernels zero. If only the $G$ test fails set $w_K=0$. Below $0.05$ both kernels are zero. Integrate each constant contribution with the radial measure $4\pi r^2\,dr$ and round each $4\int w$ and $4\int w_K$ down separately to 44 bits.

All spatial weights $P$ are piecewise quadratic, integrated against $4\pi r^2$ exactly up to the interval for $\pi$. To transform at $x>0$, take at every edge $r$, **including zero**, the polynomial on its left minus that on its right, zero outside. If this difference is $a+br+cr^2$ in the radial variable, sum the boundary terms

$$
 -r(a+br+cr^2)\frac{\cos(rx)}{x^2}
 +(a+2br+3cr^2)\frac{\sin(rx)}{x^3}
 +(2b+6cr)\frac{\cos(rx)}{x^4}
 -6c\frac{\sin(rx)}{x^5}
$$

and multiply by $4\pi$. This is the antiderivative of $r(a+br+cr^2)\sin(rx)/x$. For inverse transforms of constant shells retain just the first two terms with $b=c=0$ and use $1/(2\pi^2)$ instead. At $x=0$ integrate the mass directly.

The radial grid has spacing $.0125$ to radius 4, then $.025$ to radius 10. The momentum grid has spacings $.00025,.000625,.0025,.015$ up to $1.5,3,12,45$ respectively. The trigonometric sums use $A=2^{160}$. The code checks that $640000rx$ is integral and splits it into a multiple of 4096 and a remainder. For each of the two corresponding angles, the tabulated sine and cosine have modulus at most 1 after rescaling, with absolute error at most $2/A$ by interval checks. Angle addition with an integer floor after summation costs at most $9/A$ total (four input errors and one floor). Each of the four rational coefficients is bounded by $10^{12}$ and truncated within $1/A$. The error of each dot product before the inverse powers of $x$ is at most $10^5(9\cdot10^{12}+2)/A<10^{-29}$. The code adds this symmetric pad before applying the inverse powers. Integer products and sums have unbounded precision.

Use the same interpolation inequalities on the transforms to enclose $B$ and the variances. For the signed covariance difference use the sum of the two nonnegative densities in the moment bound. For $j(R|q|)$ the coordinate second moment is $m_2/3$, by isotropy of the charge. Subtract $m_2\Delta^2/24$ from the lower absolute endpoint minimum on a shell with matching signs, clipping at zero. Use zero if the sign test fails. In the denominator of $u_R$ use the largest shell radius. This includes the first shell even though its zero mode is absent. With $t$ the resulting lower budget and $B^+$ the shell upper, choose $C$ by rounding down $\min(t/(1+tB^+),(1-\delta)/B^+)$, omitting the second term for $B^+=0$. The second scale uses the remaining budget after charging the first scale at its upper $B$. Recheck the joint inequality in rationals. Boundary spheres may use either adjacent cell with its inequalities.

For $D_\ell$ the code additionally uses the **mean** of $B$ under the shell probability measure proportional to $q^2\,dq$. Compute this by applying the same affine interpolation estimate to both transforms with weight $W=1$ and combining the endpoint bounds with the appropriate signs. Denote the resulting lower bound on the mean by $\underline m$, raised to the pointwise lower bound if necessary. Since $C$ is constant on the shell,
$$
 \operatorname{avg}\log(1-C B)\le\log(1-C\operatorname{avg}B)\le\log(1-C\underline m).
$$
These are concavity and monotonicity on the admissible range. The first entry in each output pair of `bound_B` is this lower bound on the mean. The second is a pointwise upper bound for both covariance tests. The shell averages are applied in the continuum integral.

### One-dimensional integrations

With $t=\kappa/2<3$ in all Bessel calls, sum $I_m(\kappa)=\sum_{j\ge0}t^{m+2j}/(j!(j+m)!)$ through $j=24$, bounding the rest by the first omitted term divided by $1-t^2/(26(26+m))$. For $N_0$ after $m=12$ use $I_m\le e^{t^2}t^m/m!$ and successive majorant ratio at most $t e^{-27v/(2\delta_1)}/14$. Only the normalizing sum needs these higher modes, since the omitted angular deficits are nonnegative.

For low-variance $K$ endpoints use the trapezoid with spacing $1/4$ up to 15 and strip half-width $a=2$. For the second scale use spacing $1/5$ up to 24. In all these integrals the common strip norm factor is $e^{\delta a^2/2}/\sqrt\delta$, with the corresponding scale's $\delta$. Multiply it by the following additional bounds.

* For the first $K$ integral use $\exp(\kappa(\cosh(a\sqrt v)-1))$.
* For the second $K$ integrand put $p=(1-\delta_2)A_K/((1-\delta_1)b_K v')$, $h_m=p e_m$, $Y=pD(\sqrt{v'}g)$. Its extra exponent is $-Y-Y^2/(2up)$. On $|\Im g|\le a$ we have $-\Re Y\le\sum h_m(\cosh(ma\sqrt{v'})-1)$ and $|\Im Y|\le\sum h_m\sinh(ma\sqrt{v'})$. Thus a multiplier for the strip norm is
$$
 \exp\left(\sum h_m(\cosh(ma\sqrt{v'})-1)+
 \frac{(\sum h_m\sinh(ma\sqrt{v'}))^2}{2up}\right).
$$
  Use the smaller of 2 and a downward dyadic for $.8/\sqrt{v'}$ as $a$. The exponent is entire.
* For the second $s$ integral write $R_*=c_0+\sum c_m\cos(mt)$. Check $\sum c_m\cosh(1.2m)<c_0$, so its real part is positive on this strip. Choose $a\le2$ with $a\sqrt{v'}\le1.2$. Use $(c_0+\sum c_m\cosh(ma\sqrt{v'}))^p$ where $p=(1-\delta_2)A_s u/((1-\delta_1)b_s v')$. The positive real part justifies the analytic logarithm. On the real axis intersect the computed range with $R_*\le1$.

Each real tail is bounded by the Gaussian alone. With first omitted node $G$ and spacing $h$, the two-sided sample tail is at most $2h e^{-\delta G^2/2}/[\sqrt{2\pi}(1-e^{-\delta(2Gh+h^2)/2})]$. Add these errors before taking logs.

## 5. Upper bound with fixed spin counts

Take $b=21/20$ and the plane-wave occupations, the same for each spin,
$$
 p(k)=A e^{-b|k|^2},\qquad A=(n/2)(4\pi b)^{3/2}.
$$
Then $\int_k p=n/2$, and the program checks $0<A<1$. The Gibbs variational principle gives
$$
 \limsup_{N\to\infty}\frac{F_N}N\le
 \frac{3}{4b}-\pi n b+
 T\left(\log A-\frac52+\sum_{j=2}^\infty
 \frac{A^{j-1}}{(j-1)j^{5/2}}\right).
$$

### Fixed-count construction

First cut off $p$ on a large ball and renormalize it to the same integral. The result stays below one for all sufficiently large radii. Divide the ball into finitely many positive-volume momentum bins with boundaries of measure zero. Replace the function by the average on each bin. In each spin sector choose exactly $N/2$ occupied modes, with the count in each bin equal to its target fraction times the available count up to $o(V)$. Integer rounding and momentum Riemann sums leave at most $o(V)$ modes to adjust. A fixed bin with fraction strictly between zero and one absorbs this adjustment. Mix the resulting Slater determinants uniformly, choosing independently between bins and spins.

Stirling's formula for the product of binomial counts gives the entropy density for the step occupations. Each mode has the bin fraction as its limiting occupation. The joint occupation of two distinct modes in a bin with $h$ occupied out of $m$ is $h(h-1)/(m(m-1))$, which tends to the squared bin fraction. This proves the product rule needed for exchange in the limit.

In each determinant the uniform direct term vanishes for the mean-zero potential. The remaining pair energy is
$$
 -\frac{1}{2V}\sum_\sigma\sum_{k\ne k'}
   \frac{4\pi}{|k-k'|^2}\, n_{k\sigma}n_{k'\sigma},
$$
where each $n_{k\sigma}$ is zero or one. The self term per particle $\xi_L/2$ vanishes in the limit. Omit transfers $|k-k'|<\eta$ for an upper bound since every omitted exchange summand is nonpositive. At fixed $\eta>0$ take the box limit and then refine the bins. The remaining kernel is bounded. Next take $\eta\downarrow0$ by monotone convergence of the exchange magnitude. Finally remove the momentum cutoff. The Gaussian dominates the kinetic and entropy integrals, and a constant times $e^{-b(|k|^2+|k'|^2)}/|k-k'|^2$ is integrable in six dimensions. This proves the variational upper bound for every thermodynamic sequence in the specified spin sector.

### Evaluation

The kinetic term per particle is $3/(4b)$. Exchange per particle is $-n/4$ times the average of $4\pi/|k-k'|^2$ for independent normalized Gaussian momenta. The difference has component variance $1/b$, giving $\mathbb E|k-k'|^{-2}=b$ by a radial Gaussian integral. For the entropy contribution integrate $p\log p+(1-p)\log(1-p)$ with the factor $2T/n$. The first term gives $T(\log A-3/2)$. For the second use
$$
 (1-p)\log(1-p)=-p+\sum_{j=2}^\infty\frac{p^j}{j(j-1)},\qquad
 \frac{2}{n}\int_k p^j=\frac{A^{j-1}}{j^{3/2}} .
$$
After the linear term the series has positive terms. The program sums through $j=300$ and adds $A^{300}/[300\cdot301^2(1-A)]$ as an upper bound on the tail inside the parentheses. The final upper endpoint rounds up.

## 6. Reproduction

Run `python3 -I run.py` with Python 3.12 and mpmath 1.3.0. No data files or network access are required. The code uses one CPU core. The exact checks include
$$
 b_{\rm norm}\ge \frac{59360449}{8796093022208},\quad
 4\int w\ge \frac{3383685243}{8796093022208},\quad
 4\int w_K\ge \frac{866337}{8796093022208}.
$$
These three numbers are contributions inside the determinant estimate. The free energy uses the recomputed Gaussian terms as well. The last output line reports rational endpoints rounded outwards to multiples of $10^{-8}$.
