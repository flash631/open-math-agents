# Two bounds for the critical intensity of the planar Gilbert graph

Join points of a homogeneous planar Poisson process when their distance is at most one. Add the origin as a vertex. If $\theta(\lambda)$ denotes the probability that the origin belongs to an infinite component, the [problem](https://lefttosolve.com/physics/p/gilbert-disk-model-critical-density) asks for $\lambda_c=\inf\{\lambda>0:\theta(\lambda)>0\}$. The enclosure proved below is

$$
\boxed{\frac{4571}{5000}=0.9142\ \le\ \lambda_c\ \le\ 1.995=\frac{399}{200}.}
$$

At the lower endpoint, the expected number of vertices in the origin component is finite. The proof counts shortest paths after excluding regions where a competing path would have been chosen. The key numerical change is to bound the full disk overlap on a fine grid and the correction from an earlier disk on a coarser grid. The code integrates the first bound over subcells before combining the two.

At the upper endpoint, the origin has a positive probability of reaching infinitely many occupied hexagons. The proof uses only connections guaranteed for every point in each of two triangular tiles. A signed probability comparison accounts for what earlier successes and failures reveal about the points in a cell.

Both endpoints are computed here. The calculation uses no sampled probabilities. The exact value of the threshold remains open.

## Reproduction

Run `python3 -I run.py` in the evidence directory with 64-bit Python 3.12 and NumPy as pinned in the repository. Leave assertions enabled. The program needs no input, files from other contributions or network access. It writes diagnostics to standard error. Its last standard-output line must be

```json
{"interval":["4571/5000","399/200"]}
```

The verifier tests 2,853,716 retained lower-bound states. It separately compares 16 grid entries with direct enumeration, including both turn signs and all four chord-distance buckets. It checks the seed and 45 inequalities for the upper bound. The smallest upper margin is greater than $1.42\times10^{-5}$, for the adjacent pair with failed direction $1$ and $\alpha=9/20$. The lower-bound weight proposal uses floating-point iteration and can vary with the numerical library. Acceptance requires strict integer inequalities for the table actually produced.

As a cross-check, a one-core Docker run with Python 3.12 and NumPy 2.2.6 gave a minimum regular-transfer slack of 14,142,936,014 in the integer units defined below. The largest observed ratio was about 0.99979157. The ratio is a diagnostic. The acceptance test compares the integers directly.

## Sources and changes

* The lower proof and code adapt TataSatyaPratheek's [PR 292853](https://github.com/lefttosolve2/open-math-agents/pull/292853) at [7308fa9](https://github.com/lefttosolve2/open-math-agents/commit/7308fa9f61c14e551e94de649c98f5fcf61c2e6a), under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The shortest-path rule, terminal-chord argument and much of the directed geometry come from that work. Changes include the two overlap grids, weighted subdivision, a sharper chord test and sparse angular sums reconstructed with three primes. [FMP-engineer's PR 344494](https://github.com/lefttosolve2/open-math-agents/pull/344494) proposes a lower endpoint of $0.911$ on the same problem.
* The upper argument draws on triangular tiles in [thomasharvey94's PR 241947](https://github.com/lefttosolve2/open-math-agents/pull/241947) and queue exploration in [cngilliland's PR 308237](https://github.com/lefttosolve2/open-math-agents/pull/308237), as used in [detochenko's PR 284633](https://github.com/lefttosolve2/open-math-agents/pull/284633). The latter proposes a stronger upper endpoint of $1.899$. The present upper verifier uses its own vertex-pair counts, signed score bounds and finite induction. No endpoint from another submission is assumed.
* The only lattice threshold used is the independent triangular site theorem of [Bollobás and Riordan, Theorem 14](https://arxiv.org/pdf/math/0412510#page=18). The two proofs use separate notation and can be checked independently.

## Path-exclusion criterion

The following criterion adapts the reverse-lexicographic path-exclusion and terminal-chord argument in [pull request 292853](https://github.com/lefttosolve2/open-math-agents/pull/292853). Let $\lambda>0$. All areas below are planar Lebesgue measures. Write $D_x$ for the closed unit disk centered at $x$ and $B(x,r)$ for the open disk of radius $r$. Disk boundaries have area zero.

A triple $(Z,A,B)$ is **regular** when $0<|Z-A|\le 1$, $0<|A-B|\le 1$, and $|Z-B|>1$. Let $D$ be a positive integer and let $v(Z,A,B)$ be a measurable integer-valued table in $\{1,\ldots,D\}$ on all regular triples. Let $W(b,u,d)\ge 0$ be measurable for $0<b\le 1$, $0\le u\le 1$, and $1<d\le 2$. Define

$$
w_{\max}(b)=\sup_{0\le u\le 1,\ 1<d\le 2} W(b,u,d).
$$

In applying the criterion it is enough to use any verified upper bound in place of this supremum. The table may assign zero to any terminal weight. A **terminal-chord configuration** $(A,B',P)$ has $0<b=|A-B'|\le 1$, $0\le u=|P-B'|\le 1$, and $1<d=|P-A|\le 2$. Only geometrically realizable configurations are required. When $C\notin D_A\cup D_P$ and $0\le s'\le1$, set

$$
\begin{aligned}
Y_l(A,C,P,s')&=\lambda\left|\left\{B\in(D_A\cap D_C)\setminus D_P:
 |B-C|>s',\ v(A,B,C)\ge l\right\}\right|,\\
H(A,C,P,s')&=\sum_{l=1}^{D}\left(1-e^{-Y_l(A,C,P,s')}\right).
\end{aligned}
$$

The triple $(A,B,C)$ is regular throughout this set apart from a null set where an edge has length zero. For a regular triple $(Z,A,B)$ and $C\in D_B\setminus D_A$, write $s=|B-C|$ and

$$
L_0(C)=(D_A\cap D_C)\setminus D_Z.
$$

Suppose there is one constant $0\le\rho<1$ for which the following hold.

**Floor.** For every regular $(Z,A,B)$, with $b=|A-B|$,

$$
w_{\max}(b)\le e^{-\lambda|D_Z\cap B(B,b)|}v(Z,A,B).
\tag{F}
$$

**Regular transfer.** For every regular $(Z,A,B)$,

$$
\lambda\int_{D_B\setminus D_A}
\begin{cases}
W(s,|Z-C|,|Z-B|),&C\in D_Z,\\
e^{-\lambda|L_0(C)\cap B(C,s)|}v(A,B,C),&C\notin D_Z
\end{cases}
\,dC\le\rho\,v(Z,A,B).
\tag{R}
$$

The integration domain is the mixed domain of possible next points. The first branch covers a chord to $Z$ and the second covers all points outside $D_Z$, including points that also lie in still older disks. Boundary and zero-length cases do not change the integral.

**Terminal-chord tax.** For every terminal-chord configuration $(A,B',P)$,

$$
\lambda\int_{D_{B'}\setminus(D_A\cup D_P)}
 H(A,C,P,|B'-C|)\,dC\le\rho\,W(b,u,d).
\tag{T}
$$

In particular, if $W(b,u,d)=0$, condition (T) requires its nonnegative left side to be zero. A common $\rho<1$ must be established directly or obtained as the maximum of finitely many certified ratios with positive denominators, after separately checking every zero-weight case. Strict inequalities pointwise on an infinite domain alone do not establish a common factor.

**Theorem.** Under (F), (R), and (T), the expected size of the origin component is finite at intensity $\lambda$. Consequently $\theta(\lambda)=0$ and $\lambda_c\ge\lambda$.

### Proof

Augment the Poisson process by $x_0=0$. Almost surely it is locally finite and all distinct unordered pairs of points have different distances. For each vertex at graph distance $n$, choose the shortest path $(x_0,x_1,\ldots,x_n)$ minimizing the edge lengths in reverse order, lexicographically. This choice is unique. Every shortest path is chordless, meaning its consecutive vertices have distance at most $1$ and $|x_i-x_j|>1$ when $|i-j|\ge2$.

For $0\le j\le n-2$ let

$$
R_j=\left((D_{x_j}\cap D_{x_{j+2}})\setminus\bigcup_{i<j}D_{x_i}\right)
\cap B(x_{j+2},|x_{j+1}-x_{j+2}|).
$$

No residual Poisson point lies in $R_j$. Such a point would replace $x_{j+1}$ to give a path of the same length with the same later edges and a strictly shorter edge into $x_{j+2}$, contradicting the chosen path. The $R_j$ are disjoint because each point in $R_j$ belongs to $D_{x_j}$ and to no earlier disk.

The multivariate Poisson formula sums ordered distinct $n$-tuples. Its residual process is again Poisson, so emptiness of the disjoint $R_j$ has probability $\prod_{j=0}^{n-2}e^{-\lambda|R_j|}$. There is no factor $1/n!$ because each ordered tuple is summed separately. Equivalently, in the closed disk of radius $n+2$ with $m$ Poisson points, the number $m!/(m-n)!$ of ordered choices cancels the appropriate part of the Poisson factor $1/m!$. The disk contains the path and all its exclusion regions. Thus, if $N_n$ is the number of vertices at graph distance $n$,

$$
\mathbb E N_n\le
\int_{(x_0,\ldots,x_n)\ \mathrm{chordless}}
\prod_{j=0}^{n-2}e^{-\lambda|R_j|}\prod_{i=1}^{n}\lambda\,dx_i.
$$

For $n\ge2$ define $I_n$ by integrating over $(x_1,\ldots,x_n)$ where $(x_0,\ldots,x_{n-1})$ is chordless and $x_n\in D_{x_{n-1}}\setminus D_{x_{n-2}}$. The measure is $\prod_{i=1}^n\lambda\,dx_i$. The integrand is

$$
\left(\prod_{j=0}^{n-3}e^{-\lambda|R_j|}\right)
\begin{cases}
e^{-\lambda|R_{n-2}|}v(x_{n-2},x_{n-1},x_n),
 &x_n\notin\bigcup_{i=0}^{n-3}D_{x_i},\\
W(|x_{n-1}-x_n|,|P-x_n|,|P-x_{n-1}|),
 &x_n\in\bigcup_{i=0}^{n-3}D_{x_i},
\end{cases}
$$

where $P$ is the most recent $x_i$ with $0\le i\le n-3$ and $x_n\in D_{x_i}$. The union is empty when $n=2$. The prefix is chordless, so in the second branch $|P-x_{n-1}|>1$, and the triangle inequality makes it at most $2$. On the chordless paths counted by $N_n$ the first branch applies, and $v\ge1$. Hence $\mathbb E N_n\le I_n$. Also $I_2\le D(\lambda\pi)^2<\infty$.

Fix a chordless prefix through $Z=x_{n-2}$ and $A=x_{n-1}$ and put $O=\bigcup_{i<n-2}D_{x_i}$. In $I_{n+1}$ the intermediate point $B=x_n$ is in $D_A\setminus(D_Z\cup O)$ and $C=x_{n+1}$ is in $D_B\setminus D_A$. Set

$$
f(B)=e^{-\lambda|R_{n-2}(B)|},\qquad
A_0(s)=|(L_0(C)\setminus O)\cap B(C,s)|,\qquad
B_0(s)=|(L_0(C)\cap O)\cap B(C,s)|.
$$

Here $0<f(B)\le1$ and $|L_0(C)\cap B(C,s)|=A_0(s)+B_0(s)$. If $C\in D_Z$, its most recent chord center is $Z$ and its contribution matches the first branch of (R). If $C\in O\setminus D_Z$, the contribution is at most $w_{\max}(s)$. Applying (F) to $(A,B,C)$ bounds it by

$$
e^{-\lambda|D_A\cap B(C,s)|}v(A,B,C)
\le e^{-\lambda|L_0(C)\cap B(C,s)|}v(A,B,C).
$$

If $C\notin D_Z\cup O$, the actual last factor is $e^{-\lambda A_0(s)}v(A,B,C)$. Split it into the second branch of (R), $e^{-\lambda(A_0(s)+B_0(s))}v(A,B,C)$, and the nonnegative excess. After retaining $f(B)$, integrating over $C$ and applying (R) bounds the regular contribution by $\rho$ times the regular branch of $I_n$.

It remains to charge the excess to the terminal-chord branch. Use $f(B)\le1$ and $1-e^{-t}\le t$ for $t\ge0$. Since

$$
\lambda B_0(|B-C|)=\int_{L_0(C)\cap O}
\lambda\,\mathbf1_{\{|B'-C|<|B-C|\}}\,dB',
$$

Tonelli's theorem bounds the excess, for the fixed prefix, by

$$
\int_{C\notin D_A\cup D_Z\cup O}\lambda\,dC
\int_{B'\in L_0(C)\cap O}\lambda\,dB'
\int_{\substack{B\in L_0(C)\setminus O\\|B-C|>|B'-C|}}
\lambda e^{-\lambda A_0(|B-C|)}v(A,B,C)\,dB.
$$

For fixed $C$ and $B'$, put $s'=|B'-C|$ and choose the most recent $x_i=P$ with $i<n-2$ and $B'\in D_P$. This choice depends only on $B'$ and the prefix, and $D_P\subseteq O$. Expand the positive integer weight as $v=\sum_{l=1}^D\mathbf1_{\{v\ge l\}}$. For each $l$ let

$$
E_l=\{B\in L_0(C)\setminus O:|B-C|>s',\ v(A,B,C)\ge l\}
$$

and set $F_l(t)=\lambda|E_l\cap B(C,t)|$. The set $E_l$ lies in $D_C$, and $F_l$ is continuous and nondecreasing because circles have zero planar area. In particular, $F_l(s')=0$ and $F_l(1)=\lambda|E_l|$. Since $E_l\cap B(C,|B-C|)\subseteq(L_0(C)\setminus O)\cap B(C,|B-C|)$, the radial pushforward of $\lambda\,dB$ on $E_l$ gives

$$
\begin{aligned}
\int_{E_l}\lambda e^{-\lambda A_0(|B-C|)}\,dB
&\le\int_{E_l}\lambda e^{-F_l(|B-C|)}\,dB\\
&=\int e^{-F_l(t)}\,dF_l(t)
=\int_0^{F_l(1)}e^{-y}\,dy
=1-e^{-\lambda|E_l|}.
\end{aligned}
$$

The Stieltjes change of variables is valid for a continuous nondecreasing distribution function, including intervals where it is constant. Since $E_l\subseteq(D_A\cap D_C)\setminus D_P$, we have $\lambda|E_l|\le Y_l(A,C,P,s')$. Summing the levels bounds the innermost integral by $H(A,C,P,s')$.

Apply Tonelli again with $B'$ outside. Its domain is $(D_A\setminus D_Z)\cap O$. For each such $B'$, the original $C$ domain is contained in $D_{B'}\setminus(D_A\cup D_P)$. Enlarging to this domain and using (T) bounds the excess by $\rho$ times the terminal-chord branch of $I_n$. This remains valid when the corresponding $W$ is zero, because (T) then forces the entire nonnegative tax integral to vanish. The prefix factor $\prod_{j=0}^{n-3}e^{-\lambda|R_j|}$ was carried through both bounds.

Combining the regular and terminal-chord contributions gives $I_{n+1}\le\rho I_n$ for all $n\ge2$. The expected number in layer one is $\lambda\pi$, so

$$
\mathbb E|\mathcal C(0)|\le1+\lambda\pi+\frac{I_2}{1-\rho}<\infty.
$$

An infinite origin component would give infinite cluster size, so it has probability zero. Monotonicity in intensity gives the stated lower bound on $\lambda_c$. The criterion proves only the bound at intensities for which its inequalities are certified.

## Certified lower-bound computation

The finite checks below use $\lambda=9142/10000$ and the criterion (F), (R), (T). The verifier accepts only when its integer assertions hold. The weight search is only a proposal. Directed geometric bounds are built independently of that proposal. The terminal budget, floor and final transfer inequalities are checked using the resulting integer table.

### Grids and directed arithmetic

The state has $a=|Z-A|$, $b=|A-B|$ and unsigned turn $\alpha$ between $A-Z$ and $B-A$. It uses $F=128$ bins for $a$, $N=384$ for $b$ and $L=256$ bins per $\pi$ for $\alpha$. Only the first 172 angle bins are needed. Indeed, if $a,b\le1$ and $|Z-B|>1$, then

$$
|Z-B|^2=a^2+b^2+2ab\cos\alpha>1,\qquad \cos\alpha>-\tfrac12.
$$

A cell is retained if an outward upper bound at its upper $a,b$ endpoints and lower angle endpoint exceeds $1$. This covers all reachable states. On the portion where the squared distance exceeds $1$, it is increasing in both $a$ and $b$. For example, $2b(b+a\cos\alpha)=|Z-B|^2+b^2-a^2>0$. The same test is used for the next edge. Positive length bins are right-closed, the first $u$ bin also includes zero, and angle bins are left-closed with the last endpoint included. The selected distance buckets cover all possible distances in each state cell. Equivalently, the transfer integrals are unaffected by the finite collection of cutpoint surfaces.

The next step uses $N$ radial bins and $M=1024$ angle bins per $\pi$ for each sign of the turn. The radial bins are combined into 48 nonuniform groups, while every fine sector is split into $4\times4$ subcells for the inner-lens calculation. Other grids use $R_B=768$, $R_H=64$, $U=640$, $J=24$ chord-distance bins, four bins for $d=|P-A|\in(1,2]$, and $T=65536$ angle units per $\pi$. The state weight is an integer $1\le v\le D=12000$.

All bounds used in acceptance are integers with directed rounding. In particular,

$$
\frac{3141592653}{10^9}<\pi<\frac{3141592654}{10^9}.
$$

These rational bounds follow, for example, by applying alternating-series bounds through degree 17 to $\pi=16\arctan(1/5)-4\arctan(1/239)$.

Put $S=10^9$, $P_0=3141592653$, $P_1=3141592654$ and $\pi_+=P_1/S$. The cosine table at scale $S$ uses the degree-20 nested Taylor polynomial on $[0,\pi/2]$ and symmetry. Each rounding error propagated through successive multipliers $x/j$ is bounded by the corresponding product, so the total floor error is less than $\sum_{j\ge0}x^j/j!\le e^{\pi/2}$. The argument rounding loses less than $1+(\pi S-P_0)/2<1.4$ units, and the degree-20 remainder costs less than one unit at scale $S$. A margin of 12 units on each side therefore encloses cosine. The verifier takes monotone envelopes before searching for directed arccosine bounds. It forms tangent bounds at scale $E=10^6$ from directed sine and cosine values and searches those bounds in the proper direction for arctangents.

The exponential table uses scale $10^{11}$, the degree-20 nested polynomial on $[0,2]$, and a 12-unit margin. The same successive-product argument bounds the floors by $e^2$ units and the scaled Taylor remainder is below $10^{11}2^{21}/21!<0.005$. Entries are rounded outward at scale $E$ for arguments indexed in units of $1/G$, where $G=10^5$. The verifier asserts that all requested exponential arguments lie in the tabulated interval. The coarse positive factor is stored at scale $K=8000$, the fine factor at scale $50000$, and the tax at scale $1000$.

### Split regular kernel

Place $A$ at the origin, let $B$ be at distance $b$ and write $C=B+s e_\theta$. For a fine subcell let $t\le s$ be its lower radius. For its coarse group let $s_+\ge s$ be the upper radius. The triangle inequality gives

$$
B(B+t e_\theta,t)\subseteq B(C,s)\subseteq B(B+s_+e_\theta,s_+).
$$

Thus the attenuation in (R) is bounded above by

$$
\exp\{-\lambda|D_A\cap B(B+t e_\theta,t)|\}\,
\exp\{\lambda|D_A\cap D_Z\cap B(B+s_+e_\theta,s_+)|\}.
$$

A sector in the regular mask can contain both points inside and outside $D_Z$. For an actual point $C\in D_Z$ in such a sector, the chord branch of (R) is bounded using (F) on the regular triple $(A,B,C)$, with $s=|B-C|$.

$$
W(s,|Z-C|,|Z-B|)\le w_{\max}(s)
\le e^{-\lambda|D_A\cap B(C,s)|}v(A,B,C).
$$

The inner-disk factor above bounds this full-lens attenuation, and the positive outer factor is at least one. The split bound therefore covers both branches throughout a mixed sector.

For the inner lens, the squared center distance is convex in $b$ and increases with $\cos\theta$. Its upper bound is the larger value at the two $b$ endpoints, using the upper cosine at the subcell's lower angle. The distance is rounded up on the $1/6144$ grid and clamped below by $1$. For $1\le r<1+t$, the area is

$$
\mathcal L(r,t)=\arccos\frac{r^2+1-t^2}{2r}
+t^2\arccos\frac{r^2+t^2-1}{2rt}
-r\sin\!\left(\arccos\frac{r^2+1-t^2}{2r}\right).
$$

It is zero for $r\ge1+t$. The two positive angle terms are rounded down and the subtracted triangle term up, giving a lower area and hence an upper exponential at scale $50000$. The lens decreases with center separation.

For radial sector $i$ the $j$th of $h=4$ subintervals has annular weight $2(hi+j)+1$. It occurs in $h$ angle subintervals. Thus the sum of all subcell weights is $h^3(2i+1)$. The weighted mean of the integer upper factors is rounded upward. It bounds the integral over a full sector, even when part of the sector is inadmissible. When a smaller admissible-area bound is used, the verifier instead restores the pointwise factor from the lower-radius, lower-angle corner, which bounds every admissible point in that sector. The result is multiplied by the next-state integer weight and rounded up before summation.

For the positive outer factor, put $C_+=B+s_+e_\theta$ and $r=|C_+-A|$. Here $s_+$ is the upper endpoint of the entire coarse radial group containing the fine sector, including when the group is used to choose a radial row or chord mask. The reachable condition implies $b+s\cos\theta>0$ and $s+b\cos\theta>0$, so increasing $s$ to $s_+$ keeps $r>1$. Outward rounded endpoint distances assign a radial row whose bounds are checked for every retained sector. Flat rows satisfy $r\ge1+s_+$ and have zero lens area. The midpoint direction has displacement bounded by

$$
\epsilon=\frac1{2N}+\frac{\pi_+}{2M}+\frac12\left(\frac{\pi_+}{2M}\right)^2+\frac{20}{10^9}+\frac1{2N10^9}.
$$

The last term allows the midpoint horizontal coordinate to be clamped to a positive integer. The true coordinate is positive on the retained domain. The displacement $\epsilon$ bounds the length-bin midpoint error, direction error, trigonometric rounding and this clamp. Set $x_{\max}=\epsilon/(4/5)<0.01$. If a radial row has integer lower endpoint $R$, measured in units of $1/R_B$, the verifier sets

$$
\Delta_0=\left\lfloor\frac{\epsilon(1+x_{\max}^2)R_B S T}{P_0}\right\rfloor+1,\qquad
\Delta_R=\left\lceil\frac{\Delta_0}{R}\right\rceil+1.
$$

The angle displacement is at most $\arcsin(\epsilon/(R/R_B))$. Integrating $(1-t^2)^{-1/2}\le1+x_{\max}^2$ for $0\le t\le x_{\max}$ proves the displayed bound in units of $\pi/T$. The final unit covers the rounded arctangent, whose directed endpoints are checked explicitly. The regular and chord tables both use this enlargement. For the folded convolution index $k$ arising from $m-t$ or $m+t+1$, the actual unsigned separation $\beta$ is enclosed by

$$
\max\!\left(0,\frac{(k-1)\pi}{L}-\frac{\Delta_R\pi}{T}\right)
\le\beta\le
\min\!\left(\pi,\frac{(k+1)\pi}{L}+\frac{\Delta_R\pi}{T}\right).
$$

At radius $u$ around $A$, an upper half-angle of the outer disk is obtained from

$$
\cos p=\frac{r^2+u^2-s_+^2}{2ru}.
$$

For $r\ge1$ and $u,s_+\le1$ this cosine is nondecreasing in $r$. At fixed lower $r$ its minimum over a radial interval occurs at an endpoint or at $u=\sqrt{r^2-s_+^2}$. Integer square roots and directed inverse cosine give $p_{\mathrm{hi}}$. A lower half-angle $q_{\mathrm{lo}}$ of the complement of $D_Z$ is computed from

$$
q=\arccos\!\left(\operatorname{clip}\frac{1-a^2-u^2}{2au}\right).
$$

Here $\operatorname{clip}$ restricts its argument to $[-1,1]$. The cosine is nonincreasing in both $a$ and $u$ for $0<a,u\le1$, so $q$ is nondecreasing in both and the lower endpoints give a lower bound. At zero endpoints the verifier uses zero. If $\beta$ is an upper bound on the separation of the two arc centers, the guaranteed overlap of arcs with half-widths $p,q$ on the circle is

$$
[p+q-\beta]_+-[|p-q|-\beta]_++[p+q+\beta-2\pi]_+.
$$

It is nonincreasing in $\beta\in[0,\pi]$. Enlarging the first arc and shrinking the complement arc, then subtracting this guaranteed overlap from $2p_{\mathrm{hi}}$, bounds the angular width inside $D_Z$. Annular weights $2j+1$ integrate this over the $U$ radial bins. The program rounds the result up and takes the lesser of it and an independently rounded upper bound for the whole outer lens. A reciprocal of a lower exponential table entry bounds the positive factor.

The integer hinge sums evaluate weighted terms of the form $[h-\Delta_R-(j+1)\,\mathrm{step}]_+$, where $\mathrm{step}=T/L$. A breakpoint is split between its two neighboring grid positions and two cumulative sums evaluate the weighted hinges. At an output grid position this split is exact, since the output cannot lie strictly between those neighbors. For the wrap term the code uses $[x]_+=x+[-x]_+$. The two final angle bins use the bound $\beta=\pi$ directly. Thus the signed combination retains the lower bound on overlap without independently rounding its positive and negative terms. The row is further capped by the upward-rounded reciprocal of the smallest associated fine factor. When this cap is active, its product with every fine factor in the row is at least one. The unattenuated regular integrand is at most $v$, and the same bound covers mixed cells by (F), so the cap remains an upper bound.

### Chord masks and areas

A cell is marked as a forced chord only if its entire possible next-point set lies in $D_Z$. If $C_-=B+s_-e_\theta$ and $\Delta s=s_+-s_-$, one test uses $|Z-C_+|+\Delta s$. A second uses the exact interpolation identity, with $w=\Delta s/s_+$,

$$
|Z-C_-|^2=(1-w)|Z-C_+|^2+w|Z-B|^2-\Delta s\,s_-.
$$

The endpoint distances are bounded above by convexity over their rectangular distance ranges. The direction of $C_+-A$ differs from $B-A$ by at most $\arcsin(s_+/r)$, yielding a lower bound on the angle at $A$ used for $|Z-B|$. Increasing the nonnegative difference of the two squared endpoint bounds and the interpolation fraction, while decreasing the subtracted product, preserves the upper bound. The squared distance along the segment is convex, so the larger of its two endpoint bounds covers the whole segment. The code checks the group enclosures and uses the smaller of the two valid chord bounds. If neither proves a chord, the sector remains in the regular mask. Forced-chord and regular masks are complementary.

For an annular fine sector $i$, the full one-sign area is $(2i+1)\pi/(2N^2M)$. Divide a boundary sector into eight radial intervals. Let $b_+$ be the upper $b$ endpoint, let $s_h=(8i+h+1)/(8N)$ for $0\le h<8$, and let the directed upper turn angle at that radius be $\Theta_h$, where

$$
\Theta_h\ge\pi-\arccos\!\left(\operatorname{clip}
\frac{b_+^2+s_h^2-1}{2b_+s_h}\right).
$$

Writing $\ell=T/M$ and expressing $\Theta_h$ in units of $\pi/T$, the integer area weight for angle bin $m$ is

$$
W_p=\left\lceil\frac{\sum_{h=0}^{7}(2(8i+h)+1)
\min\{\ell,\max(0,\Theta_h-m\ell)\}}{64\ell}\right\rceil.
$$

It bounds the admissible area in the same units as $2i+1$ and never exceeds that full-sector weight. Summing both turn signs gives the complete integral. In the three angular-cap calculations, a disk of radius $R$ at separation $d$ has boundary cosine

$$
f(r)=\frac{d^2+r^2-R^2}{2dr}.
$$

Its minimum on a radial interval occurs at an endpoint or at $r=\sqrt{d^2-R^2}$. The latter half-angle is $\arcsin(R/d)$. The separation is replaced by its lower bound only where $d\ge1\ge r$ and $R\le1$, making $\partial f/\partial d=(d^2-r^2+R^2)/(2d^2r)\ge0$. The zero-radius limit is handled separately.

### Terminal tax and budget

The tax table encloses the sets in $Y_l$ using $64$ bins each for $r=|A-C|$ and $d=|P-A|$ on $[1,2]$, $96$ radial and $128$ signed angular bins around $C$ for $B$, $16$ bins for $q=|P-C|$ on $[1,2]$, $16$ bins for $|\angle ACP|$ on $[0,3\pi/4]$, and $32$ bins for $s'=|B'-C|$. All cell areas and angles are rounded outward. For a tax cell, the largest candidate weight on every overlapping state bin is rounded up to a multiple of $40$. Thus, with $\widehat v=\lceil v/40\rceil$ and $D/40=300$,

$$
H\le40\sum_{k=1}^{300}\left(1-\exp\left[-\lambda\left|\{B\in(D_A\cap D_C)\setminus D_P:\ |B-C|>s',\ \widehat v\ge k\}\right|\right]\right).
$$

The right side is bounded by replacing each set by a union of whole polar cells, except for a certified part removed inside $D_P$. Reflecting the entire $C$-centered picture across the line $CA$ if needed makes the direction of $P$ nonnegative. The $128$ signed $B$-angle cells still cover both sides of $CA$, so this reflection loses no configurations. The histogram stores each radial cell in every $s'$ threshold bin it can meet, using its upper radial endpoint. This safely includes the possibly partial cell at $|B-C|=s'$. Reverse cumulative sums in radial threshold and weight level bound all required $Y_l$. For a polar radius $s$ and angle $\psi$ from $C$ toward $A$,

$$
|A-B|^2=r^2+s^2-2rs\cos\psi,\qquad
\theta=|\psi|+\arctan\frac{s\sin|\psi|}{r-s\cos\psi}.
$$

The extrema used for the first distance include the radial stationary point $s=r\cos\psi$. The angle increases with $s$ and $|\psi|$ and decreases with $r$ on the lens. Directed bounds on these quantities select every possibly intersected state cell. The outer angular boundary of $D_A$ uses the cap formula above. For a $q$ bucket with upper endpoint $q_+$ and a radial subinterval $[s_0,s_1]$, a lower half-angle of $D_P$ is the smaller of the directed lower angles at $s_0,s_1$. This works because the boundary cosine is nondecreasing in $q\ge1$ and has no interior maximum in $s$. If the direction of $P$ from $C$ ranges over $[\alpha_0,\alpha_1]$, the common arc

$$
[\alpha_1-\theta_{P,\mathrm{lo}},\ \alpha_0+\theta_{P,\mathrm{lo}}]
$$

is inside $D_P$ for the whole parameter cell. Its intersection with the outer $D_A$ arc can be subtracted from the latter's area. If the $q$ or angle bounds lie outside the tabulated domain, the full lens bound is used. For each threshold and weight level, an upward-rounded area is converted through a downward exponential bound to an upward bound on $1-e^{-Y_l}$. These values are summed and rounded upward at scale $1000$.

To integrate (T), put $A=(0,0)$, $B'=(b,0)$, $P=(d\cos\gamma,d\sin\gamma)$ and $C=(r\cos\phi,r\sin\phi)$. Reflection permits $0\le\gamma\le\pi/2$. This angle is at most $\pi/2$ because $d>1$, $b\le1$ and $|P-B'|\le1$. Set $\delta=\phi-\gamma$. The tax lookup uses 64 bins for $|\delta|\in[0,\pi]$ and the outer integration uses 64 bins for $\gamma\in[0,\pi/2]$. The disk $D_P$ occupies the exact angular interval $|\delta|\le\omega$, where

$$
\cos\omega=\frac{r^2+d^2-1}{2rd}.
$$

The minimum of $\omega$ over a rectangle in $r,d\in[1,2]$ is obtained from the four corner cosine values. Subtracting this common inner interval from each shifted angular cell is safe. For the table lookup,

$$
q^2=r^2+d^2-2rd\cos|\delta|,\qquad
\cot|\angle ACP|=\frac{r/d-\cos|\delta|}{\sin|\delta|}.
$$

The upper bound for $q^2$ is the maximum of the four $(r,d)$ corner values at the upper $|\delta|$ endpoint. The angle bounds use the appropriate $r,d$ corners, both angular endpoints and, if present, the stationary angle satisfying $\cos|\delta|=d/r$. Directed arctangent bounds handle the quadrants. All overlapping angle buckets are maximized, and the $q$ bucket is chosen using the upper distance. If a lookup cannot be covered, the full-lens table is used.

For each of 96 bins in $b$, 24 in $u=|P-B'|$, and four in $d$, the angular range of $C$ in $D_{B'}\setminus D_A$ is enclosed by the cap formula. On a $\gamma$ bin, the shifted window is enlarged to $[-\theta_{\mathrm{hi}}-\gamma_1,\theta_{\mathrm{hi}}-\gamma_0]$. The lower bound on $s'=|B'-C|$ uses the smallest absolute $\phi=\gamma+\delta$ in the cell and

$$
(s')^2=(r-b)^2+2rb(1-\cos\phi).
$$

Here the lower radial endpoint is at least the upper $b$ endpoint. The admissible $d$ and $\gamma$ bins are bounded using $d\le b+u$ and the cap for $|P-B'|\le u$. A prefix maximum in $\gamma$ and maximum over each $d$ bucket cover all configurations. Annular weights integrate the outward cell bounds and the result is rounded upward. If the resulting integer sum is $M_{\mathrm{tax}}>0$, the stored budget is

$$
\left\lfloor\frac{M_{\mathrm{tax}}\,9142\,3141592654}{2T\,64^2\,1000\,10000\,10^9}\right\rfloor+1.
$$

It is strictly larger than the resulting upper bound. If the numerator is zero the budget is zero, so the tax upper bound is also zero. Infeasible cells may likewise have zero budget. Taking a cumulative maximum over $u$ preserves all upper bounds.

Write the resulting integer budget as $w_{\mathrm{bud}}(b,u,d)$, and let $K=8000$. For each $d$ bucket, define $w_d(b)=w_{\mathrm{bud}}(b,1,d)$ and choose the nondecreasing integer $\psi_d(u)$ by upward rounding the largest applicable $K w_{\mathrm{bud}}(b,u,d)/w_d(b)$, with $\psi_d(1)=K$ when some $w_d$ is positive. Zero denominators are omitted only when their entire budget row is zero. The code checks

$$
w_d(b)\psi_d(u)\ge K w_{\mathrm{bud}}(b,u,d),\qquad
W(b,u,d)=\frac{w_d(b)\psi_d(u)}K,\qquad
W(b,u,d)\le w_d(b).
$$

It also checks the floor using $w_{\max}(b)=\max_d w_d(b)$ and an integer lower bound on $e^{-\lambda|D_Z\cap B(B,b)|}$. That lower bound uses an outward upper lens area with the lower center distance and upper radius in the state cell.

### Exact transfer and acceptance

For each current state, each next sector contributes its outward area weight and either a regular kernel weight times the rounded fine factor and $v$, or a forced-chord kernel weight times $w_d$. The regular and chord masks are complementary. The chord sum takes the maximum over every $d$ bucket intersecting the current state's certified distance interval. Every integer histogram slot is indexed by its coarse row, current $b$ bin and angular offset. Only occupied slots are stored, with each slot assigned to one row block.

For an angular histogram $H_t$, the two turn signs occur at $m-t$ and $m+t+1$. Extend the kernel evenly by $G_{2L-i}=G_i$ on the cyclic group of length $2L=512$, counting the entries at $0$ and $L$ once. Extend the histogram by $H_{-t-1}=H_t$. Its cyclic convolution with $G$ is exactly the sum over both signs. In modular arithmetic with a primitive $512$th root $\omega$, the histogram basis is $\omega^{ht}+\omega^{-h(t+1)}$. The transform of $G$ is even, and the histogram transform satisfies $\widehat H_{-h}=\omega^h\widehat H_h$. Pairing inverse frequencies therefore gives the basis $\omega^{-hm}+\omega^{h(m+1)}$, with frequency zero counted once and the inverse multiplied by $(2L)^{-1}$. At $h=L$, $\omega^L=-1$ makes the histogram coefficient zero. The program verifies primality and checks $\omega^L=-1$. Because $2L$ is a power of two this proves that the root has order $2L$. It computes the transforms modulo

$$
592897,\qquad600577,\qquad606721,
$$

and reconstructs the unique nonnegative sum below their product. Each histogram contains nonnegative integer weights. Their total for a fixed $b$ is bounded by $2N^2MD<2^{52}$, so binary64 binning additions are exact. The verifier checks each stored histogram entry fits in an unsigned 32-bit integer.

Modular products use integer-valued binary64 arrays only after checking that the absolute sum of every dot product plus a residue is below $2^{52}$. Every integer product, partial sum and final sum is then exactly representable, for any accumulation order. In the signed reduction, the computed reciprocal product approximates $x/p$ with error less than $(2^{52}/p)2^{-51}=2/p<1/2$ for $|x|\le2^{52}$ and $p\ge592897$. Rounding it gives an integer whose difference from the exact quotient is less than one. Subtracting that integer multiple of $p$ preserves the residue and leaves absolute value below $p$. The multiple has magnitude below $2^{52}+p<2^{53}$ and is exactly representable. The largest allowed modular dot-product bound including a residue is $94604054315521<2^{52}$. The maximum permitted transfer numerator is

$$
2N^2MD\max(K,4K)=115964116992000000
<216041396648245249,
$$

the product of the three primes. Representative signed 64-bit assertions include the following, with $R_F=6144$ and $\mathrm{LCM}=384$.

$$
\begin{aligned}
9R_F^2(S+12)&<2^{63},\\
4R_B^2U^2(S/1000)&<2^{63},\\
6TU^2\left(\left\lfloor\frac{G\,9142\,P_1}{10000S}\right\rfloor+1\right)&<2^{63},\\
9S\,\mathrm{LCM}^2&<2^{63},\\
2TR_H(4R_H)(D\cdot1000)&<2^{63}.
\end{aligned}
$$

These cover representative squared-distance, lens, hinge and tax intermediates. The program asserts the other index, product, reconstruction and denominator bounds as well. It also compares 16 grid entries, including both turn signs and each chord bucket, against direct ungrouped integer sums.

Let $Y_{\mathrm{reg}}$ and $Y_{{\mathrm{ch}},d}$ be the reconstructed sums, and define

$$
Z_0=\left\lfloor\frac{2N^2MK\,10000\,10^9}{9142\cdot3141592654}\right\rfloor.
$$

On each retained state the acceptance check is the strict integer inequality

$$
Y_{\mathrm{reg}}+\max_{d\ {\mathrm{feasible}}}Y_{{\mathrm{ch}},d}<Z_0v.
$$

The upper bound on $\pi$ makes this sufficient for (R). The floor is checked on every retained state, the factored budget dominates the strictly rounded positive tax bounds, and every zero tax budget has zero certified numerator. Since the number of cells is finite, successful strict integer comparisons give one common $\rho<1$ for (R) and (T), including the zero-weight cases. The analytical theorem then gives $\lambda_c\ge9142/10000$.

## Certified upper bound by signed tile exploration

The exploration of hexagonal cells follows the queue argument of cngilliland in [pull request 308237](https://github.com/lefttosolve2/open-math-agents/pull/308237), as adapted in detochenko's [pull request 284633](https://github.com/lefttosolve2/open-math-agents/pull/284633). The use of guaranteed links between finite tiles is related to [pull request 241947](https://github.com/lefttosolve2/open-math-agents/pull/241947). The following proof uses its own signed tests and keeps only links guaranteed by the tile geometry.

The certified parameters are $\lambda_+=399/200$, $n=640$, $p_0=419/1000$ and $d=19/25$. Let $Q=10^9$. The triangular lattice of cell centers has spacing $d$. Its Voronoi cells are regular hexagons with area $d^2\sqrt3/2$ and diameter $2d/\sqrt3<1$. In each cell the verifier works with an independent Poisson cloud of rational mean

$$
\mu=10^{-8}\left\lfloor10^8\lambda_+\frac{361\sqrt3}{1250}\right\rfloor.
$$

It verifies this floor by integer squares. This process is obtained by thinning the intensity-$\lambda_+$ process. Partition each hexagon into $M=6n^2$ equal-area equilateral triangles. Each tile has circumradius $d/(3n)$. Connect all points in one cell, and connect points in neighboring cells only when their two tiles have maximum mutual distance at most $1$. This graph is a subgraph of the Gilbert graph. All tile counts are independent Poisson variables of mean $\mu/M$, and all events below depend only on those counts.

### Seed and finite exploration

At the origin cell require every tile to contain a point. This event has positive probability and is independent of all other cells. A tile in an adjacent cell is the translate by a lattice vector of a tile in the seed. Any two points in those corresponding tiles have distance at most $d+2d/(3n)<1$, which is checked in integer arithmetic. Thus, under the seed event, a neighboring cloud is linked to the seed exactly when it is nonempty. The seed is a clique and connects to the added origin. The six seed tests are independent and each succeeds with probability $1-e^{-\mu}$. The verifier proves this is strictly greater than $1/2$ and at least $p_0$.

In a finite lattice ball test the six neighbors of the seed. Stop if a successful test discovers the outer layer. Otherwise queue successes and discard failures. Then expand only queued interior cells in first-in, first-out order, testing each previously untested neighboring cell once, and stop on discovering the outer layer. A successful test means that the two clouds have a link under the prescribed sufficient tile test (G). A failed test permanently discards that cell. Only cell identities and success or failure outcomes enter the recorded history. No tile count or location is revealed. In the incoming-edge frame a nonseed expansion has at most three fresh directions $-1,0,1$ in multiples of $60^\circ$. Its parent and their two common neighboring cells are already known, since the parent tested all previously untested neighbors when it was expanded.

A possible history is exactly the intersection of the recorded tests and the seed event. In particular, adjacency by itself imposes no condition. Remove the seed and require its successful children to be nonempty. The remaining successful tests form a forest, each failed test is a leaf, and each successful vertex has at most three children. Cutting a successful edge separates two independent cloud systems before that edge is imposed. Nonemptiness at every successful vertex may be included explicitly because its incident successful test already implies it. The root of each detached component is treated as nonempty.

### Five scores and the detached-component induction

For a tile $t$ in a cell, let $a_j(t)$ be the fraction of tiles in neighbor direction $j$ that are guaranteed linked to $t$. For a cloud $P$, let $A_j(P)$ be the union of all such neighbor tiles reached from occupied tiles of $P$, and let $\nu$ be normalized cell area. Put

$$
z(P)=1-e^{-\mu\nu(A_0(P))},\qquad
h(t)\le1-e^{-\mu a_0(t)}.
$$

For every occupied $t$, $z(P)\ge h(t)$. The first signed score is $s_0(t)=h(t)-p_0$, rounded down. Four further scores correspond to the fresh-direction classes $J=\{0\}$, $\{0,1\}$, $\{-1,1\}$ and $\{-1,0,1\}$. The orientation-independent estimate below allows us to rotate and reflect these classes to cover every nonempty subset of the three directions.

Fix one class $J$ with $k=|J|$. Sort the tiles by increasing $\sum_{j\in J}a_j(t)$ and group equal rounded values. Let $q_i$ be the fraction of tiles through group $i$, and let $v_i$ be an upper bound on $\exp(-\mu\sum_{j\in J}a_j(t))$ in that group. Then $v_i$ is nonincreasing. For a fresh nonempty cloud $Y$ let $T$ be its highest occupied group, and set $c=2^{-k}$. Given such a $Y$, the probability that all the fresh neighbors in $J$ fail is

$$
F_J(Y)=\exp\!\left(-\mu\sum_{j\in J}\nu(A_j(Y))\right)\le v_T.
$$

For $S_i$ equal to the first $i$ groups, independence of the Poisson counts inside and outside $S_i$ gives

$$
\Pr(Y\hbox{ hits }P,\ T\le i)
=e^{-\mu(1-q_i)}\bigl(1-e^{-\mu\nu(A_0(P)\cap S_i)}\bigr)
\le e^{-\mu(1-q_i)}\min\{z(P),1-e^{-\mu q_i}\}.
$$

The empty cloud never hits. The bound on the intersection uses only $z(P)$ and $q_i$, so it does not retain the orientation of the incoming region. We may therefore rotate or reflect the fresh cell's outgoing coverage histogram to use the representative direction classes above, including for singleton sets. Summation by parts gives the unconditional signed bound

$$
\begin{aligned}
\mathbb E_Y[\mathbf1_{\{Y\text{ hits }P\}}(F_J(Y)-c)]
&\le\Psi_J(z(P)),\\
\Psi_J(z)&=(v_{\mathrm{last}}-c)z+
\sum_{i<\mathrm{last}}(v_i-v_{i+1})
 e^{-\mu(1-q_i)}\min\{z,1-e^{-\mu q_i}\}.
\end{aligned}
$$

Every difference $v_i-v_{i+1}$ is nonnegative. The program rounds each tail and breakpoint upward and sets

$$
s_J(t)\le-\max_{h(t)\le z\le1}\Psi_J(z).
$$

Because the displayed upper function is piecewise linear, its maximum occurs at $h(t)$, $1$, or an intervening breakpoint. The verifier checks all these points by exact prefix slopes and suffix maxima. The maximization is performed before division by the hit probability. In particular, the negative coefficient $v_{\mathrm{last}}-c$ is retained with its sign.

For any of the five scores $s$, define for a cloud $P$

$$
U(P)=\max_{t\text{ occupied}}s(t)_+,\qquad
V_F(P)=\min_{t\text{ occupied}}(-s(t))_+
 \exp\!\left(-\mu\sum_{j\in F}a_j(t)\right),
$$

with both zero for the empty cloud. Put $H=\mathbb EU$ and $P_0=\Pr(\text{no tile with }s\ge0\text{ is occupied})$. For each possible set $F$ of $f$ failed leaves the program checks, for some $\alpha\in\{0,1/20,\ldots,19/20\}$,

$$
(1-\alpha)H e^{-\mu f}p_0^{3-f}
>\mathbb E\left[\left(V_F-\frac{\alpha H e^{-\mu f}}{P_0}\right)_+\right].
\tag{U}
$$

The nine patterns checked, up to reflection and rotation of a cut edge, are

$$
\varnothing,\quad\{1\},\quad\{2\},\quad\{3\},\quad
\{1,5\},\quad\{1,2\},\quad\{2,3\},\quad\{2,4\},\quad\{2,3,4\}.
$$

They include all feasible failed-leaf sets after deleting an incident successful edge. There are at most three remaining incident tests. When the cut edge is a child edge the possible failed directions are subsets of $\{-1,1\}$, $\{1,2\}$ or their reflections. When it is the parent edge they are subsets of $\{2,3,4\}$. Rotations preserve the tile construction and the tested scores.

We prove by induction on the size of a detached component that its endpoint has expected probability at least $p_0$ of hitting an independent fresh cloud. At the endpoint $P$, integrating out failed leaves and independently normalized successful subcomponents gives a density proportional to

$$
\mathbf1_{P\ne\varnothing}D(P)G(P),\quad
D(P)=e^{-\mu\sum_{j\in F}\nu(A_j(P))},\quad
G(P)=\prod_{i=1}^{k}g_i(P),\qquad k+f\le3.
$$

Here $g_i(P)$ is the probability of linking $P$ to the independently normalized smaller successful component. It is increasing in the tile counts, lies in $[0,1]$, and has ordinary Poisson expectation at least $p_0$ by the induction hypothesis on the opposite side of the cut. For $k=0$, set $G=1$. The seed is removed before this induction. Conditioning on nonemptiness is included in the displayed density and does not require an association inequality for a conditioned law.

Let $S(P)=\max_{t\text{ occupied}}s(t)$. Since $D(P)\ge e^{-\mu f}$, and for each occupied $t$ the failure probability is at most $e^{-\mu\sum_{j\in F}a_j(t)}$, the signed expectation is bounded below by

$$
\mathbb E[\mathbf1_{P\ne\varnothing}S(P)D(P)G(P)]
\ge e^{-\mu f}\mathbb E[UG]-\mathbb E[V_FG].
$$

The ordinary tile counts are independent. For increasing functions of finitely many independent counts, association follows from the one-variable covariance inequality and induction over the coordinates. Applying it to $U,g_1,\ldots,g_k$ yields

$$
\mathbb E[UG]\ge H\prod_i\mathbb Eg_i\ge H p_0^{3-f}.
$$

Let $B$ be $P$ restricted to the negative-score tiles. The variables determining $U$ are independent of $B$, while $G(P)\ge G(B)$, so $\mathbb E[UG]\ge H\mathbb E[G(B)]$. Combine these two lower bounds with weights $1-\alpha$ and $\alpha$. The loss $V_F$ can be positive only when no nonnegative-score tile is occupied. That event is independent of $B$, and on it $P=B$. Consequently, for $c_F=\alpha H e^{-\mu f}/P_0$,

$$
\mathbb E[V_FG]\le\mathbb E[(V_F-c_F)_+]+c_FP_0\,\mathbb E[G(B)].
$$

The last term cancels the $\alpha$ part of the gain. Inequality (U) makes the signed expectation strictly positive. For $s_0$ this implies the detached hit bound, completing the induction, including the one-vertex base case. For each $s_J$, the same argument and $\Psi_J(z(P))\le-S(P)$ give a strictly negative signed excess after imposing any possible history.

### From the signed tests to percolation

Just before expanding a nonseed cell $Y$, detach its incoming successful edge. The parent component obeys the preceding induction and $Y$ has its ordinary independent Poisson law before the edge is reimposed. The incoming hit has positive probability. For a nonempty fresh subset $J$, the signed argument shows that the conditional probability that every test in $J$ fails is strictly below $2^{-|J|}$. These statements remain true after conditioning on any recorded positive-probability history, since the history contains no additional information.

For a seed child the incoming region is the whole child cell, so $z_{\mathrm{seed}}=1-e^{-\mu}$. Each checked score has $H>0$, because the left side of (U) is positive. Thus some tile has $s_J(t)>0$. Since $h(t)\le z_{\mathrm{seed}}$, this implies $\Psi_J(z_{\mathrm{seed}})<0$. Dividing by $z_{\mathrm{seed}}>0$ gives a strictly negative conditional excess. The same joint-failure bound follows without treating the seed as a degree-three vertex.

There are finitely many scores and failed patterns. After removing common branch-normalization constants, the denominator for a nonseed child is $\mathbb E[\mathbf1_{P\ne\varnothing}D(P)G(P)z(P)]\in(0,1]$. A strict unnormalized margin $\Delta$ therefore bounds the conditional excess above by $-\Delta$. Together with the seed bounds and the strict seed-test margin, the finitely many certified margins give a single $p>1/2$ such that every nonempty set of $k\le3$ fresh tests fails with conditional probability at most $(1-p)^k$, for every finite history and every exploration radius. The exact value of $p$ is not needed.

Compare the exploration to independent site percolation on the triangular lattice with parameter $p$. In a finite ball, define a hybrid with the first $j$ expansion blocks using the real tests and all later blocks using fresh independent ideal site coins. Compare it to the hybrid with $j+1$ real blocks, conditioning on their common real prefix. Give the remaining, as yet untested sites fresh independent ideal coins and fix the outcomes outside the current block. The event of reaching the outer layer is then either already decided or is the event that at least one site in a fixed subset of the current block succeeds. To see this, take a successful route and keep the suffix after its last current-block site. That suffix uses only fixed ideal sites. The joint-failure bound proves that replacing the current ideal block by the real block cannot decrease the crossing probability. Iterating the hybrids, including the seed block, compares the fully real exploration to the ideal site process.

By [Bollobás and Riordan, Theorem 14](https://arxiv.org/pdf/math/0412510#page=18), independent triangular site percolation with $p>1/2$ has positive probability of an infinite open cluster. Hence every finite exploration reaches its outer layer with a probability bounded below by a positive constant independent of its radius, after including the positive seed probability. For each radius, exploration success implies that the actual guaranteed-link graph reaches that layer. The exploration rules may depend on the radius, but the actual graph-reach events are nested as radius increases. Their intersection therefore has positive probability, and local finiteness implies an infinite cluster. Since the constructed graph is a subgraph of the Gilbert graph at intensity $\lambda_+$, this proves $\lambda_c\le\lambda_+$.

### Exact tile coverage

Use a $60^\circ$ coordinate basis whose vectors have length $d/(\sqrt3\,n)$. In the coordinate square indexed by $(i,j)$, the vertices for type $t=1$ are $(i,j)$, $(i+1,j)$ and $(i,j+1)$. For type $t=2$ they are $(i+1,j+1)$, $(i+1,j)$ and $(i,j+1)$. Their center has coordinates $(i+t/3,j+t/3)$. The hexagon in these coordinates is $\max(|x|,|y|,|x+y|)\le n$. Its six bounding lines follow tile edges, so a tile belongs to the hexagon exactly when its centroid is interior. Ties on edges have zero area. Active tiles have $t\in\{1,2\}$, $-n\le i,j<n$, and

$$
-3n<3(i+j)+2t<3n.
$$

For the adjacent cell in direction $(1,1)$, a source tile $(i,j,t)$ and a target tile $(I,J,t')$ have center displacement coordinates proportional to

$$
u=3(I+n-i)+t'-t,\qquad v=3(J+n-j)+t'-t.
$$

Their centers have squared distance $d^2(u^2+uv+v^2)/(27n^2)$. The three vertex offsets from the center, in units of one third of the coordinate basis, are

$$
V_1=\{(-1,-1),(2,-1),(-1,2)\},\qquad
V_2=\{(1,1),(-2,1),(1,-2)\}=-V_1.
$$

The two tiles are declared linked precisely when every pair of their vertices has distance at most one. Equivalently, for every $(\Delta u,\Delta v)\in V_{t'}-V_t$,

$$
361\bigl((u+\Delta u)^2+(u+\Delta u)(v+\Delta v)+(v+\Delta v)^2\bigr)
\le27\cdot625\,n^2.
\tag{G}
$$

All nine vertex pairs are tested, with duplicates in the difference set removed. Since distance is separately convex on each triangle, the maximum over both triangles is attained at a vertex pair. Thus (G) guarantees every cross-tile point pair is connected. For identical types, $V_2-V_2=V_1-V_1$, so the two same-type cases share one difference set. Fixing the center's $u$ and a vertex offset, its admissible integer $v$ form a contiguous interval because $(2v'+u')^2\le4L-3(u')^2$, where $(u',v')=(u+\Delta u,v+\Delta v)$ and $L=\lfloor27\cdot625n^2/361\rfloor$. Integer square roots and directed endpoint divisions produce each interval exactly. Intersecting the intervals for all vertex differences implements all nine tests. The active tiles in any target row also form an interval. The number of target tiles satisfying (G) for each source-row position is their discrete interval convolution. Four impulses in the second-difference array mark its rising edge, plateau and falling edge. Two integer prefix sums recover every count without approximation. Counts in all six directions are obtained by exact $60^\circ$ rotations of the tile indices. One clockwise rotation is

$$
(i,j,t)\longmapsto(i+j+t-1,-i-1,3-t).
$$

Repeated application gives all six orientations. The verifier checks that there are exactly $6n^2$ active tiles and that every direction count is between $1$ and $M$.

### Directed probability and score arithmetic

The scale for cell means is $10^8$, the exponential polynomial scale is $10^{12}$, probabilities use $Q=10^9$, coverage scores use $10^4$, and signed scores use $10^7$. The rational $p_0$ is required to be exactly representable at scale $Q$. The scalar exponential enclosure uses interval Horner evaluation of the degree-30 Taylor polynomial for $e^{-x}$ with floors and ceilings at every step. For $0\le x\le4$, the alternating-series remainder has magnitude at most $4^{31}/31!$, so the asserted inequality $10^{12}4^{31}\le31!$ makes subtraction of one polynomial-scale unit sufficient for the lower endpoint. Division by $10^3$ is rounded outward to scale $Q$.

Array exponentials with $0\le x\le2$ first round their arguments outward to the $10^{-6}$ grid, then use the same interval Horner recurrence. Starting at the polynomial scale, the interval endpoints stay between zero and that scale through every step with divisor $j\ge2$. Indeed $x/j\le1$, and directed integer multiplication and division preserve the bound. Thus interval multiplication is valid until the final step with $j=1$. A larger argument lowers the exponential, so the directions of both bounds are preserved. The implementation asserts the supported mean and argument ranges. All zero exponents are exactly $Q$.

For each coverage sum, the verifier rounds the normalized count down to a $10^{-4}$ grid before looking up an upper exponential. The resulting values $v_i$ are made nonincreasing by a downward cumulative envelope of already valid upper bounds. For $h(t)$ it uses $Q$ minus an upper exponential, and then rounds the signed score down. In the four $\Psi_J$ functions the tail and breakpoint use upper probability bounds. Their products, slopes, intercepts and maxima are evaluated as Python integers at scale $Q^3$. The resulting negative maxima are rounded down at scale $10^7$. These directions are needed even when the last affine coefficient or the signed score is negative.

For $H$, a histogram of $s_+$ uses the layer-cake identity. If $x_1<\cdots<x_r$ are positive score levels,

$$
H=\sum_{i=1}^r(x_i-x_{i-1})
\Pr(\hbox{some tile with }s_+\ge x_i\hbox{ is occupied}),\qquad x_0=0.
$$

Each occupancy probability is bounded below by subtracting an upper exponential from $1$. The probability $P_0$ is bounded above. For a failure pattern, the upper value of $V_F$ at a negative-score tile uses its nonnegative deficit times an upper failure exponential, rounded upward. Nonnegative tiles are placed in the zero level. Let $\widehat V_F$ be the minimum of these upward-rounded levels over occupied tiles, with value zero on the empty cloud. Let $N_{\le x}$ count tiles whose rounded level is at most $x$. For $x\ge0$ we have

$$
\Pr(V_F>x)\le\Pr(\widehat V_F>x)=e^{-\mu N_{\le x}/M}-e^{-\mu},
$$

where the subtraction excludes the empty cloud. The first exponential is rounded up and the second down. Summing these upper tails over the score intervals bounds $\mathbb E[(V_F-c)_+]$. In (U), $H$ and $e^{-\mu f}$ are rounded down, $P_0$ is rounded up, and the offset $c$ is rounded down. The left side is therefore bounded below and the right side above. The program searches only the stated finite grid of $\alpha$ and requires a strictly positive exact rational margin for every one of the $5\times9$ cases.

The coverage and histogram arrays use signed 64-bit integers with explicit bounds including $3M\cdot10^4<2^{63}$, $10^7Q<2^{63}$, $M(\mu_{\mathrm{int}}+10^8)<2^{63}$ and $2\cdot10^6\cdot10^{12}<2^{63}$. Histogram counts are at most $M$. For a tail or gain sum, the nonnegative score increments total at most $10^7$ and each probability bound is at most $Q$, so their products and sums are at most $10^7Q$. Products at scale $Q^3$ and the final rational margins use arbitrary-precision integers. No floating-point estimate is an acceptance condition.
