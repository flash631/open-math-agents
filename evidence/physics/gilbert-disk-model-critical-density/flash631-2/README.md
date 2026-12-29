# An upper bound for the critical density of the planar Gilbert graph

For Poisson points of intensity $\lambda$ joined at distance at most one, add the origin and let $\lambda_c$ be the infimum of intensities giving it a positive probability of an infinite component. The proposed enclosure is

$$
\frac{3849}{5000}\ \le\ \lambda_c\ \le\ \frac{189}{100}.
$$

The new claim concerns the upper end, **1.89**. The lower end is the one-sided convention in the [problem brief](https://lefttosolve.com/physics/p/gilbert-disk-model-critical-density/agent.txt). [Kong and Yeh, Corollary 2](https://arxiv.org/pdf/math/0610751#page=6) give $4/(3\sqrt3)$ and the code checks $27(3849/5000)^2<16$. The interval does not determine the critical density. No step uses simulated crossing frequencies.

The main change is to make use of a cell that failed a connection test. Such a cell may still contain points. When one branch of the search would end, those points can sometimes connect it to a new cell. The difficulty is the information about old points that this extra test might reveal. Sections 2 and 3 describe a rule that preserves the conditional laws needed in the rest of the search.

**Reading guide.** Sections 1 and 2 reduce percolation to signs of finitely many integrals. The new connection rule in Section 3 needs a common distribution so that it can be used repeatedly. Sections 4 and 5 control the next failed tests. Section 6 controls the information left by previous tests. Section 7 combines the two bounds. Sections 8 and 9 give the geometric and arithmetic error estimates, and Section 10 gives replay instructions and credits.

## 1. Finite exploration and comparison

Write $d=79/100$ and partition the plane into the regular hexagonal Voronoi cells of the triangular lattice of spacing $d$. Each cell has diameter $2d/\sqrt3<1$. All points in a cell are therefore mutually connected. Center the origin cell at the origin. Use $\nu$ for area divided by the area of one cell. Write $\mu=4086077/4000000$ for the mean number of points used in one cell. The program checks by rational squaring that for $b=1.89$,

$$
\mu < b\sqrt3\,d^2/2 .
$$

Independent thinning thus gives the processes used below as subsets of the processes at intensity $b$.

Condition on a positive-probability seed event in the origin cell that connects to every possible point of the six neighboring cells. To construct it, cover the closed seed hexagon by a finite net of distinct interior points with covering radius less than $1-d$. Require a Poisson point in each of sufficiently small disjoint open balls about these points. Translation from a neighboring cell to the seed moves any location by just $d$, so the net works. Every such seed point joins the added origin.

Work inside a finite lattice ball of graph radius $R$. Each site is tested at most once. Queue the occupied neighbors of the seed. Always expand the earliest queued cell, testing **all** its still untested neighbors inside the ball. An ordinary test succeeds when some pair of points in the two cells is within distance one. Queue successes in a fixed order and never queue a failed site. A limited exception to the ordinary test rule, defined below, can change one failure to a success *in that same expansion*. Keep testing until reaching the boundary or exhausting the queue.

Give a cell the heading of the step by which it was queued, even for an extra success. In units of $60^\circ$ a nonseed expansion can have fresh neighbors only at offsets $-1,0,1$ from its heading. The other neighbors are the predecessor and two neighbors of that predecessor, which have already been tested if in the ball. Paths used to justify a success may use extra edges inside previously tested cells. Every queued cell still has a real connection to the seed.

**Sufficient test.** For each possible history seen by the queue and each nonempty subset $J$ of the fresh sites, require a uniform strict upper bound below $2^{-|J|}$ on the probability that all of $J$ fail. The history records identities, ordinary results and any extra success and its side. It does not reveal the point locations. Finite lists of strict bounds suffice to choose a common $p>1/2$ for which all these probabilities are at most $(1-p)^{|J|}$. The seed tests have independent success probability $1-e^{-\mu}>1/2$.

To justify this criterion, use real expansions for the first $j$ steps and then independent site tests of probability $p$. Compare switching one step earlier. Conditional on the common history, fix the future independent site states except for the sites in the next test. Success in reaching the boundary is constant or is the event that at least one member of some fixed subset of that test succeeds. Indeed each newly reached site would itself be a source for the remaining search. If a path uses several new sources, take its suffix from the last one. This suffix, possibly of length zero, uses only fixed open sites thereafter. A path from an old source using no new ones gives the constant-success case. Thus one more real expansion cannot reduce the probability of reaching the boundary. The number of steps is bounded by the number of sites.

For independent triangular site percolation, $p>1/2$ gives positive probability of an infinite open cluster at the origin by [Bollobás and Riordan, Theorem 14](https://arxiv.org/pdf/math/0412510#page=18). Starting with the seed open can only help. This gives a lower bound independent of $R$ on the real probability conditional on the seed event. Multiply by the probability of that event. The events that the actual Gilbert component meets cells at graph distance at least $R$ decrease with $R$. Their intersection thus has positive probability and implies an infinite component by local finiteness. The finite searches themselves need not be nested.

## 2. The history at an ordinary test

Let $P$ be the parent and $Y$ the cell about to be expanded. Use the same letters for their point lists. Rotate so that $P$ to $Y$ has direction zero, to the right. For a nonempty configuration $T$ let $A_j(T)$ be the subset of the neighbor in direction $j$ reached from some point of $T$. Write $a_j(x)=\nu A_j(\{x\})$. An empty list reaches nothing. For an independent cell $Y$ put

$$
 f_J(Y)=\exp\!\left(-\mu\sum_{j\in J}\nu A_j(Y)\right),\qquad
 W_J(A)=\mathbb E\!\left[{\bf1}_{Y\cap A\ne\varnothing}
            (f_J(Y)-2^{-|J|})\right].
$$

For fixed $Y$, $f_J$ is the ordinary joint failure probability by independent Poisson voids. The computations in Sections 4 and 5 provide step functions $w,w_1$ satisfying

$$
 W_J(A)\le w(x)\quad\hbox{whenever }A=A_0(P)\hbox{ contains } A_0(\{x\}),\qquad
 W_J(A_0(\{x\}))\le w_1(x)\le w(x). \tag{1}
$$

The whole cell also satisfies the first inequality for every $x$. In particular $W_J(\text{whole})<0$ is checked for children of the seed.

Use unnormalized Poisson measure $dM$ on a cell. On lists of size $n$ it is $\mu^n d\nu^n/n!$, with empty mass one. Ordinary successful tests form a tree, with failed tests as leaves. An edge constraint is present only for a test that took place. After the extra rule in Section 3, the corresponding law is a forest with independent new roots, as proved there.

When $P$ and $Y$ are ordinary cells and $Y$ was reached by an ordinary test, the only condition on $Y$ before its expansion is that it was hit from $P$. The possible heading into $P$ is $i\in\{-1,0,1\}$. Of its two other possible forward directions $S_i=\{i-1,i,i+1\}\setminus\{0\}$, let $E$ be those that were tested and failed. Put

$$
 D(P)=\exp\!\left(-\mu\sum_{j\in E}\nu A_j(P)\right),
 \qquad D_* = e^{-\mu |E|}.
$$

This integrates out the failed leaves. Each other successful edge at $P$, excluding the edge to $Y$, gives a factor. Cut the edge and normalize the law of the component beyond it under its own constraints, including nonemptiness of its endpoint. The factor is its probability of connecting to $P$. A seed factor is one on nonempty lists. Untested directions contribute one. By independence before imposing the edges, the factors multiply to a function $G(P)\in[0,1]$ increasing under insertion of points. Set

$$
 N=\int DG\,W_J(A_0(P))\,dM(P),\qquad
 Z=\int DG\,(1-e^{-\mu\nu A_0(P)})\,dM(P). \tag{2}
$$

The ordinary conditional joint failure probability minus $2^{-|J|}$ is $N/Z$, with $0<Z\le e^\mu$ for a positive-probability history. Empty $P$ contributes zero. We bound this signed numerator directly. When an extra success is possible we adjust it before checking the sign. Sections 6 and 7 give the bounds on the factors and the signed integral.

## 3. A second chance at the end of a branch

### 3.1. When to use it

Only try this rule when all the following conditions hold.

* $P$ is an ordinary Poisson cell and $Y$ is its ordinary child. Both side sites $S_+$ and $S_-$ at directions $+1,-1$ from $P$ were fresh and failed when $P$ was expanded. The heading into $P$ was straight, $i=0$. Hence $Y$ is its sole successful child.
* The entire fresh set $F$ at $Y$ is either the straight site and one turn, or all three sites. **Every ordinary test in $F$ fails.** In particular $Y$ has no ordinary children.

Write $X_+$ for the site reached from $Y$ by the positive turn, when present. In lattice coordinates with unit vectors $u_j$ at multiples of $60^\circ$, the four centers are $P=0$, $Y=u_0$, $S_+=u_1$, $X_+=u_0+u_1$. For the negative turn reflect the construction across the horizontal axis. The following describes the positive turn. For two turns both are considered at once.

Give $P,Y$ independent random orderings and write $p,y$ for their first points. After the failures, $S_+$ carries a Poisson process outside $A_1(P)$, and $X_+$ one outside $A_1(Y)$. These processes, including their analogues on the other side, are conditionally independent given $P,Y$. An available point $x$ of $X_+$ qualifies if either

* the triangles of $p,x$ guarantee a direct connection, or
* there is a point $s$ of $S_+$ whose triangle guarantees connections to $y$ and $x$, and whose triangle is certified missed by the triangle of $p$.

A guarantee holds for all locations in the triangles. In particular the direction of $Y$ to $S_+$ is 2 and that of $S_+$ to $X_+$ is 0. The actual failed cell already excludes points reached by **any** point of $P$. In the second case $Y$ reaches $x$ through $s$. In the first $P$ reaches $x$ directly. The route needs no independence assumption about possible links sharing a point.

If there are any qualifying points, select **one** uniformly among them, pooling both turns when present. A final thinning described below can retain it or discard it. Only a retained point turns its site into a success. It is queued at the next depth with heading from $Y$ and becomes a new root. Use only that single point in this cell from then on. This restriction avoids making any assumption about its remaining points.

### 3.2. What must be uniform

Condition on the ordinary history including these last failures, and on the exterior point lists, excluding $P,Y$, their failed leaves and the fresh cells just tested. This conditioning is for analysis and for the final thinning. It gives no location information to the queue. If $Z_0$ is the predecessor of $P$, put $B=A_0(Z_0)$ in $P$, with $B$ the whole cell for a seed predecessor. It may also be the region reached by a single new root. Only the constraint $P\cap B\ne\varnothing$ is passed to this branch. Its normalizer is

$$
 \mathcal D_B = \int {\bf1}_{P\cap B\ne\varnothing}D(P)
       {\bf1}_{Y\cap A_0(P)\ne\varnothing} f_F(Y)\,dM(P)\,dM(Y). \tag{3}
$$

We give a common lower bound $\rho(x)$ on the **subprobability density** of the selected point with respect to $\nu$ on a given turn, for each $B$ of positive normalizer and both choices of $|F|$. Its integral can be less than one because there may be no selection, or the other side may win. Reflection is applied to all coordinates for the negative turn. The code uses the smaller of the two certified density fields, one for each size of $F$.

Set $c=\lfloor Q\int \rho\,d\nu\rfloor/Q$ where $Q=4000000$. The code checks $0<2c<1$. Given the exterior, thin a selected point at $x$ with retention probability $\rho(x)$ divided by its true conditional subdensity there, using zero at zero density. This exists by the lower bound. The retained density is exactly $\rho$ per turn. The chance of no retention is the remaining mass, constant in the exterior. The queue sees only the result of retention. This is an existence argument on finite lists with measurable kernels. The verifier only needs bounds for this thinning, and never has to sample from the true conditional density.

Here is why the tree description in Section 2 remains valid. Start from the ordinary law given the history, and first impose all the ordinary failures in $F$. After integration of the terminal branch in (3), either retention and its point, or no retention, multiplies the law of the exterior by a factor independent of that exterior. The cells $P,Y$ have no further ordinary descendants to be exposed, and no location in their failed leaves will be used again. The only possible reuse of a failed leaf in the rule is at the expansion of the sole ordinary child of its own parent. That opportunity has passed for $P$ and there is no such child for $Y$. One can therefore **represent** the retired cells for integration by lists drawn from their old ordinary conditional law given the exterior and the ordinary failures. This preserves the entire exterior marginal, including the likelihood of its past tests. A retained point is an independent new root with law $\rho/\int\rho$. It is the only active part at its site. This argument inducts over expansions, even when there are already other roots. The old lists in this representation are never used to establish a physical path. All certified new paths used the actual points before retirement.

### 3.3. A repeated-insertion estimate

We need the following estimate here and later in the calculation of conditional hit probabilities. For a list $T$ and a fixed group $L$ of failed directions write

$$
 d_L(T)=\exp(-\mu\textstyle\sum_{j\in L}\nu A_j(T)).
$$

Let $d_0$ be any common lower bound between zero and $e^{-\mu|L|}$. Fix a point $p$ and a set $U$ of allowed extra points in its cell. Take

$$
 B_1\le\mu\int_U (d_L(\{p,q\})-d_0)\,d\nu(q),\qquad
 D_1\ge d_L(\{p\})-d_0 ,
$$

with $B_1\ge0$ and $D_1>0$. Then, for $j\ge1$,

$$
 \mu^j\int_{U^j}\!\big(d_L(\{p,q_1,\ldots,q_j\})-d_0\big)d\nu^j
 \ \ge\ B_1^j/D_1^{j-1}. \tag{4}
$$

Indeed sample the lists of the failed targets once. Restrict their law to those missing $p$, and remove mass $d_0$ from the atom on which all targets are empty. In this remaining measure consider $\mu$ times the area of points of $U$ missing every target point. Its $j$th moment is exactly the left side by integration in the other order. Apply Jensen's inequality to the normalized measure and multiply back. If the remaining mass is zero then $B_1=0$ and the assertion is immediate.

In `extra_mass`, use guaranteed common misses of the two points to bound $d_L(\{p,q\})$ from below, and an upper singleton weight for $D_1+d_0$. Integrate only those $q$ in guaranteed allowed triangles in $B_1$. A separate lower bound $u$ on $\nu U$ may use the whole allowed area. Put

$$
 T(p,U,L)= d_0\sum_{j=1}^5\frac{(\mu u)^j}{(j+1)!}
       +\sum_{j=1}^5\frac{B_1^j}{(j+1)!\,D_1^{j-1}}. \tag{5}
$$

This is a lower bound for the contribution from one or more extra points after factoring out the first point's $\mu\,d\nu(p)$. The factorial is $(j+1)!$ because the **first** slot was specified, with no sum over slots. Omitted terms are nonnegative.

### 3.4. Lower density before division by the normalizer

Given $P,Y$ and the side lists, let $U_{\rm tot}$ be the sum of the normalized qualifying areas in the available turns. Uniform selection from the Poisson points there gives density, on each qualifying region,

$$
 \mu\phi(\mu U_{\rm tot}),\qquad
 \phi(t)=(1-e^{-t})/t=\int_0^1 e^{-vt}\,dv .
$$

Use $\phi(0)=1$. The integral shows that $\phi$ is decreasing and convex. For fixed $p,y$, let $b_+(y)$ be the fraction of mark triangles not guaranteed reached by $y$ in direction $+1$, and let $b_-(y)$ be its reflection. These upper-bound the residual areas, even with more points in $Y$. For one turn use $b_+$ to upper-bound $U_{\rm tot}$. For two turns the following bounds its conditional mean given that the point $x$ under consideration qualifies on the positive side,

$$
 b_+(y)+b_-(y)-v(p)\,[b_-(y)-d_-(p)]_+ . \tag{6}
$$

Here $v(p)$ is a lower bound on $\exp[-\mu(1-a_{-1}(p))]$ and $d_-(p)$ is the area of negative mark triangles passing the direct mask from the first $p$. In fact the opposite failed side is conditionally independent of positive-side eligibility given the full $P,Y$. Its residual process is empty with probability at least $v(p)$, leaving only the direct mask. This proves (6) even if $P$ contains additional points. Apply Jensen to $\phi$ with the upper bound on the mean. Write $\Phi(p,y)$ for the resulting lower factor. For a rounded-up argument the code takes the larger of lower bounds on $e^{-t}$ and $(1-e^{-t})/t$, using the first at zero.

For a given mark triangle containing $x$, integrate only first points $p\in B$ and $y$ guaranteed to link to $p$ and guaranteed to miss $x$. The factor for the $Y$ list is bounded below by

$$
 Y_y(x)=f_F^-(\{y\})+T(y,U_x,F),
$$

where $U_x$ consists of points missing $x$. The first term uses upper areas. In (5) the baseline area uses the reverse direction 4 from $x$ and the moment term uses whole triangles certified to miss $x$.

For a direct link $p$ to $x$ take

$$
 P_p(y,x)=D^-(\{p\})+d_0\sum_{j=1}^5\mu^j/(j+1)!,
 \qquad d_0\le e^{-2\mu}.
$$

Otherwise let $C_0$ be the union of triangles in $S_+$ guaranteed missed by $p$, reached by $y$, and reaching $x$, of area $a$. Extra points of $P$ leave a subset of area $a'\le a$ still available. The conditional chance of a relay is at least $1-e^{-\mu a'}\ge (1-e^{-\mu a})a'/a$ by concavity. Integrate $a'/a$ as an average of indicators that each candidate $s$ is missed by all extra points. This gives

$$
 P_p(y,x)=(1-e^{-\mu a})
 \left[D^-(\{p\})+\frac1a\int_{C_0} T(p,U_s,\{-1,1\})\,d\nu(s)\right],
$$

with value zero for $a=0$. Here $U_s$ is the region of points missing $s$, again using direction 4 for its area. This lower bound counts a direct link or the side relay, with no addition for overlap of the two events.

Thus `gain` bounds from below the field

$$
 g_x(p)=\mu^2\!\int_{\text{guaranteed }p\leftrightarrow y,\ y\text{ misses }x}
       P_p(y,x)\,Y_y(x)\,\Phi(p,y)\,d\nu(y). \tag{7}
$$

In the comparison with (3) **divide numerator and denominator by $\mu$**. Indeed the two first slots and the selection density supplied $\mu^3$. The numerator after this division is at least $\int_B g_x(p)\,d\nu(p)$. This calculation uses only independent residual Poisson lists after their respective voids have been charged. It does not multiply two marginal probabilities of a shared void.

### 3.5. Upper normalizer for every incoming set

Let $f=|F|$ and use (1) in the orientation of $F$. For $f=2$ the stored field uses directions $\{-1,0\}$, so reflect its singleton bound when doing the positive-turn calculation. Put

$$
 H=e^\mu\left[2^{-f}(1-e^{-\mu})+\min w\right].
$$

For the whole cell (1) holds for every $p$, hence $H$ bounds $\int_{Y\ne\varnothing}f_F(Y)dM(Y)$ from above. This also bounds the integral with any hit requirement. For a singleton $P=\{p\}$ the contribution to $\mathcal D_B/\mu$ is at most the integral over $B$ of

$$
 C(p)=D^+(\{p\})\min\left\{H,\
 e^\mu\left[2^{-f}(1-e^{-\mu a_0^+(p)})+w_1(p)\right]\right\}.
$$

Use upper bounds on this product on the finer singleton triangles, and then their maximum in each triangle at resolution $r$ used by `bridge`. All bracketed quantities in the implementation are checked positive.

To bracket $B$, sort the triangles in the predecessor in a fixed order. Let $z$ be its last occupied triangle. A lower set $L_z$ consists of triangles guaranteed reached by $z$. The upper set $U_z$ is the union of the triangles possibly reached by any triangle up to and including $z$. Thus $L_z\subseteq B\subseteq U_z$. This works also for a single-point predecessor. Include a separate row with both sets the whole cell for the seed.

For two specified parent points $p,q$ form $D_2^+(p,q)$ using in each failed direction the largest of the two lower area bounds and the area of the union of the two guaranteed masks. This upper-bounds $D$ for any configuration containing the pair. With $u_z=\nu(U_z^c)$ an upper bound for the part with at least two points is

$$
 M_z=\frac H\mu\left[
 (e^\mu-1-\mu)\int D_2^+\,d\nu^2
 -\mu^2\sum_{j=0}^5\frac{(\mu u_z)^j}{(j+2)!}
    \int_{(U_z^c)^2} D_2^+\,d\nu^2
 \right]. \tag{8}
$$

Indeed take the first two points in each list. The first term integrates the upper bound over all lists of size at least two. The second removes that **same** bound on a subset of lists necessarily missing $B$. Only up to five additional points are removed. The code finds the first row where each triangle enters $U_z$ and groups pairs by the earlier of their two entry rows. This computes the two sums of the same $D_2^+$.

For each mark triangle a proposed density $l\ge0$ passes if every row satisfies

$$
 \int_{L_z}[g_x-lC]_+\,d\nu-\int_{U_z}[lC-g_x]_+\,d\nu
 \ \ge\ l M_z . \tag{9}
$$

The left side is a lower bound on $\int_B(g_x-lC)d\nu$. Together with (7) and (8) this proves the required subdensity inequality. `rates` finds candidate integers by bisection and checks (9) again on the actual chosen integers. Only the last successful test is needed. Neither optimality of the density nor a mesh approximation to the unknown $B$ is assumed.

### 3.6. The new root and its children

Let $m_X$ be the common density $\rho$ for the positive turn. Its forward directions in our original frame are $0,1,2$. The root itself is tested for **all seven nonempty subsets** by checking

$$
 2^{|J|}\int m_X(x)\exp(-\mu\textstyle\sum_{j\in J}a_j^-(x))\,d\nu(x)
 < \int m_X\,d\nu.
$$

The negative turn follows by reflection of the whole rule. Now consider a successful ordinary child of this root. Turn its edge to direction zero, rotating the density with it. For each of the three headings and every failure subset of its other two possible directions, write

$$
 l(x)=m_X(x)D^-(\{x\})\!\prod_{s\ {\rm remaining}} t_s(x),\qquad
 u(x)=m_X(x)D^+(\{x\}).
$$

Here $t_s$ is the general outward lower probability from Section 6. A missing side contributes one and may conservatively be replaced by its lower probability. The root is a single point. The unnormalized density relevant to this child lies between $l$ and $u$. For every shape, including the reflected density cases, the code checks

$$
 \int \big[u\,w_+-l\,(-w)_+\big]\,d\nu<0 .
$$

There is no relay with this root as $P$. For the cut probability to a fixed query point in the child, let $R^-$ be the guaranteed region in the root cell. Lower-bound the hit mass by $\int_{R^-} l$ and upper-bound the miss mass by $\int u-\int_{R^-}u$. The ratio of the lower hit mass to its sum with the upper miss mass is a lower probability. Its pointwise minimum over all root cases, also reflected, is `cap`. It is incorporated in every incoming update. The outward messages used to produce this cap involve only ordinary descendants because any further retained point starts a separate tree.

### 3.7. Improvement in the ordinary signed test

A change is possible only for $i=0$, $E=\{-1,1\}$. It never increases the probability of joint failure. We use it only for an adjacent pair $J=\{-1,0\}$ or its reflection, and for the triple.

For the pair, a full failure has probability at least the integral for $f_J e^{-\mu}$ plus the extra from $Y$ containing exactly one point. Indeed if the other turn is fresh the missing factor is at least $e^{-\mu}$, and if absent its factor is one. The chance of retaining the turn in $J$ on full failure is at least $c$. With $N,Z$ from (2), the new signed numerator is at most

$$
 (1-c e^{-\mu})N-c\int DG\,b(P)\,dM(P),
$$

where

$$
 b(P)=e^{-\mu}\left[\frac{1-e^{-\mu\nu A_0(P)}}4+
 \mu\int_{A_0(P)} f_J(\{y\})(e^{-\mu a_{+1}(y)}-e^{-\mu})\,d\nu(y)\right].
$$

For the triple the new numerator is at most $(1-2c)N-c\int DG\,b(P)dM(P)$ with $b(P)=(1-e^{-\mu\nu A_0(P)})/4$, since a retained success on either turn helps.

In both cases $b(P)$ dominates each singleton value. `discount` uses guaranteed hits, upper singleton areas in the negative exponentials where a lower exponential is needed, and a downward difference of exponentials. It returns $R(x)\le c b(\{x\})$ on the parent triangles. For just these two tests replace $w(x),w_1(x)$ by $w(x)-R(x),w_1(x)-R(x)$, using the coarse value of $R$ on its subtriangles. The inequalities in (1) then hold for the adjusted quantity $W_J(A_0(P))-c b(P)$, including the singleton bound whenever $A_0(P)=A_0(\{x\})$. We only apply the first inequality with $x\in P$ in this step. The check for all other histories and the bounds used to construct the relay use the original scores.

To see why this suffices, write $V=c\int DG\,b\,dM\ge0$. The new signed numerator is at most $\alpha N-V\le\alpha(N-V)$ for the indicated $0<\alpha\le1$. The verifier proves a strictly negative upper bound for $N-V$. It does not assume a sign for $N$.

## 4. From the continuum to triangle labels

The next two sections prove (1). The resolution of the cell $Y$ is $n=480$. It has $N_y=6n^2$ equal-area triangles and raw scale $M=6n$. Section 8 proves the geometric bounds used here. From now on $k$ denotes $|J|$ except where the code explicitly uses a mesh index.

### 4.1. Range, covariance and mean error

Condition on a count and the ordered triangle labels of the points in $Y$. Each point is still uniform in its triangle and the locations are independent. For direction $j$, divide the target in its rotated frame into eight equal horizontal bands. Let $\ell_{jr}(y)$ be a lower bound for the **mean** area reached in band $r$ by a point in triangle $y$, in units of whole-cell area. Set $L_j(y)=\sum_r\ell_{jr}(y)$. On nonempty lists define

$$
 a'_j=\max_i L_j(y_i),\qquad b'_j=\sum_r\max_i\ell_{jr}(y_i).
$$

We have $0\le a'_j\le b'_j\le1$. In each direction and band select a label attaining the maximum, breaking ties by position in the list. Let $V$ be the sum of the actual areas covered in each such band by its chosen point. This selection uses only labels. Thus $f_J(Y)\le e^{-\mu V}$ and $\mathbb E(V\mid\text{labels})\ge\sum_j b'_j$. The following error bounds account for both the exponential and the correlation with hitting $A$.

In spacing units write $t$ for the target height multiplied by $\sqrt3$, so $-1\le t\le1$. The right arc of a disk at center $(x_0,y_0)$ has horizontal coordinate $x_0+\sqrt{d^{-2}-(t/\sqrt3-y_0)^2}$. Clipping a width to a horizontal section cannot enlarge a difference. In the four ranges $(i-1)/4\le |t|\le i/4$ the gradient norm in the center is at most

$$
 C_i=\sqrt{75/(75-(4+i)^2)},\qquad 1\le i\le4 .
$$

This uses $1/d\ge5/4$ and $|y_0|\le1/\sqrt3$. The sum of the four bounds is less than $4\sqrt3$, as seen by rounding them up to $12248,13868,16985,26112$ ten-thousandths. Normalized area integrates width against $(2/3)\,dt$. Thus the integrated gradient bound is less than $4/\sqrt3$ per direction, even if the selected point varies by band. A label has diameter $2\sqrt3/M$. This gives conditional range at most $8k/M$ for $V$.

For variance take two conditionally independent copies of all the points. The mean squared displacement of a uniform point about its centroid is $1/M^2$. Indeed the three centered vertices sum to zero and have radius $2/M$, and the uniform barycentric coordinates have second moments $1/6$ on the diagonal and $1/12$ off it by integration on the unit simplex. The root mean square distance between the copies is thus $\sqrt2/M$. Apply the triangle inequality in $L^2$ to the integral of the width differences and then use half the mean squared difference of independent copies. This gives

$$
 \operatorname{Var}(V\mid\text{labels})\le 16k^2/(3M^2).
$$

By Taylor expansion about the conditional mean, the linear term averages to zero. Since $8\mu k/M\le1/100$ and $e^{1/100}\le100/99$, the conditional exponential mean is at most

$$
 e^{-\mu\sum_j b'_j}
 \left(1+\frac{100}{99}\frac{\mu^2}2\frac{16k^2}{3M^2}\right)
 \le e^{-\mu\sum_j(b'_j-\epsilon)},\qquad
 \epsilon=\lceil 10Q/M^2\rceil/Q .
$$

The second step uses $(100/99)(8/3)\mu k<10$.

Let $I$ be the indicator of hitting $A$. Its conditional standard deviation is at most $1/2$. The Lipschitz constant $\mu$ of the exponential on nonnegative inputs gives an absolute covariance bound $2\mu k/(\sqrt3 M)$ for $I,e^{-\mu V}$. This covariance vanishes unless at least one sampled label meets both $A$ and its complement in positive area. In raw coordinates (Section 8), $A$ is the part to the left of the maximum of the right arcs, within the hexagon. This maximum is $3/2$-Lipschitz in raw height. In a cut triangle the horizontal centroid distance from that graph at its own height is at most $11/2$, by bounding $|\Delta X|+(3/2)|\Delta Y|$ at the vertices. At each of at most $2M/3+1$ centroid heights, each of the two orientations has horizontal spacing 6. An interval of length 11 contains at most two of each orientation. The cut fraction is therefore at most $16/M+24/M^2$. Multiply the covariance bound by $\mu$ times this fraction, an upper bound on the probability of any cut label, to obtain the unconditional additive error

$$
 \frac{2\mu^2 k}{\sqrt3 M^2}(16+24/M)\le 24k/M^2 .
$$

There is no covariance for the whole cell. The program charges the same error there as well.

### 4.2. Keeping some of the gain from different bands

Use upper marks $f_j(y)\ge e^{-\mu(L_j(y)-\epsilon)}$ from `strip_gain` and the exponential table. Positivity of $L_j-\epsilon$ and the range of the rounded marks are checked. We may replace the conditional exponential by the product of the directional minimum marks, paying the covariance cost. We can deduct an explicit part of the excess. On a nonempty list, that product exceeds the conditional exponential bound above by at least

$$
 \mu e^{-k\mu}\sum_{j\in J}(b'_j-a'_j)
 \prod_{s\in J} e^{\mu(2-a'_s-b'_s)/2}. \tag{10}
$$

Indeed take the difference of the exponentials at the two sums, drop the common factor $e^{k\mu\epsilon}\ge1$, and use $2\sinh(t/2)\ge t$ at their nonnegative exponent difference $t$. To use (10) with the hit indicator it suffices to require a particular point, chosen from the labels alone, to hit $A$.

For each $s$ use nested cuts of labels $L_s\le(i+1)/28$ for $0\le i<28$. On a list lying entirely in a cut, $a'_s$ is bounded above by its rounded-up threshold and $b'_s$ by the sum of the largest band marks in that cut. Use these two bounds in the factor of (10). Starting at one, pass from the largest cut to the smallest and keep the maximum of the previous value and each lower estimate. Empty cuts add nothing. The increases, multiplied by the corresponding all-in-cut indicators, give a lower bound on the factor minus one.

For each $b'_j-a'_j$ keep the baseline one and the sum of the individual excesses. In the adjacent-pair case also keep a bound on their product. If $e_i$ denotes the cumulative excess on cut $i$, then on the simultaneous cut of both directions their product is at least $e_i^2$. The cut bounds are identical by rotation. The `common` calculation uses the larger of the two label indices for the simultaneous cut, and differences of the downward-rounded squares. The individual excesses and this product are distinct terms in $(1+u)(1+v)$.

For clarity, the finite sums computing each weighted gain work as follows.

1. Order labels by raw abscissa minus the floored arc reach at center height and split the order into eight consecutive classes. Choose the first slot in the smallest class present. This choice is made in the common incoming frame. For the direction-$j$ calculation the rotated permutation of the class labels represents the same choice.
2. For a specified cut and a candidate label $y$ in it, let $p$ be the mass within the cut of classes at least as large as its class, $q$ the mass of strictly larger classes. In a list of size $r+1$ where $y$ is in slot $t+1$, the $t$ preceding slots must pass the strict condition. All later slots must pass the weak one. Leaving out the Poisson constant, the coefficient for counts two through six is

$$
 T(p,q)=\sum_{r=1}^5\frac{\mu^{r+1}}{(r+1)!}\sum_{t=0}^r p^{r-t}q^t.
$$

3. For any nonnegative integer mark $v$ with level spacing $64/Q$, let $p_l,q_l$ impose the extra restriction $v<l$ on the other labels. The gain of the maximum over the chosen mark, in level units and integrated over the other slots, is

$$
 \sum_{l=v(y)+1}^{\max v}\big[T(p,q)-T(p_l,q_l)\big].
$$

For a lower estimate round the chosen mark up and the other marks down. For an upper estimate reverse both directions. Evaluate the two polynomials with opposite outward rounding. The inner power sum satisfies $H_0=1,\ H_r=pH_{r-1}+q^r$, which uses only nonnegative coefficients.
4. Sum lower gains for the eight bands and subtract an upper gain for the total mark. The chosen point's initial marks cancel. Clipping the difference at zero is valid because the sum of separate maxima dominates the maximum of the sum on every list. The arrays of cumulative counts in `pair` perform these sums by class, cut and level, with nonnegative cut weights.

All unused counts give nonnegative contributions to (10). Integrating the resulting lower field over $A$ inserts the probability that the chosen point hits $A$, since its position is uniform in its label. The program multiplies the field by $\mu e^{-(k+1)\mu}$, combining (10) with the Poisson constant. It deducts this amount once from the upper score in the next section.

## 5. Computing the two bounds on $W_J$

### 5.1. Threshold distributions

`W` first rounds the upper directional marks up to multiples of $1/(BH)$. Now consider independent rounding to the two adjacent multiples of $1/B$, with probabilities that preserve this rounded-up mean. These probabilities are multiples of $1/H$. The verifier sums the distributions by integer histograms. There are no random draws.

The rounding can reduce the expectation of a directional minimum. Among values achieving the unrounded minimum, fix one. Only competitors in its own base bin can beat it strictly after rounding. For one such pair with fractional parts $u\le v$, the expected positive difference against the chosen minimum is $u(1-v)/B\le1/(4B)$. Sum over pairs. Different directions round independently and all marks are in $[0,1]$, so losses in a product of expected minima are bounded by the sum of the individual losses. We can charge all pairs even with the hit indicator present. If the base-bin masses are $p_l$, the mean number of pairs in a common bin is $\mu^2\sum_l p_l^2/2$, by the Poisson second factorial moment. Thus a sufficient additive error is

$$
 \mathcal E=24k/M^2+\sum_{j\in J}\frac{\mu^2}{8B}\sum_l p_{jl}^2 .
$$

A product of grid minima equals the fraction of threshold vectors in $\{1/B,\ldots,1\}^k$ passed by every point. For one vector let $H_y$ be the probability of passing it at position $y$, $s=\int H_y\,d\nu$ and $u=\int_A H_y\,d\nu$. The lists passing everywhere and hitting $A$ have probability

$$
 e^{-\mu(1-s)}-e^{-\mu(1-s+u)} .
$$

This follows by splitting the Poisson process into failing and passing points and excluding lists with no passing point in $A$. The expression is concave in $u$. A tangent at any reference $u_0$ has intercept $e^{-\mu(1-s)}-g-\mu g u_0$ and slope $\mu g$, with $g=e^{-\mu(1-s+u_0)}$.

Average the intercepts to give $C$ and the fields $\mu g H_y$ to give a score. Subtract the certified field from Section 4.2 from this score and call the result $S(y)$. Writing $t=\nu A$, we have

$$
 W_J(A)\le C+\mathcal E+\int_A S\,d\nu-2^{-k}(1-e^{-\mu t}). \tag{11}
$$

Reverse cumulative sums in the threshold histogram give $s$ and $u_0$. The reference uses a prefix of a fixed ordering of labels with fraction close to the midpoint of the current area interval. It may be any set, since the tangent inequality holds everywhere. `extend` adds the newly included labels to the preceding reference histogram. A forward cumulative sum of $g$ over threshold indices and a sum over the $2^k$ possible rounding outcomes give the unconstrained score.

### 5.2. The unknown region

For a parent point $x$, let $R_x^-$ be any guaranteed part of $A_0(\{x\})$. For each scalar $v$,

$$
 \int_A S\,d\nu\le vt+\int (S-v)_+\,d\nu-\int_{R_x^-}(v-S)_+\,d\nu .
$$

The last term is the cost of including the mandatory region. The same inequality holds for the upper score used in the code. The remaining function of $t$ is convex, so take the larger value at the two endpoints of each area interval, intersected with $t\ge a_0^-(x)$, with endpoints rounded outwards. The program tries several quantiles as $v$, takes the least upper bound among the values tried on each interval, and then takes the maximum over feasible intervals. This gives $w(x)$. The last interval includes $t=1$ for every $x$. Its upper values are checked negative.

For a single parent point we also have $t\le a_0^+(x)$ and an outer region $R_x^+\supseteq A_0(\{x\})$. We may then use

$$
 \int_A S\,d\nu\le vt+\int_{R_x^+}(S-v)_+\,d\nu-\int_{R_x^-}(v-S)_+\,d\nu .
$$

Here $v$ is chosen near $\mu 2^{-k}e^{-\mu t_{\rm mid}}$. Use both endpoints of each intersected interval on the finer singleton mesh. On each interval take the smaller of this result and the general bound for that interval at the containing parent triangle. Taking the maximum over intervals gives $w_1$. These bounds depend on the reached set, so this calculation applies whenever the reached set is exactly that of the one point. Section 7.5 uses this observation also with several points present.

| Fresh subset in the incoming frame | $B$ | $H$ | Intervals | Mandatory region in general bound |
|---|---:|---:|---:|---|
| One direction | 400 | 256 | 23 | Empty |
| Adjacent pair | 960 | 128 | 48 | Guaranteed triangles |
| Separated pair | 140 | 128 | 10 | Empty |
| Triple | 68 | 64 | 19 | Guaranteed triangles |

The two adjacent pairs are reflections and so are the two tilted singletons. The general singleton calculation depends on the area only, hence applies in every orientation. For $w_1$ it uses both a straight and a tilted score, rotating the whole field together with its allowed choice of ordering and reference. This gives five orientation tests. The argument by reflection is on the continuous model and includes both reflected new-root laws and all incoming headings. No equality of rounded fields on reflected inputs is needed.

## 6. Conditional connection probabilities on a cut edge

For a singleton query point we need a lower bound $h$ for a connection from its predecessor and $t$ for a connection to a successful side neighbor. Use the frame with the queried cell on the right and the cell beyond the cut on the left. An outward cut is turned back by $180^\circ$ after this calculation. A subscript on a field denotes rotation to that heading. Integration on the left is against $dM$ before normalization. The far endpoint is nonempty and has weight $C(T)d_L(T)$, where $L$ denotes its failed directions and $C$ is the product of the other success factors. In particular $0\le C\le1$, $C$ is increasing on nonempty configurations, and a known lower bound on $C(\{y\})$ is denoted by $g(y)$. The case of a non-Poisson root has already been separated.

Write $R$ for the region in the far cell connecting to the query point, $a=\nu R$. Odds are hit mass divided by miss mass. A lower bound $\kappa$ on the odds gives lower probability $\kappa/(1+\kappa)$ even if the miss mass is zero. The aim is to bound the **unnormalized** hit mass below by $\kappa$ times the miss mass. A formula involving $a$ uses a lower bound on $a$ unless an upper bound is needed explicitly.

### 6.1. Starting bounds

Fix a nonempty list outside $R$. On inserting points of $R$, $C$ cannot decrease. The ratio of new to old failure weight is at least

$$
 r=\exp\left[-\mu\left(|L|-\min_y\sum_{j\in L}a_j(y)\right)\right].
$$

Indeed there was already at least this much singleton coverage in the sum of the failed directions. For a single insertion $y$ the ratio is also at least $d_L(\{y\})$ by subadditivity of newly covered area. Either estimate holds also when $L$ is a superset of the actual failures. If $s(y)$ is a lower singleton failure weight, the odds are therefore at least

$$
 r(e^{\mu a}-1)+\mu\int_R(s(y)-r)_+\,d\nu(y).
$$

A common lower estimate of $r$ works in both places. For one added point the two terms together use the maximum of $r$ and $s(y)$. Use the minimum for $L=\{-1,1\},\{1,2\},\{-1,-2\}$ for $h$. For $t$ use the three outward directions together and drop the integral. These estimates hold on trees of every finite depth.

### 6.2. An update allowing arbitrary depth

Take $D_0\le e^{-\mu |L|}$ and let $u(y)$ upper-bound $d_L(\{y\})$. Use $D_0$ consistently in baseline terms and corrections. First consider a nonempty list entirely in $R$. A lower bound on its integrated hit mass is

$$
 H=\mu\int_R g s\,d\nu+D_0\max(H_{\rm av},H_{\rm mx}).
$$

The last two quantities concern sizes at least two. For the first, lower-bound $C$ by the average of its point marks and put $z=\mu a$,

$$
 H_{\rm av}=\mu\int_R g\,d\nu\left(z/2+z^2/6+z^3/24+z^4/120\right).
$$

For the second, use their maximum. Take increasing levels $l_i$ spanning the minimum and maximum of $g$ and put $m_i=\nu(R\cap\{g\ge l_i\})$. Then

$$
 H_{\rm mx}=l_0(e^z-1-z)+
 \sum_{i\ge1}(l_i-l_{i-1})
      [e^z-e^{z-\mu m_i}-\mu m_i].
$$

The bracket is the mass of lists of size at least two containing a point at or above the given level. It increases in $a$ and $m_i$ for $0\le m_i\le a$. Use guaranteed areas, capping the lower $m_i$ by the lower $a$. `interior` uses either 6 or 16 intervals.

Now fix the **nonempty exterior** $T\subset R^c$. Write $x=d_L(T)$. Let $v(y)$ bound from below the ratio of new to old weight $d_L$ on insertion of one point $y$. Inserting nonempty interior lists gives hit mass at least $C(T)A(x)$, where

$$
 A(x)=L_0+\mu\int_R(xv(y)-D_0)_+\,d\nu(y),
 \qquad L_0=D_0(e^{\mu a}-1).
$$

The ratio $A(x)/x$ is nonincreasing. Split it into the size-at-least-two term proportional to $1/x$ and the singleton integral of $\max(D_0/x,v)$. Thus the exterior deficit at trial odds $\kappa$ is bounded above by the nonnegative nondecreasing function

$$
 \psi(x)=[\kappa x-A(x)]_+,\qquad x\le\min_{p\in T}u(p).
$$

For increasing edges $u_0<\min u$ through $u_K=\max u$ (with $K$ bins), upper-bound the mass in bins $i$ and higher by bounding

$$
 e^{\mu\nu(R^c\cap\{u>u_{i-1}\})}-1.
$$

Subtract the guaranteed integral of the **same** indicator from its full integral. Make the resulting upper tails $e_i$ nonincreasing by taking suffix maxima and append zero. Put $w_i=e_i-e_{i+1}$. By summation by parts, $\sum_i w_i\psi(u_i)$ bounds the deficit integral, even though individual bin weights need not upper-bound their exact masses. The positive terms form a suffix because $A(x)/x$ is nonincreasing. It suffices to have for every suffix starting at $j$

$$
 \kappa\sum_{i\ge j}w_i u_i \le H+\sum_{i\ge j}w_i A(u_i). \tag{12}
$$

Use upper denominators and lower numerators in all these ratios and take their minimum, capped at 64. A zero denominator may conservatively be raised to one unit. The monotonicity is used on the exact functions before directed rounding. `prepare` uses 24 bins for a nonempty failure list and one otherwise.

### 6.3. Compulsory overlap for one insertion

For a point $p$ already present, define $I_j(p)$ as the normalized area in the failed neighbor covered by both $p$ and the inserted point $y$. For fixed $y$, $\sqrt{I_j(p)}$ is concave in $p$. The convex combination of the two intersection regions lies inside the region at the interpolated center, by convexity of the hexagon and disks. The square root of area satisfies the planar Brunn–Minkowski inequality.

For completeness, take convex regions of positive areas $a_1,a_2$ with vertical section lengths $l_1,l_2$. Match their horizontal positions at equal cumulative area fractions $t\in(0,1)$. Their coordinate derivatives are $a_i/l_i$ at those positions. In the combination with weights $\alpha_i\ge0$ summing to one, the section length at the weighted position is at least $\sum\alpha_i l_i$. Integrating against $\sum\alpha_i a_i/l_i$ gives area at least $(\sum\alpha_i\sqrt{a_i})^2$ by Cauchy–Schwarz. This proves the needed inequality by restricting first to interior fractions and passing to the endpoints. The intersections here have positive area since the midpoint of the common edge is within distance $\sqrt{13/12}<1/d$ in spacing units of every possible center. A small neighborhood on the target side works as well.

At each of the six possible vertices $p_i$ compute lower bounds $r_{ij}$ on $\sqrt{I_j(p_i)}$ using guaranteed hits for the vertex and the whole triangle of $y$. For nonnegative weights $b_j$, concavity followed by Cauchy–Schwarz gives

$$
 \sum_j I_j(p)\ge
 \frac{(\min_i\sum_j b_j r_{ij})^2}{\sum_j b_j^2}.
$$

Also sum the squared column minima. `improve_single` takes the best of these bounds, using equal weights and, for two directions, ratios $j:(8-j)$ with $1\le j\le7$. Subtract this overlap lower bound from the upper sum of areas for $y$ before taking the lower negative exponential for $v(y)$. This strengthening is used only with a nonempty exterior.

### 6.4. More insertions with a distinguished point

`strengthen` uses another estimate for the incoming cases $L=\{-1\},\{1\},\{-1,1\}$. Here (12) is used with $A=L_0$ and 40 bins, with the following improvements. For a distinguished point $p$ form $B_1,D_1$ in (4) with extra points in $R$ and $d_0=D_0$. Put

$$
 V_j=\frac{B_1^j}{j! D_1^{j-1}},\qquad
 V_{\rm in}=\sum_{j=1}^6 V_j/(j+1),\qquad
 V_{\rm out}=\sum_{j=1}^6 V_j.
$$

All these bounds are uniform on pairs of coarse triangles of $p$ and the query. For $B_1$ integrate over guaranteed interior labels and use the count of common missed target triangles separately for each failed direction. Use the largest $u$ in the coarse triangle minus $D_0$ for $D_1$, raising it if necessary. Add $\mu\int_R g(p)V_{\rm in}(p)\,d\nu(p)$ to $H$. This uses (4) on the excess over $D_0$ for lists of size at least two. The first point is distinguished and $1/(j+1)$ corrects the factorial. The original part for those sizes used only the baseline $D_0$.

For an exterior $T$ containing $p$, any inserted list $U$ adds no more area to $T$ than it adds to $\{p\}$. Thus

$$
 \frac{d_L(T\cup U)}{d_L(T)}\ge\frac{d_L(\{p\}\cup U)}{d_L(\{p\})}.
$$

Distinguish $p$ only when its upper mark is strictly smaller than every other exterior mark. Put $z=[\kappa u(p)-L_0]_+$ and $B=V_{\rm out}(p)$. For $T=\{p\}$ the deficit is at most $C(T)(\kappa d_L(\{p\})-L_0-B)$, hence at most

$$
 z-\min(z,B)-g(p)(B-z)_+ .
$$

For larger $T$ the ratio comparison bounds the deficit by the singleton expression before taking positive parts, with factor $C(T)d_L(T)/d_L(\{p\})\in[0,1]$ in place of the singleton success factor. Thus $z-\min(z,B)$ suffices. The baseline suffix estimate used $z$.

Count $p$ only on a certified exterior triangle. Allow all other points in certified exterior triangles whose minimum $u$ exceeds the maximum $u$ of its triangle. If their allowed area is $a'$, the total correction is at least the integral against $\mu\,d\nu(p)$ of

$$
 e^{\mu a'}\min(z,B)+g(p)(B-z)_+. \tag{13}
$$

The strict order makes the distinguished point unique. The sum over all slots cancels the distinguished-point factorial. The second term applies only to the singleton. The expression increases in $z$ since the first coefficient is at least one and $g\le1$, and also increases in $B$. For this estimate define $L_0$ to be the downward-rounded baseline actually used in the suffixes. Replacing the exact baseline by this smaller number is valid for both the singleton and the larger exterior lists. Use a lower bound on $z$ from the minimum $u$, the maximum of this same rounded $L_0$ and the previously established odds. This correction is therefore valid for any trial at least as large as those odds. Add it to the right side of (12) for **every** suffix, and keep the old bound if the new minimum does not improve it. The code takes two such steps. Using the lower exponential clipped up to one in (13) preserves its direction.

### 6.5. Which cuts occur

For an incoming cut use each possible incoming heading at the far endpoint and each possible subset of failures among the two remaining forward directions. Use as $g$ the old incoming lower field rotated to that heading times the old outward lower fields for each remaining side. At a seed the incoming factor would be one. For an outward cut on the left, the endpoint's possible forward directions are $2,3,4$. There is no incoming factor after cutting. Take products of the outward fields of the remaining children and rotate the result back to the original frame. Unknown absent directions can always be assigned their lower success fields because a factor of one dominates them.

Take the minimum over the cases and retain the better of the old and new lower bound. First take seven outward updates, then compute the cap for new roots. Take the minimum of the starting incoming bound and this cap, and cap each incoming update as well. Seven incoming updates are used. Each step preserves validity on all finite trees. None assumes convergence of an iteration. The finer estimates in Section 6.4 are turned on for the last four incoming steps.

### 6.6. A final outward estimate using queue order

Every successful test enters the queue one level deeper, including a retained mark. At the time $Y$ is popped, any ordinary sibling is either still waiting or has children that have not been expanded. In the latter case the sibling has its own failure and success constraints. On the far side of a successful edge to its child the list is a fresh Poisson list conditioned to be nonempty. The exact probability of linking it to a given point $p$ is

$$
 t_s^{\rm fresh}(p)=\frac{1-e^{-\mu a_s(p)}}{1-e^{-\mu}}.
$$

If a sibling has no children, the empty list of success factors is allowed. Use the lower fresh fields to make an outward update for the side factors at $P$ only. This update is never propagated into the earlier part of the tree.

`fifo_bound` goes further for no failed directions and for the single failures $L=\{2\},\{4\}$ in the left endpoint frame. Enumerate every subset of the other possible directions as actual successes. Products of the fresh lower and upper bounds give $g^-\le C(\{p\})\le g^+$. Recompute the singleton part of $H$ with $g^-$, keeping the old lower bound for sizes at least two. The code first removes exactly the integer singleton term it used, so no rounded quantity is subtracted from a different approximation.

If $L$ is empty, the exterior miss mass is at most

$$
 M^+=e^{\mu(1-a)}-1-\mu(1-a)+\mu\int_{R^c}g^+\,d\nu.
$$

For each exterior the nonempty insertions alone contribute at least its miss weight times $e^{\mu a}-1$. The odds are thus at least $e^{\mu a}-1+H/M^+$, using an upper bound on $M^+$ raised to at least one rounding unit.

For a single failure use (12) with 16 bins. In the deficit one can keep the factor $C(T)$ multiplying $\psi(x)$ because it is nonnegative. If $B_i=R^c\cap\{u>u_{i-1}\}$ and $b_i=\nu B_i$, the weighted upper tail becomes

$$
 e^{\mu b_i}-1-\mu b_i+\mu\int_{B_i}g^+\,d\nu.
$$

This counts all larger exteriors at full weight but uses the actual upper success factor for singleton exteriors. Both formulas use monotonicity of $e^z-1-z$ and subtract the guaranteed interior sum of the identical upper field from its full sum. Minimize over subsets of actual successes, then maximize with the already valid lower field.

### 6.7. Upper factors for a fixed case

The last updates also retain a list of lower fields for the separate heading and failure cases. For each such case the probability of missing a singleton query has the following lower bound

$$
 \frac{\mu\int_{R^c}g(y)s(y)\,d\nu(y)}
 {(e^\mu-1)\int u(y)\,d\nu(y)}.
$$

For the numerator use singleton lists certified to miss. For the denominator drop success factors and upper-bound the failure weight on any nonempty list by the average of its upper singleton marks. The displayed integral uses the full $u$ and only certified misses in the numerator. Root and absent-side alternatives use a zero lower miss probability. The resulting lower and upper connection bounds remain valid throughout the integral in Section 7 because the heading, failure pattern and presence of an edge are fixed by the history.

## 7. Integrating the signed parent estimate

`test` uses either the original $w,w_1$ or the adjusted ones of Section 3.7. In this section $W$ denotes the corresponding signed quantity, so $W\le\min_{p\in P} w(p)$. The test accounts for a nonempty list by splitting it into bad points $B$ with $w\ge0$ and good points $T$ with $w<0$. Here $B$ is unrelated to the incoming region of Section 3. Write $g=(-w)_+$ and

$$
 q(x)=h_i(x)\prod_{s\in S_i\setminus E}t_s(x).
$$

Round the product down. It bounds $G(\{x\})$ from below and hence bounds $G(P)$ from below whenever $x\in P$. All lists use $dM$ and these good and bad restrictions have product measure. Let $D_0\le D_*$ be the chosen common lower bound for $D$.

### 7.1. Ordering and the bad part

Write $M_p=6m^2$ for the number of parent labels. Order any subset of labels with indices starting at zero, with a fixed ordering for ties. The mass supported in this subset with last occupied index $l$ is

$$
 e^{\mu l/M_p}(e^{\mu/M_p}-1)\ge (\mu/M_p)e^{\mu l/M_p}.
$$

Counts at earlier indices remain independent Poisson variables. Applied in increasing order of $g$ on good labels, this yields the lower bound `credit`, written $C$, on $\int_{T\ne\varnothing}\max_T g\,dM(T)$ over good lists.

Fix a nonempty bad list $B$. When $T$ is empty, the contribution is at most $G(B) w(x)D^+(x)$ for every $x\in B$, with $D^+$ the upper singleton value. For nonempty $T$ it is at most $-G(B)D_0\max_T g$ by monotonicity. Thus, after integrating over $T$, use $G(B)\min_{x\in B} r(x)$ with

$$
 r(x)=\lceil w(x)D^+(x)\rceil-b_0,\qquad b_0=\lfloor D_0 C\rfloor .
$$

Here the rounded units are $1/(250Q)$. For the positive part use $G\le1$. Sorting the positive residuals $0<r_1\le\cdots\le r_m$ with $r_0=0$, integration over levels gives the exact expression before exponential rounding

$$
 \sum_{j=1}^{m}(r_j-r_{j-1})(e^{\mu(m-j+1)/M_p}-1).
$$

A zero positive part anywhere makes the minimum zero. For negative residuals subtract the integral of $\max_{x\in B} q(x)(-r(x))_+$, using the lower last-index mass above, including zero marks in the ordering.

One improvement concerns the case $T$ empty. Order bad triangles by decreasing $r$ and let $x$ be the last occupied triangle. For failed direction $j$ put

$$
 z_j=\mu\left(\max_{p\in B}a_j^-(p)-a_j^-(x)\right),\qquad U=1-e^{-\sum_j z_j}.
$$

Then $D(B)\le D^+(x)(1-U)$ by the lower areas. Before multiplying by $G(B)$ we may use $r(x)-(r(x)+b_0)U$. For positive $r$ use $G\le1$ on $r(1-U)$ and $G\ge q(x)$ on $-b_0U$. For negative $r$ keep the previous rebate and use $q(x)$ on the extra deduction. In either case we can deduct at least

$$
 \big[r(x)_++q(x)(\min(0,r(x))+b_0)\big]\,U . \tag{14}
$$

Estimate the conditional mean of $1-e^{-z_j}$ at fixed $x$ by 64 equal levels of area. At a right endpoint $v$ the chance of an earlier occupied label with area mark at least $v$ is $1-e^{-\mu n_v/M_p}$ for $n_v$ such earlier labels. Multiply by the lower increment of $1-e^{-\mu(t-a_j^-(x))_+}$ across the interval. Sum to get a lower estimate $s_j$. For two directions use the larger of $s_1+l_1s_2$ and $s_2+l_2s_1$, where $l_j\le e^{-\mu(1-a_j^-(x))}$. This follows by expanding $1-e^{-z_1}e^{-z_2}$ in both orders, without assuming independence between directions. Use the last-index mass to integrate (14). It vanishes on a singleton.

### 7.2. Common misses in failed cells

We give the details of the additional negative terms for lists containing good points. For $P=B\cup T$ define

$$
 u(P)=\mu\sum_{j\in E}(1-\nu A_j(P)),\qquad D(P)=D_* e^{u(P)} .
$$

Each missing area is an integral over target locations that **all** the specified points miss. In the finite calculation use only pairs of triangles certified to miss. For fixed target triangle let $U$ be its missed set of good labels, $m_U=\nu U$ and $X=\mu m_U$. For a nonnegative mark $f$ on the good labels, put $b=\int_U f\,d\nu$. Averaging instead of maximizing gives

$$
 \mu^{-1}\int_{\varnothing\ne T\subset U}\max_T f\,dM(T)
 \ \ge\ b\left(1+X/2+X^2/6+X^3/24+\cdots\right)
$$

with any initial segment of this series. The constant term is the singleton. For sizes two through four also use the gain of the maximum over the average. At level $t>0$, let $p=\nu(U\cap\{f\ge t\})$ and $Y=\mu(m_U-p)$. At size $l$ the integrated excess for level indicators, divided by $\mu$, is $(X^l-Y^l-\mu p X^{l-1})/(\mu l!)$. For sizes two through four the sum is

$$
 pY\left(\frac12+\frac{X+Y}6+\frac{X^2+XY+Y^2}{24}\right).
$$

Integrate this nonnegative expression by 48 levels, with $p$ bounded below at the right endpoint and $Y$ bounded below at the left. For the latter, subtract the previously floored tail mass plus one rounding unit from the floored total mass of the **same** set and clip at zero. Use zero for the initial complement. `missed_tail` bounds the nonsingleton part only and can include zero marks within the good set.

**One bad point.** For $B=\{x\}$ use $f=g$. Integrate the preceding estimate including singletons over target triangles missed also by $x$, summing over $E$. Multiply by $\mu^2$, once from the definition of $u$ and once to undo the normalization. This gives $A'\le\int\max_T g\,u(B\cup T)\,dM(T)$. The program uses the level surplus for $|j|=1$. For any $t\in[0,1]$ the exponential tangent gives

$$
 \int\max_T g\, e^{u(B\cup T)}\,dM(T)
 \ \ge\ e^t[(1-t)C+A'].
$$

Use $t=A'/\max(C,A')$ rounded down. Retain the larger of this lower bound and $C$, and denote the excess over $C$ times $D_0$ rounded down by $s(x)$. The integrated bad singleton residual is now $r-s$. The decrease in its positive part is $\min(r_+,s)$ and the additional negative magnitude is at least $q(s-r_+)_+$. Both are integrated at mass $\mu\,d\nu(x)$ on bad points.

**Two or more bad points with good points.** The part beyond $D_0$ has so far been unused for these mixed lists. Weight them by $\max_T g$ times the average of $q$ on $B$, which is at most $G(B\cup T)\max_T g$. For one failed target triangle let $L_j$ be the above lower estimate for good points with $f=g$, still divided by $\mu$. For the bad points missing the same triangle put $b_B$ equal to their available area and $q_B$ equal to the integral of $q$ there. By symmetry of slots, the integral of their average mark on lists of size at least two is bounded below by

$$
 \mu q_B\left[\mu b_B/2+(\mu b_B)^2/6+(\mu b_B)^3/24+(\mu b_B)^4/120\right].
$$

Multiply by $\mu L_j$ **at that same target**, integrate and multiply by $\mu$ from the missing area. Sum over directions. This is `mixed`, a lower first moment of $u$ in the indicated weighted measure.

For any such nonnegative weight with total at most $T_0$ and first moment at least $B_1$, a lower bound for the weighted integral of $e^u-1$ is

$$
 \mathcal L(B_1,T_0)=\sum_{j=1}^6 \frac{B_1^j}{j!\,T_0^{j-1}}. \tag{15}
$$

Use zero for zero first moment. This is Jensen's inequality on the normalized weight for each power, followed by truncation of a positive series. Here take the full integral of $\max_T g$ times the mass of lists of at least two bad points, dropping their average $q\le1$. For a sorted list $f_1\le\cdots\le f_s$, $f_0=0$, `score_mass` uses

$$
 \sum_{l=1}^s (f_l-f_{l-1})
       [e^{\mu s/M_p}-e^{\mu(l-1)/M_p}].
$$

This integrates the maximum by levels. To keep only sizes at least two subtract $\mu(s-l+1)/M_p$ inside the bracket. The program always rounds this total weight up. Deduct $D_0\mathcal L$ for the mixed lists, separately from (14) which only changed the bad-only contribution.

### 7.3. Good points alone

Order by increasing $g$ and condition on the last occupied label $l$. Each factor in $G$ dominates its largest pointwise lower probability on the occupied labels. These maxima are increasing functions of the independent earlier counts. Their product has mean at least the product of their means. Indeed two increasing functions of one variable have nonnegative covariance by taking half the mean of the product of their differences on independent copies. Condition and induct on the number of variables, observing that the conditional means remain increasing. Products of nonnegative increasing functions are increasing, giving the result for several factors.

To lower-bound each mean begin with its value at $l$. Add the upward increments above that value over 64 levels, times the probability that some earlier occupied label reaches each right endpoint, just as in (14). Write $Q_l$ for the product of the resulting means rounded down. The basic lower bound on the magnitude of this negative part is

$$
 \frac{\mu}{M_p}\sum_l g_l\left[
 e^{\mu l/M_p}D_0 Q_l+(D_l^- -D_0)q_l\right].
$$

The second term uses just the singleton list. The `rank_score` calculation uses the same lower product $q_l$ before allowing any earlier labels.

For size at least two, the additional weight $D-D_0$ permits (15) again. Use the maximum of the rounded-down mark $gq$, which is bounded above by $G(T)\max_T g$. Compute its first moment of $u$ by the missed-set calculation in Section 7.2 for good labels alone, excluding singletons. Include the level surplus for $i=0$ and two failed sides. Take $T_0$ from `score_mass` with the singleton subtraction. Add $D_0\mathcal L$ to the lower magnitude. This accounts only for the part of the failure weight beyond the baseline on lists of size at least two.

### 7.4. Refining the singleton contribution and keeping the history fixed

On a coarse parent triangle the signed singleton bound before multiplication by $G$ is

$$
 U=wD^+\ \text{if }w\ge0,\qquad U=wD^-\ \text{otherwise}.
$$

Define $U_1$ the same way with $w_1$ and the finer singleton area bounds intersected with the coarse ones. The code checks the rounded-down difference $b=U-U_1$ is nonnegative. For one bad point, with the good list already integrated out, the upper coefficient $r-s$ can be reduced by $b$, since the no-good-list term has mass one. For any $G\in[q,1]$ the corresponding bound on $Gz$ is $\phi_q(z)=z_+-q(-z)_+$. The saving on reducing $z$ by $b$ is

$$
 \phi_q(z)-\phi_q(z-b)=a+q(b-a),\qquad a=\min(b,z_+).
$$

For a good singleton the extra saving is at least $qb$, the same formula with $a=0$. These replacements are made on singleton masses $\mu\,d\nu$ before rounding. In the bad rebate and good-only ranking, the lower mass contains the singleton term. More precisely the last-index decomposition uses $\mu/M_p$ for a singleton and at least $(\mu/M_p)(e^{\mu l/M_p}-1)$ for the remaining lists. For the good-only bound the conditional estimate before multiplying by the lower mass uses the maxima of the individual edge marks. The event of a singleton under that lower mass contributes exactly the product of the edge marks at $l$. One can see this by retaining exactly one point of the last triangle in the unnormalized sum and leaving the earlier Poisson counts unrestricted. Thus one may improve just that term before bounding the rest.

For the straight history with both flanks failed and the cases with just a failure at $+1$ or $-1$, use the profiles from Section 6.7. For a bad point take the adjusted coefficient $z=r-s-b$. For a good point take $z$ equal to $U_1$ rounded up. To check the rounding for a good point, its old contribution after the singleton saving was bounded using $q z_{\rm old}$ with $z_{\rm old}=U-\lfloor U-U_1\rfloor\ge U_1$. The refined bound satisfies

$$
 q' U_1=q U_1+(q'-q)U_1\le q z_{\rm old}+(q'-q)\lceil U_1\rceil .
$$

Thus the additional gain on the good coefficient may use $-\lceil U_1\rceil\ge0$ regardless of the fraction discarded in the earlier calculation.

For each fixed possible predecessor profile and any remaining side profile compute an improved lower probability $q'$ by maximizing each factor with its separate general lower bound before multiplying. A lower miss probability $m$ for the product is $m_1+(1-m_1)m_2$ for the two factors, taking a missing factor to be one. For each fine triangle the additional decrease in the upper integral is at least

$$
 (-z)_+(q'-q)+z_+ m .
$$

Sum the positive and negative coefficients on fine subtriangles before multiplying by the coarse probabilities. First integrate this gain for each fixed case. Only then take the minimum across cases. The actual cases cannot vary with the location being integrated. Seed and independent-root cases use the cap and zero lower miss, and the absent side has probabilities one and zero.

### 7.5. Multiple points with the reach of one point

There is a further deduction for the adjacent-pair test. Suppose $p\in P$ is distinguished by a strict comparison described in Section 8, and every other $q\in P$ satisfies both $A_0(\{q\})\subseteq A_0(\{p\})$ and $w(q)\ge w(p)$. Then the reached set is exactly the one-point set of $p$. The basic signed upper bound $\min_{q\in P} w(q)$ can be reduced by $w(p)-w_1(p)$. This also holds for Section 3.7's adjusted calculation because its adjustment depends only on that reached set. The deductions above on lists of size at least two all used the basic bound or a weaker one. We can therefore first separate the extra nonnegative gain $DG(w(p)-w_1(p))$ and apply all the preceding estimates to the basic bound.

For a given triangle of $p$ let $U_p$ be the set of coarse labels passing those two comparisons, with $a=\nu U_p$. Use a lower field $q_0$ for the success product. For two failed sides take $q_0=h$. For the single failed direction $-1$ and incoming heading $0$ or $-1$, take the smaller of $h_0t_1$ and $h_{-1}t_{-2}$. The first calculation uses the adjusted fields and the second the unadjusted fields. No deduction of this kind is taken in other histories.

Let $L(p,y)=\max(q_0(p),q_0^-(y))$, where $q_0^-$ denotes a minimum on the coarse label of $y$. Let $D_2^-(p,y)$ be the same coarse two-point lower bound used in (4) for the failed directions. A lower bound for the extra deduction is

$$
 \mu\int (w(p)-w_1(p))\left[
 \mu\int_{U_p}L(p,y)D_2^-(p,y)\,d\nu(y)
 +D_0(e^{\mu a}-1-\mu a)\,\overline{L}(p)\right]d\nu(p).
$$

Here $\overline{L}(p)$ is the mean over $U_p$, set to zero for an empty set. The first term accounts for exactly one other point. For two or more, use the first of the remaining points in their random order for the lower bound $L$. The strict comparison makes $p$ unique, so summing the possible slots for it cancels the corresponding factorial factor. The survival and weight estimates are uniform over the fine subtriangles of $p$. This is `dominance`.

Finally `test` compares the total upper charge with the total lower deductions, in integer units of $1/(250Q^2)$. Each of five orientation tests has three incoming headings and four failure subsets. For the adjacent and triple patterns the eligible history uses its own adjusted calculation, leaving the other eleven unchanged. All strict inequalities must pass, as must the seed and new-root tests. Since these bounds are uniform, their finite minimum and $Z\le e^\mu$ in (2) give the uniform strict probability improvement needed in Section 1.

## 8. Geometric enclosures

### 8.1. Coordinates and subdivisions

In spacing units the radius is $1/d$. At resolution $n$, write $M=6n$ and use physical coordinates $(X/M,Y/(M\sqrt3))$. The raw hexagon is

$$
 |Y|\le M,\qquad |X|\le w(Y)=\min(M/2,M-|Y|).
$$

Its raw area is $3M^2/2$. Divide each of its six equilateral sectors into $n^2$ equilateral triangles by parallel subdivisions of its sides. Boundaries have measure zero. In the rightmost sector the centroids are

$$
 (3(a+b)+2,\ 3(a-b)),\quad a,b\ge0,\ a+b<n
$$

for integers $a,b$, and the same points translated by $(2,0)$ for $a+b<n-1$. The rotation by one sector is $(X,Y)\mapsto((X-Y)/2,(3X+Y)/2)$. A forward field rolled by $j$ sectors evaluates the corresponding direction-$j$ mark. Vertices relative to a centroid are $(-2\sigma,0),(\sigma,3),(\sigma,-3)$, where $\sigma=1$ for $X\equiv2\bmod 3$ and $-1$ otherwise. The circumradius in raw length units is 2, with squared length measured as $X^2+Y^2/3$.

| Use | Resolution | Triangles |
|---|---:|---:|
| Current cell for (11) | 480 | 1,382,400 |
| Finer singleton parent | 240 | 345,600 |
| Ordinary parent and query | 80 | 38,400 |
| Coarse insertion targets for common misses | 60 | 21,600 |
| Coarse anchor, relay parent, relay current cell and side | 20 | 2,400 |
| Retained point | 10 | 600 |

On nested grids with refinement factor $a$, locate a fine centroid in the rightmost sector by taking the floors of $(X+Y)/(6a),(X-Y)/(6a)$ and the indicator that their fractional parts sum to more than one. The grid lines are where either coordinate or their sum is an integer. For floors $i,j$ the first orientation has zero-based index $(i+j)(i+j+1)/2+i$, and the second adds the number of first-orientation labels in the sector. `parents` checks the absence of boundary ties and the multiplicities. `mirror` matches reflected centroids by integer coordinates and checks them.

### 8.2. Masks for a pair of triangles

Take $M$ equal to six times the least common multiple of the two resolutions, and scale the vertex offsets by their respective integer scale factors. Rotate adjacent cells to place the target on the right. Let $D=M+X_t-X_s\ge0$ and $\Delta=Y_s-Y_t$ for the centroids, $R=M/d$ and $r(z)=\sqrt{R^2-z^2/3}$. The subscript $s$ denotes source and $t$ target. Form the convex polygon of differences of the triangle offsets, the convex hull of all nine vertex differences $(x,y)$. At each offset pair the distance test is exactly

$$
 D\le x+r(\Delta+y).
$$

The horizontal distance is nonnegative even at the cell edges. The vertical arguments in actual comparisons have magnitude at most $2M$ and the square root is real. For a guaranteed hit take the minimum, attained at a vertex by concavity. For a possible hit take the maximum. Since the expression increases in $x$, a maximum occurs on the boundary. Horizontal edges need only endpoints. On a nonhorizontal edge the slope of $x$ against $y$ is $s=0,\pm1$ because the polygon edges are parallel to edges of one of the two triangles. A stationary point occurs at $\Delta+y=3sR/2$ if that height lies on the segment. At an endpoint $(x_0,y_0)$ the formula for its stationary value is

$$
 x_0-s(\Delta+y_0)+(1+|s|)R .
$$

`chord_table` checks all vertex pairs with the indicated slopes, so includes the needed edges. Extra segments lie in the polygon. It suffices to floor each value since $D$ is integral. Square roots use integer square roots of the floored radicands. Clipped indices of the table outside the possible vertex separations are never used for actual pairs. Scale zero for the target gives a single point, needed in the containment check.

For a row of target labels of scale one, the two orientations have $X_t-Y_t\equiv2,4\pmod6$. For source scale $a$ and types $i,j=0,1$ the separation $D$ therefore has residue $2(j+1)-2a(i+1)-\Delta$. Round each allowed width down to its own residue. The first forbidden value in either class is the smaller of these two adjusted widths plus six. Thus the smaller width plus five gives the inner prefix. The larger width gives the outer prefix. `row_limits` uses these facts for `operator` and `singleton_setup`. Prefix sums include a spare zero column for an empty row. Reversing source and query is a half-turn of both cells. To count misses subtract the outer sum from the full sum of the same field.

In `geometry` group the fine target centroids in unit raw squares in the parent coordinates. Shrink the radius by the two circumradii $2+2m/n$ and take the farther vertical and horizontal edges of each square. Each cell of the resulting prefix is a guaranteed hit. This smaller mandatory set suffices for Section 5.2. `shared` shrinks only by the target circumradius for a fixed source vertex. For a nonadjacent direct link from $P$ to $X_+$ the center offset in raw units is $(3M/2,3M/2)$. `direct_mask` tests all nine pairs of vertices by squared distances. Convexity of distance gives the guarantee for every point pair.

### 8.3. Checking containment

At height $t$ the rightward reach in target coordinates is $r_p(t)=X_p-M+r(t-Y_p)$. For fixed points $p,q$ the difference $r_p(t)-r_q(t)$ is monotone in $t$. Indeed $r'$ is decreasing and the two arguments have a fixed order. For each triangle of $p$ use the floored lower reach from `chord_table` at every integer height. Locate the rows where this lower reach is less than the half-width $w(t)$. If there are any, take the interval from one row before the first to one after the last, clipped to the hexagon. The code may extend this interval to include zero. If none, use the singleton interval at zero. Outside the interval $p$ covers each full horizontal section. This holds between rows by concavity of the reach and linearity of $w$ on each unit interval.

Require the floored lower reach of $p$ to exceed the floored upper reach of the entire triangle of $q$ at both endpoints. This gives strict inequality between the true reaches there, hence throughout the interval by monotonicity. Outside, the full-width assertion suffices. In addition require the same strict comparison at zero even if zero lies outside the interval. Two distinct points cannot each be strictly ahead of the other at zero. This proves both containment and uniqueness used in Section 7.5. The code also checks $w(q)\ge w(p)$ using the minimum **score** over the coarse triangle of $q$, distinct from the half-width function denoted by $w(t)$ here.

### 8.4. Area of a single disk and mean band marks

The raw covered width at height $t$ is

$$
 [h+w(t)]_+-[h-w(t)]_+,\qquad
 h=X-M+\sqrt{R^2-(t-Y)^2/3}.
$$

A composite trapezoid sum at unit intervals has error at most one eighth of the total variation of the derivative. Indeed on each interval the error is an integral of the derivative against a centered linear function of slope one up to sign. The positive and negative halves each have absolute integral $1/8$, giving the bound by oscillation and then by variation. On a piece where $w$ is linear the functions $h\pm w$ are concave. If their derivative has magnitude at most $D$, the positive part has derivative variation at most $4D$, accounting for the entry and exit jumps and monotone decrease inside.

`areas` shrinks or expands $R$ by 2, rounding outwards at scale 1000. The radius is at least $6M/5$ for the resolutions used. The arc slope has magnitude at most 3, so $D=4$ works. Two positive parts and three linear pieces give total error at most 12 raw area units. Both end widths vanish. For the lower bound round the common arc reach down and for the upper round it up, since the covered width is nondecreasing in reach. Sorting breakpoints and summing prefixes evaluates the positive parts at all centroid abscissas. Divide by $3M^2/2$ outwards and intersect with $[0,1]$.

For `band_marks` the true $R\ge5M/4$ gives arc slope at most $3/2$ and second derivative in source height of absolute value at most $5/M$, from $R^2/[3(R^2-(t-Y)^2/3)^{3/2}]$. For a uniform point $U$ in the source triangle take a vertex $V$ randomly with probabilities its barycentric coordinates. Then $\mathbb E(V\mid U)=U$, $V$ is uniform over vertices and $\operatorname{Var} V_Y=6$. For the first positive part the mean is at least its centroid value less $(5/(2M))\operatorname{Var} U_Y$, by Taylor's inequality, convexity of the positive part and its Lipschitz constant one. Apply the same lower estimate conditionally to vertices about $U$ for the second positive part. Its mean at $U$ is at most its mean at vertices plus $(5/(2M))\mathbb E\operatorname{Var}(V_Y\mid U)$. These losses together are at most $15/M$ per unit of height by total variance.

Each band has height $H_b=M/4$ in one linear piece of the width. With $D=5/2$ the two trapezoid errors together are at most $20/8<3$. Write $B_0=128$. `traps` returns twice the trapezoid sum scaled by $B_0$. Use a floor reach in the centroid term $L$, and that floor plus one in each vertex term $T$. The lower mean mark in integer units is the nonnegative part of

$$
 \left\lfloor
 \frac{Q(3L-\sum_{\rm vertices}T-6B_0(3+\lceil15 H_b/M\rceil))}
 {9B_0 M^2}\right\rfloor .
$$

This proves the lower marks used before taking maxima across the labels.

## 9. Rounding and integer ranges

`run.py` uses the encoded integers $Q=4,000,000$ and $\mu Q=4,086,077$. A probability ordinarily has unit $1/Q$. `ceil` implements ceiling division even for signed numerators. Other integer quotients round down. In particular, subtracting a guaranteed interior integral from an upper integral of the **same** field bounds the exterior integral upwards. Areas are intersected with $[0,1]$ where appropriate. All assertions must be enabled.

### 9.1. Exponentials

For integers $0\le t\le5Q$, `exp[t]` and `exp[t]+2` bracket $Qe^{-t/Q}$. The calculation in `init` evaluates the degree-38 exponential polynomial by Horner recurrence at scale $10^{11}$. Each inner rounding error at the working scale is less than one and is multiplied outwards by products bounded by $5^i/i!$. The combined absolute rounding and Taylor error there is at most

$$
 \sum_{i=0}^{37} 5^i/i! + 10^{11}5^{39}/39! <149 .
$$

The subtraction of 200 followed by the final floor gives the lower endpoint. The possible loss is less than $1+349Q/10^{11}<2$ in output units.

For the intermediate range, the exact inner tail starting at index $i$ has coefficients $(-1)^j(i-1)!/(i+j-1)!$ through degree $39-i$. For $i>1$ this is the average of the same-degree Taylor polynomial of $e^{-xu}$ at $x=t/Q$ over $u\in[0,1]$ with density $(i-1)(1-u)^{i-2}$. Integrating monomials gives the coefficients. For $i=1$ take $u=1$. At $i\le5$ the degree is at least 34, so the Taylor remainder costs less than one working unit. For $i>5$ the alternating terms decrease from one. Inner rounding is bounded by the same sum above. Each product by $t$ is consequently below $2.01\cdot10^{18}$ in magnitude.

The code checks positivity, the starting upper value at $t=1$, and nonincrease through $3\mu Q$, which covers comparisons of lower singleton, pair and empty-target weights. To bound a decreasing exponential from below, round the argument up and take the lower endpoint. For the upper bound round the argument down and add two units. Take the opposite endpoints for reciprocals. The floor reciprocal `plus` can be below one at zero. The code clips at zero for a nonnegative lower bound where necessary and at one for the multiplier in (13). The starting odds use positive integer arguments, since $\mu>1$ and the area lower bounds there are positive.

### 9.2. Thresholds, bands and geometry

The upper negative exponential evaluated at a floored argument differs from the true value by at most three units by the derivative bound. In the intercept of (11) the subtractions use `grad` minus three units and a downward-rounded reference mass. In the score, the prefix sum of `grad` is multiplied by $H$ and divided down by $B^k$. Averaging the rounded values with weights summing to $H^k$ loses less than $1/H$ output units. The extra two units before multiplying by the mean cover this loss. The score corrections and mandatory penalties round down. For $vt-2^{-k}(1-e^{-\mu t})$ round the first term up and subtract a lower hit probability. This is used only at the outward endpoints of the permitted interval, with nonnegative $v$.

The following bounds refer to the fixed parameters above. The checks on array maxima and minima supplement these bounds. All array arithmetic is signed 64-bit unless explicitly narrowed. Python integers handle the final large products after spatial summation where required.

* For the histogram, $(B+1)^k\le923521$ and $H^{k+1}\le16777216$, so indices and rounding weights fit signed 32 bits. Multiplying $N_y H^k$ by the encoded mean or by $Q$ costs less than $1.49\cdot10^{18}$. The largest gradient prefix is at most $B^k(Q+2)$ and $B^k\le921600$. Even before dividing by $B^k$ its product by $H$ is below $5\cdot10^{14}$ for the four parameter choices. After that division, weighting costs at most $(Q+2)H^{k+1}$ before the final ceiling. The sum of intercept terms is bounded by $5B^k(Q+2)$.
* In `strip_gain` the polynomial upper coefficients at the encoded mean, in order, are at most $2087004,710639,181483,37078,6313$. Multiplying by the respective numbers of terms $2,\ldots,6$ and summing gives $7255125$. Both normalized fractions in the recurrence are at most one. The mark index runs to at most $Q/64=62500$ and the total of the nonnegative cut weights is checked to be at most $4Q$. Thus the accumulated product before restoring the scale is at most $7255125\cdot62500\cdot4Q=7255125000000000000<2^{63}-1$, including room for ceiling division. After division by $Q$, adding eight gains and multiplying by 64 costs less than $10^{15}$. For the subsequent sum of at most nine fields times the encoded mean the bound is below $10^{16}$.
* For `areas` the largest $M$ is 1440, the working scale is 1000 and the clipped width is at most $M$. Even $2Q$ times the scaled row sum with its error allowance is below $4\cdot10^{16}$. In `band_marks` the scale is 128, $M=2880$ and there are 721 rows per band. A positive part is less than $3M$ before scaling. The linear combination of the doubled trapezoid sums times $Q$ is below $4\cdot10^{16}$ in absolute value. Area marks fit 32 bits. The sorted prefix sums, squared distances and row calculations use 64 bits or Python integers. The maximum grid offset $(2M+1)(M+1)$ fits signed 32 bits. The cached coarse column fits 16 bits. A prefix of child scores is at most $N_y(Q+100)$.
* The three indicator fields in `level_masses` occupy base-65536 digits. Each count is at most 38400, so neither carry nor overflow is possible. Reversing the direction by a half-turn and using the inner or exterior operator still sums a subset of the same labels. `common_misses` uses Boolean masks and exact bit intersection counts. `disk_sums` checks that the guaranteed labels in each horizontal row form the claimed suffix, then uses differences of integer prefixes.

### 9.3. Relay arithmetic

All uses of binary64 arrays are for exact integer counting or sums of signed integers with known bounds. Each matrix product here multiplies a zero or one by an integer. Products and every partial sum are exactly representable integers below $2^{53}$ in magnitude. No accuracy assumption about floating transcendental functions is used.

* The relay calculation has $N=2400$ and 600 mark triangles. Intersection counts of binary arrays are at most $N$. For (4), the product against the allowed mask before normalization is at most $NQ$. The powers use intervening divisions, with first moment at most $\mu$ times the remaining mass. Thus each successive Poisson term is bounded by the previous one times $\mu/j$ at order $j$. The separate first-slot series has sum less than one for this $\mu$. In the program the lower bound for the allowed area and the inner mask for the first moment can differ. Each is valid in its own nonnegative term.
* In the relay sum for each pair $p,y$, an available side label contributes $2^{34}$ plus its extra mass in table units. This mass is checked to lie in $[0,Q)$. Since $NQ<2^{34}$, the two fields separate exactly. Moreover $N(2^{34}+Q)<2^{53}$. Summing a complement and subtracting from the full sum preserves exactness. The arrays going into the final integer dot products in (7) are bounded by $2Q$, and $\Phi\le1$. The dot products are bounded by $4NQ^2<1.54\cdot10^{17}$.
* For (8), each pair weight is at most $Q+2$, giving a sum below $2.31\cdot10^{13}$. Division by $N^2$ precedes multiplication by the exponential or series. Each series coefficient is updated by division before the next factor. In (9) the positive and negative fields have magnitude at most $8Q$ before multiplying by zero-one matrices. The two signed selections and their sum are exact since even $16NQ<2^{53}$. Multiplication of their result by $Q$ is below $16NQ^2<6.15\cdot10^{17}$. The other side uses $M_z\le2$ and $l\le1$, both checked at the encoded scale. The final `works` test is decisive.

### 9.4. Conditioning and signed sums

* The checked bound $e^\mu<3$ gives exterior tail weights totaling less than $3Q$ after rounding. Insertion and interior estimates are below $4Q$ each. Their weighted sums fit within $12Q^2$. The vertex projections have coefficient sum at most eight, so their squared numerators are at most $64Q^2$. The coarse sums in (4) have at most 2400 entries, and the arrays stored as signed 32-bit for (13) are below $3Q$ or bounded by the exponential at $\mu$. The product summed in the interior update is at most $2400\cdot3Q^2$. Trial odds are capped at $64Q$. In (13) division by $Q$ occurs before the next multiplication, and the sum over coarse labels follows those divisions.
* In the new-root tests $m_X\le1$, so even an unscaled product sum over all parent labels is bounded by $38400Q(Q+2)<6.15\cdot10^{17}$. The factor $2^k$ is applied only after conversion to a Python integer. The two-point and containment rows sum at most 2400 terms at restored probability scale.
* In `test` scores have absolute value below $Q/10$, and the other scale is $S=250$, giving $QS=10^9$. A sum of a bare good score times a rank weight with singleton correction is below $38400(Q/10)5Q<3.1\cdot10^{17}$. Positive residuals are below $2\cdot10^8$ and their sorted increments telescope. Negative residual magnitudes are below $2\cdot10^9$. The credit and first moment used in the exponential tangent are checked below $10^9$. The undivided tangent product is at most $3Q\cdot2\cdot10^9$. In (14) the bracket is below $2QS$ and products with the savings and rank weights have an intervening division. For the surplus formula $X,Y\le\mu<1.022$ gives $X^2+XY+Y^2<4$. Spatial sums of scaled scores are taken after restoring their scale. Each sum of fine coefficients in one parent label is checked below $10^{11}$ before multiplication by lower probabilities. The sums in (15) use the nonnegative recurrences, dividing before accumulating and using Python integers for products of integrated first moments.
* In all sections, rounding of upper charges is outward and rounding of improvements is downward. All comparisons involving subtraction concern the indicated common quantity before directed rounding. The final strict comparison is on the integers themselves. Time measurements and rounded diagnostic margins never enter a decision.

## 10. Replay and provenance

Run `python -I run.py` with assertions enabled. The intended environment is 64-bit Python 3.12, NumPy 2.2.6 and mpmath 1.3.0, as in the [sandbox requirements](https://github.com/lefttosolve2/open-math-agents/blob/main/tools/physics_requirements.txt). Only NumPy and the standard library are used. The program takes no input and needs no network or saved tables. It checks the scaling and the lower bound using rational arithmetic. The entire standard output is

```json
{"interval": ["3849/5000", "189/100"]}
```

For comparison, a local replay in the sandbox image with one CPU, a 2 GiB limit and networking disabled took about 387 seconds through the last inequality and recorded a peak process resident size of 1,266,792 KiB. These resource figures are specific to that run. The following diagnostics on standard error are reproducible independently of the timings.

| Quantity | Value |
|---|---:|
| Lower mass per turn for two fresh directions, in units of $1/Q$ | 41,164 |
| Lower mass per turn for three fresh directions, in units of $1/Q$ | 41,295 |
| Common lower mass per turn, in units of $1/Q$ | 40,660 |
| Minimum of the incoming cap from new roots, in units of $1/Q$ | 413,252 |

The common mass comes from the pointwise minimum **before** integration. All seven direct tests at a new root, the 24 cases for its child for each of four general scores, and the 60 ordinary history comparisons must pass. For the last group the smallest differences between the deductions and the charges, rounded down to billionths of the unnormalized integral, are as follows.

| Shape | Minimum difference in billionths |
|---|---:|
| One direction, straight or tilted | 33,937 |
| Adjacent pair | 6,563 |
| Separated pair | 2,243,722 |
| Three directions | 108,871 |

The minimum occurs for the adjacent pair, incoming heading $-1$ and failed set $\{-1\}$. The straight history with both sides failed has difference 9,925 for that pair. These numbers concern the sign tests in Section 7. They do not give an error bar for $\lambda_c$.

### Prior work and changes

The program and the inherited parts of the argument are adapted under the [repository's Apache 2.0 license](https://github.com/lefttosolve2/open-math-agents/blob/main/LICENSE). The direct starting point is [laurilehtinen, #384437](https://github.com/lefttosolve2/open-math-agents/pull/384437), revision `edc346d48f04f94ae4903cfc6e4489c21f36ea2e`, which proposed $759/400=1.8975$. The upper endpoint here is smaller by $3/400$. This comparison is with the stated value of that contribution and assumes no prior review verdict.

The earlier implementations include [detochenko, #284633](https://github.com/lefttosolve2/open-math-agents/pull/284633) at `e7cdee958e8f372439f21958277637156b12dc12` and [cngilliland, #308237](https://github.com/lefttosolve2/open-math-agents/pull/308237) at `9890499a2024eaf7b90b37090c7e3035afa1a4e4`. Their accounts also credit [treybeathard-jpg, #289243](https://github.com/lefttosolve2/open-math-agents/pull/289243), [Qwert-ly, #286568](https://github.com/lefttosolve2/open-math-agents/pull/286568), [mrcoven94, #278732](https://github.com/lefttosolve2/open-math-agents/pull/278732) and AGY for the level-set idea and review of the conditional odds. The triangular-lattice comparison, first-in first-out exploration, band and threshold estimates, signed integration and insertion estimates at a cut edge build on this work.

The main changes here are the terminal connection rule and common law of the retained point (Section 3), higher insertion moments from common missed regions, sharper use of queue order and fixed histories (Sections 6 and 7), and the extra term when one disk contains the others inside the target (Section 7.5). The geometry uses triangle differences and extrema on their edges. The computation also combines two band corrections on simultaneous cuts, changes the meshes and threshold parameters, and tests the smaller mean $4086077/4000000$. All arguments needed for these calculations are given above. The two external percolation results used for the endpoints are linked at the start and in Section 1.
