# A lower bound of 0.230277 for bond percolation on the simple cubic lattice

For independent nearest-neighbour bonds on $\mathbb Z^3$, the interval obtained here is

$$
\frac{230277}{1000000} \le p_c \le \frac{868241}{2500000},
\qquad\text{or}\qquad 0.230277 \le p_c \le 0.3472964.
$$

The lower endpoint increases by $0.0002745$ over [#390104](https://github.com/lefttosolve2/open-math-agents/pull/390104). The upper endpoint rounds the published triangular-lattice comparison outwards. The exact threshold remains open. The separate proposed upper bound in [#356785](https://github.com/lefttosolve2/open-math-agents/pull/356785) plays no part in the argument.

## How to check the argument

A connection to distance $m$ requires a shortest open path of at least $m$ steps. Each such path excludes shortcuts. Charging for the absence of more shortcuts reduces the sum of the probability bounds over paths. The gain here comes from four-edge routes, including routes that replace six steps. The main risk is that two routes can depend on many of the same bits.

* Sections 1–3 separate the shorter routes from the four-edge routes. The two groups are handled under different conditional laws. Section 3 also allocates part of the charge for a long two-edge route to events that a short window cannot see.
* Section 4 prices the routes visible in a window. Sections 5 and 6 subtract payments for hidden conflicts. In particular a point apparently outside a path may occur on it many steps away.
* Sections 7–9 handle some contacts after a point leaves the stored path. They give a contraction on whole paths using a finite table of short segments.
* Section 10 verifies the integer inequalities and derives the interval. Only the last comparison on all rows matters for the certificate. The iteration that finds a test vector needs no convergence assumption.

The code modifies the Apache-2.0 contribution [#390104 at 38dd75a](https://github.com/lefttosolve2/open-math-agents/commit/38dd75a81efbe80d78b6a22475293741b8e10c23). The comparison for a shared middle arc, the original spending limits and the method for tracking forgotten points come from that work. The path order, partial opening argument, short windows, projection and thinning build on [green87945 #370442](https://github.com/lefttosolve2/open-math-agents/pull/370442), [FMP-engineer #344376](https://github.com/lefttosolve2/open-math-agents/pull/344376), [Cameron-Lyons #334300](https://github.com/lefttosolve2/open-math-agents/pull/334300), [nikcron #262674](https://github.com/lefttosolve2/open-math-agents/pull/262674), [laurilehtinen #234755](https://github.com/lefttosolve2/open-math-agents/pull/234755), [Ocin12345 #242563](https://github.com/lefttosolve2/open-math-agents/pull/242563) and [rough93 #242222](https://github.com/lefttosolve2/open-math-agents/pull/242222). I give the details below so no earlier computed endpoint needs to be assumed.

## 1. A path and its competitors

Work first at $p=23023/100000$, with $q=1-p$. Put an independent open bit of probability $p$ on each **directed** nearest-neighbour arc, in both directions. For a single source the reachable set has the usual undirected bond cluster law. In a finite ball, explore from reached sites and test a bond to an unreached site using the outward arc. Every such test uses a fresh bit. After a failed test the opposite arc could only lead back to a reached site, so the exploration needs at most one bit per bond. Apply this argument to each ball up to first contact with its boundary.

For each reachable vertex select the first shortest open directed path from the origin. Order paths lexicographically at the first move where they differ. At a common prefix ending at $v_i$ use these priorities in order.

* When $i\ge2$, prefer destinations that are not neighbours of $v_{i-2}$.
* Prefer the axis least recently used among the last six steps. An absent axis precedes a present one.
* On a given axis prefer its most recent sign in those steps, if any.
* Resolve ties by a fixed order of directions.

A selected path $W=(v_0,\ldots,v_m)$ is simple. Its $m$ arcs are open. Every forward **chord**, an arc $v_a\to v_b$ with $b-a>1$, is closed. In particular the chord gap is odd.

The competitors below have endpoints $v_i,v_j$ with $i<j$. Call $g=j-i$ the gap.

| Name | Route | Possible gaps |
| --- | --- | --- |
| Pair | $v_i\to w\to v_j$ | Even $g\ge2$ |
| Triple | $v_i\to w\to z\to v_j$ | Odd $g\ge3$ |
| Four-edge route | $v_i\to w\to x\to z\to v_j$ | $4,6$ |

The interiors of a true route must be distinct and outside the **entire** walk. When length equals gap, the first move must beat the actual one. Every such route must fail since otherwise it would shorten the path or win the tie. Path arcs, forward chords and the union of the competitor arcs form three disjoint sets. Different competitors may share bits. Their first and last arcs are called legs. In the true list an arc cannot be a leg in both roles.

Keep all pairs. For triples make the following selection separately at each directed middle arc $w\to z$.

1. Mark a start or finish if it belongs to some eligible triple through this middle of gap at most nine.
2. Keep every eligible triple through the middle with both ends marked. The two marks can come from different short routes. In particular a long cell of this restricted table stays in the list.

For four-edge routes require that $w$ be adjacent to at most one walk vertex of index greater than $i$, and $z$ to at most one of index less than $j$. This restriction will control competitors that use the same interior arc in different positions.

Write $J_0$ for avoidance of all the retained pairs and triples and $J_4$ for avoidance of all the retained four-edge routes. The competitor factor is

$$
\Pr(J_0)\Pr(J_4\mid J_0).
$$

The switch comparison in Section 2 bounds only the first factor. In the second factor all arcs have their original meaning. In particular the conditioning includes the retained long triples with their real shared middle bits.

## 2. A finite comparison for a shared middle arc

Fix an off-walk arc $w\to z$. Each triple through it needs an open initial leg $X_i=(v_i\to w)$, this middle bit and an open final leg $Y_j=(z\to v_j)$. There are at most five choices on each side because one neighbour is occupied by the other interior site.

List both starts and finishes from latest to earliest. For a given start the eligible finishes are an initial segment of the column list. Moving to an earlier start increases every gap by at least two, by parity. A previously eligible finish thus stays eligible, even if the old gap was three. The row lengths are nondecreasing. Keeping every eligible cell between marked rows and columns preserves this nesting. A gap cutoff applied to individual cells at this stage could destroy it. For example, with row lengths $(1,3)$ the second row has three eligible finishes. Its leftmost cell has two closer finishes and one closer start, so it uses $R_{21}$ if its gap is at most nine.

For each cell count $a$ eligible finishes **earlier in walk time** in the same row and $b$ eligible starts **later in walk time** in the same column. These have smaller gaps. In the displayed ordering they are to the right and above. If row $i$ has length $h_i$ and the column is $j$, both indexed from one, then $a=h_i-j$ and $b$ counts rows $l<i$ with $h_l\ge j$.

Replace the middle bit by a private independent switch per cell. At gaps at most nine its probability is $pR_{ab}$, where the program checks the following symmetric, coordinatewise nonincreasing array (indices start at zero).

$$
R=\frac1{1000}
\begin{pmatrix}
1000&812&642&412\\
812&614&446&217\\
642&446&270&110\\
412&217&110&0
\end{pmatrix}.
$$

Use zero for larger indices and for gaps beyond nine. The small gaps need indices at most three because the only smaller possible gaps are $3,5,7$.

**Claim.** This change can only increase the probability of $J_0$.

Make one replacement at a time. Fix all variables except these $X_i,Y_j$, the old middle bit and the new switches for this arc. All other requirements are now either satisfied, impossible or force some individual legs closed. Indeed a pair cannot involve both groups since $w\ne z$. A triple involving both would use this same middle. A different middle cannot use any of these legs in the opposite role. This argument also covers the already replaced groups.

Delete forced rows and columns, then remove empty rows and columns. The remaining bits are still independent with probability $p$, and the rows are still nested. For a surviving cell the counts can only fall. An upper bound on the probability of **some** new competitor opening is therefore obtained by using the reduced counts and dropping the gap cutoff, retaining the zero value outside the array.

Suppose the reduced lengths are $1\le h_1\le\cdots\le h_r=c$, with $r,c\le5$. With the old shared bit, the probability that some triple opens is

$$
p\sum_{i=1}^r p q^{r-i}(1-q^{h_i}).
$$

This conditions on the last open row, whose neighbourhood contains every other open row's. With the independent switches the upper bound is

$$
\sum_{S\subseteq\{1,\ldots,r\}}
p^{|S|}q^{r-|S|}
\left[1-\prod_{j=1}^c
\left(q+p\prod_{\substack{i\in S\\h_i\ge j}}(1-pR_{a(i,j),b(i,j)})\right)\right].
$$

Here $S$ is the set of open rows. Conditional on it the columns use disjoint variables. `check_centres` verifies by exact fractions that the second expression never exceeds the first for all 251 nonempty shapes. An empty shape contributes zero. Integrating the conditional comparisons proves the claim.


## 3. From conditional probabilities to integer charges

Discard the zero-rate long triples after the comparison. Order the pairs and remaining triples by increasing gap. For triples with the same endpoints, compare the initial axis first, then the final axis. In each comparison take the axis used **more recently** on the intervening walk segment first. Break remaining ties arbitrarily. This auxiliary order only distributes the cost of exclusions. The selection order in Section 1 still decides eligibility. Use the same auxiliary order for the local candidates below.

Let $J$ mean avoidance of all earlier competitors. For the current competitor let $X,Y$ be its legs. Write $H(S)$ for the probability of $J$ given that exactly the legs in $S\subseteq\{X,Y\}$ are open. No distinct earlier competitor shares both legs. The switch, if present, is private.

At the first leg count $u$ earlier pairs and $v$ earlier triples that share it. Put

$$
A=q^u(1-p^2)^v.
$$

Define $B$ analogously at the last leg. Opening a previously closed leg adds decreasing requirements on the other bits. Each earlier pair now needs one bit closed, of probability $q$. Each earlier triple needs its opposite leg and its switch not both open, of probability at least $1-p^2$. The requirements already imposed also form a decreasing event. Decreasing events on independent bits are positively associated. This follows by conditioning on one bit, applying induction to the rest and observing that two conditional means monotone in the same direction have nonnegative covariance. Apply this inequality successively to the added requirements to get

$$
H(\{X,Y\})\ \ge\ H(S)\,
 A^{\mathbf1_{X\notin S}}B^{\mathbf1_{Y\notin S}}.
$$

Weight these four inequalities by the probabilities of the four leg patterns, after solving each for $H(S)$. Thus the probability that the current route opens given $J$ is at least

$$
x=\frac{p^d R_{ab}AB}{(q+pA)(q+pB)}.
$$

For a pair use $d=2$ and $a=b=0$. For a triple use $d=3$ and the counts from Section 2. Increasing any count weakens this lower bound. In particular $A/(q+pA)$ increases with $A$.

Write $L=10^7$. The integer charge for this exclusion is

$$
T(x)=\left\lfloor L\sum_{k=1}^8 y^k/k\right\rfloor,\qquad
y=2^{-54}\lfloor 2^{54}x\rfloor.
$$

All terms of the logarithm series are nonnegative, so $T(x)\le -L\log(1-x)$. For a chord the charge is $C=\lfloor L\sum_{k=1}^{24}p^k/k\rfloor=2616635$.

### How a pair can support charges farther along the path

The same conditional argument permits a stronger factor

$$
A=q^u\prod_{\text{earlier triples on this leg }e}(1-p^2 R_e)
$$

and similarly for $B$. Here $R_e$ denotes the actual switch multiplier of the earlier triple. The requirement imposed by that triple when its leg opens has exactly this probability. The weaker factor with $R_e=1$ remains sufficient for the short-window price tables.

Fix an off-walk site $w$ adjacent to $k$ sites of $W$, where $2\le k\le6$. Put $f=6-k$. At a fixed leg of a pair through $w$ at most $f$ other interior sites can occur in earlier triples. Each of the four possible gaps gives at most two choices. Moreover two different available neighbours of $w$ have at most **one** other common neighbour. A given unordered pair of choices can therefore occur together for at most one gap, since opposite endpoints on $W$ are distinct. Thus

$$
v\le v_*=\min\{8,4f,4+\tbinom f2\}.
$$

For any one choice the $t$-th occurrence, counting from zero, has at least $t$ closer cells in that row or column. Its multiplier is at most $R_{t0}$ by symmetry and monotonicity. Each rank occurs at most $f$ times, so either leg has the product bound

$$
\prod_e (1-p^2R_e)\ge
\phi_f=\prod_{t=0}^{v_*-1}(1-p^2R_{\lfloor t/f\rfloor,0}).
$$

The product is empty for $f=0$. This argument does not assume that the two ends have different sets of available sites.

At a fixed leg in a fixed role, line up the true pairs through $w$ in order of increasing gap. A pair with $a$ predecessors at that leg passes the following number of units to the **next** pair on this list, if one exists.

| $a$ | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| $P_a$ in `POT` | 0 | 0 | 21600 | 31300 | 0 |

A pair participates in one list at each leg. These transfers conserve the total. If $r$ neighbours of $w$ on $W$ lie strictly between its endpoints, both predecessor counts $a,b$ belong to $[\max(0,r-1),r]$. Only a gap-two tie can remove a pair. At most $k-2-r$ legs have a successor, since the required outside sites lie on opposite sides of the interval. Put $P_{-1}=0$.

For every such $k,r,a,b$, `long_check` computes $T(x)$ with $A=q^a\phi_f$, $B=q^b\phi_f$ and $d=2$. Call the result $V$. It checks

* $V\ge P_a+P_b$, even without any incoming transfer.
* $V+P_{a-1}+P_{b-1}$ minus the largest $\min(2,k-2-r)$ members of $(P_a,P_b)$ is at least $2(E+H_4)=153000$.

Here $E=26060$ and $H_4=50440$ per endpoint. Sections 5–6 allocate these amounts when the gap is at least 16. For a smaller gap it suffices to deduct the two outgoing transfers, ignoring any receipts. Where a window only has an upper bound $u$ on the true predecessor count, deduct $\max_{a\le\min(u,4)}P_a$ from the price. This nondecreasing table is `TOLL`. If the result is negative, pay zero. The first inequality shows why clipping at zero is safe.

For example, take $k=4$ with both other walk neighbours between the two endpoints, and suppose $a=b=2$. Then $f=2$ and $v_*=5$. The five factors in $\phi_f$ use ranks $0,0,1,1,2$. The price is 153106 units. There is no outside neighbour, hence no outgoing transfer, and $P_1=0$ on both incoming legs. This leaves 106 units after reserving 153000.

### Four-edge routes conditional on the original shorter exclusions

Give every retained four-edge route an independent uniform priority in $[0,1]$ and process them from lowest to highest. This is a device for averaging a finite sum in the proof. The program evaluates rational numbers deterministically.

Fix an order and a current route $D=(v_i,w,x,z,v_j)$. Write $J$ for $J_0$ together with failure of the earlier four-edge routes. For a subset $S$ of the four arcs of $D$ let $H(S)$ be the probability of $J$ given that precisely those arcs of $D$ are open. To lower-bound $H(D)/H(S)$ it suffices to add decreasing conditions on the **other** arcs which, together with $J$ under pattern $S$, ensure $J$ after all of $D$ opens. By positive association their probabilities multiply as a lower bound. All requirements involving none of the four arcs are unchanged. If $H(S)=0$ the corresponding inequality $H(D)\ge \text{factor}\cdot H(S)$ is automatic.

Start at the initial leg. Apply the same construction at the finish by reversing both time and arrows. The actual equality preference still uses chronological time.

1. Close every $v_s\to w$ for $s\ne i$ adjacent to $w$. Write $m$ for this count. Do this for **every** pattern $S$. At the other end the compulsory closures are $z\to v_s$ for $s\ne j$. In particular, two competing routes with three common arcs and a different last arc are separated even when the third arc was open in $S$.
2. If the outer arc $v_i\to w$ was missing, close each $w\to v_s$ with $s>i$ on the walk. Write $l\le1$ for this count. This suffices for the pairs at this end. For each off-walk neighbour $u\ne x$ of $w$ used in retained triples from $i$ through $w\to u$, require that this middle bit and any one of the relevant exits $u\to v_t$ are never both open. With $k$ possible exits this costs a factor $q+p q^k$. There are at most five exits. One can also use $(1-p^2)^k$ by positive association. If the outer arc was already open, all these requirements follow for the actual competitors from $J$ under pattern $S$.
3. If either of the first two arcs was missing, close $x\to v_t$ for each finish of a retained triple starting at $i$ through $w\to x$. Write $c$ for this number. The compulsory closures already block triples through that middle with a different start. At most four neighbours of $x$ lie on $W$ since $w,z$ are distinct and off the walk.

For an example of the first rule, take the following walk, indexed from zero.

$$
\begin{gathered}
(0,0,0),\ (0,1,0),\ (0,1,-1),\ (0,2,-1),\ (0,2,0),\\
(0,3,0),\ (0,3,-1),\ (1,3,-1),\ (1,2,-1).
\end{gathered}
$$

From index 1 pass through $(1,1,0),(1,2,0),(1,3,0)$. Both indices 5 and 7 are possible finishes if $+x$ precedes $-z$ in the final tie rule. The two routes share three arcs. Closing the other exit at the last interior point blocks the rival for either choice, even in a pattern with the common third arc initially open and the first arc closed.

These cases cover all incident pairs and triples. An interior arc of $D$ can occur in a triple only as the middle. An outer arc goes from the walk to an off-walk point or conversely. A triple cannot use both outer legs of $D$, because $w,z$ are at distance two.

Let $a$ be $q^l$ times the factors in step 2 for the other neighbours, and set $b=a q^c$. The non-compulsory multipliers at this end are $b$ when the outer arc was closed, $q^c$ when only the outer arc was open, and $1$ when both arcs were open. The corresponding pattern masses are $q,pq,p^2$. After taking reciprocals and summing with these masses, the factor in the lower bound on $\Pr(D\text{ open}\mid J)$ is

$$
G=\frac{q^m}{q/b+pq/q^c+p^2}
 =\frac{q^m b}{q+pq a+p^2 b}.
$$

The function increases in each of $a$ and $q^c$. The calculation at the other end gives $G'$. Indeed the pattern masses factor over the two ends, and $\Pr(D\text{ open}\mid J)=p^4 H(D)/\sum_S\Pr(S)H(S)$. We still need a common multiplier for earlier four-edge routes, as follows.

### Counting the remaining overlaps

An earlier route blocked by a compulsory closure needs no further condition. For every other earlier route sharing $r$ directed arcs, require that its $4-r$ other arcs are not all open. This gives $1-p^{4-r}$ in every pattern. The only possible values of $r$ here are 1 and 2.

* An aligned copy of $w\to x$ in position two must also use the first arc. Otherwise it meets a compulsory closure. An aligned copy of $x\to z$ in position three likewise uses the last arc.
* With the first arc fixed, the number of choices is at most the sum of the simple three-step path counts from $w$ to $v_{i+4}$ and $v_{i+6}$, less the route $D$ itself. Ignore all contact and preference restrictions for this count. At distance one there are four ways round a square. At distance three the count is 1, 3 or 6 for absolute step multiplicities $(3,0,0),(2,1,0),(1,1,1)$ up to permutation. All other distances give zero. This gives at most 11 rivals. For those sharing the first **two** arcs, count common neighbours of $x$ and each finish, subtracting $w$ when adjacent to that finish, and again subtract $D$. Distinct sites at distance two have one common neighbour for an axial difference, two otherwise. This gives at most three rivals. Reverse the calculation for the last arc and last two arcs.
* A route sharing both outer arcs can only change $x$ to the other common neighbour of $w,z$. There is at most one such choice and none for an axial difference. Sharing three arcs would force the entire route or meet a compulsory closure.
* A displaced copy of $w\to x$ in position three uses $x$ as its last interior point. Its finish is one of the first two walk neighbours of $x$, by the restriction in Section 1. For each finish there are two gaps and at most two choices of first interior point, a common neighbour of $w$ and the new start. The count is at most eight. The opposite displacement of $x\to z$ gives at most eight more. A displaced copy shares no other arc. For instance a copy of $w\to x$ in position three cannot start through $w$ without repeating $w$, cannot end from $z$, and cannot use $x\to z$ just before $w\to x$ since $w\ne z$.

Let $T_4\le38$ be the two outer single-arc counts plus 16, and $M_4\le7$ the sum of the two aligned double counts and the possible extra choice with both outer arcs. These are upper bounds on the **total** and on the double count, respectively. It is harmless to count a rival twice in the total. In particular the total need not equal the number of single-arc rivals plus $M_4$ in the actual geometry. There is room to add dummy rivals and to promote singles to doubles until the two bounds are attained, which only weakens the product.

Given priority $t$ for $D$, each rival is earlier independently with probability $t$. Averaging the common multiplier thus gives at least

$$
I(M_4,T_4-M_4),\qquad
I(a,b)=\int_0^1(1-tp^2)^a(1-tp^3)^b\,dt.
$$

Conditioning on the first among the distinguished route and its rivals gives the exact recurrence

$$
(1+a+b)I(a,b)=1+a(1-p^2)I(a-1,b)+b(1-p^3)I(a,b-1),
$$

omitting zero terms. For each fixed order the sum of the negative log conditional failure probabilities is the same, namely $-\log\Pr(J_4\mid J_0)$. Since $-\log(1-y)\ge y$, we may average the individual lower bounds and then add them. This assigns each route the real charge $L p^4 GG'I(M_4,T_4-M_4)$ whose sum over all routes is a lower bound on $-L\log\Pr(J_4\mid J_0)$.

### Combined probability estimate

Consequently for any $S$ at most the sum of the true charges for chords, pairs after transfers, switched triples and these four-edge routes,

$$
\Pr(W\text{ selected})\le p^m\exp(-S/L). \tag{1}
$$

Here $m$ is again the length of $W$. We next construct an integer $S$ from short segments.

## 4. What a short window can charge

### Local candidates

For a gap $g=j-i$, require the entire window from $i-l$ to $j+r$. If it is unavailable, make no payment. Exclude interior sites on the visible walk. For a triple take $w$ adjacent to $v_i$ at distance two from $v_j$ and try every common neighbour $z$ of $w,v_j$. Distances throughout are lattice $\ell^1$ distances. For a pair take the common neighbours of the endpoints.

| Route | Gap $g$ | Left guard $l$ | Right guard $r$ |
| --- | ---: | ---: | ---: |
| Pair | 2 | 6 | 5 |
| Pair | 4 | 6 | 3 |
| Pair | 6 | 4 | 3 |
| Pair | 8 | 3 | 2 |
| Pair | 10 | 2 | 1 |
| Pair | 12 | 1 | 1 |
| Pair | 14 | 0 | 1 |
| Triple | 3 | 5 | 5 |
| Triple | 5 | 5 | 3 |
| Triple | 7 | 3 | 3 |
| Triple | 9 | 2 | 2 |
| Four-edge | 4 | 4 | 4 |
| Four-edge | 6 | 3 | 3 |

For equality of gap and length, the program requires a definite win under `prefer`. With fewer than two preceding steps the answer is unknown. Otherwise the first priority in Section 1 is visible. At a tie, seeing either of two different axes in the available part of the last six moves suffices to decide which was used more recently. For opposite signs of one axis, seeing it suffices. A decision made this way persists with more history. Unknown comparisons stay unresolved, so the program never needs the arbitrary final tie rule.

### Counting earlier routes in `leg`

Here consider only pairs and triples. For a fixed first leg, an earlier route sharing it has the same start and ends no later. The analogous statement holds at the last leg with the same finish. Hence every earlier interval to inspect fits within $[i,j]$.

* At every smaller even gap count adjacency of the fixed interior site to the opposite endpoint, accepting a possible win for gap two.
* At odd gaps $3,5,7,9$ up to $g$, try all common neighbours of that site and the opposite endpoint. Exclude points seen on the earlier route's **own** guarded window, restricted to what is visible. Accept a possible win at gap three.
* At equal gap omit the identical triple and remove a rival only if its differing leg axis definitely loses the auxiliary comparison. At a common first leg the last axes decide, and at a common last leg different first axes decide. For a triple, also count the earlier triples with this same middle arc at each leg.

With the full pricing window, these lists contain every earlier true overlap if the present candidate is true. They also contain every earlier *provisional* overlap in the same role, whether the present candidate is true or false. The latter passed on its own window, and a definite loss on the current prefix would contradict a definite win there. Thus `PRICE` at these counts bounds the true charge before transfers from below. For a pair subtract `TOLL` for both counts of earlier pairs and clip at zero, as justified in Section 3. There are at most six smaller even gaps, eight earlier triple choices (two per gap) and three earlier coincidences with a specified middle per leg.

### Bounding an earlier payment from above

`refund` may have only part of the original window. Its use of `leg` goes in the opposite direction. It counts only conflicts that must have been included in the original pricing counts, conditional on the candidate having been charged.

For a preference test with fewer than two moves in the original prefix, that test accepted unknown. If the whole relevant prefix is still visible, repeat the original test, including unknown. Otherwise require a definite win, except that the first move of a charged gap-three triple is already known to win. For an earlier triple, inspect the intersection of the two original windows. At a missing index $h$ a trial site is certainly absent if its distance from the nearest visible end exceeds the number of missing steps to $h$. If absence cannot be guaranteed, omit this conflict. Positions of the wrong parity cannot coincide. The within-gap comparison only needs the intervening segment.

These tests underestimate conflict counts. By monotonicity this gives an upper bound on the original payment. This remains true when subtracting the two `TOLL` entries for a pair, since the lower counts only decrease the deductions. For a gap-two pair the maximum single payment suffices.

### Three limits at each leg

Fix a directed arc **in one specified role**. Write $S_2,S_3,S_4$ for the sums of provisional payments of each length in this role. The limits must hold even if the apparent interior vertex is later found on the walk. Use

$$
M=1011377,\quad N=323000,\quad D_4=41000,\quad
\delta=E/N,\qquad
S_2+S_3+S_4\le M,\quad S_3+\frac{S_4}{1-\delta}\le N,\quad S_4\le D_4.
$$

For this accounting order the pairs and triples of gap through seven first, followed by the four-edge routes of gap four and then six, followed by the remaining pairs and triples. Within the pairs and triples use Section 3. This order concerns the limits. It does not change the order of the conditional probability argument. In particular all the pair and triple constraints are present when a four-edge route is tested.

Let $F_d(t)$ be the sum of the first $t$ one-leg prices of type $d$, capped at $M$ for pairs or $N$ for triples. For the $(k+1)$st price use $k$ earlier routes of this type on this leg, zero other conflicts and switch multiplier one. These upper bounds in `BUDGET` use full prices before transfers.

| $t$ | 0 | 1 | 2 | 3 and above |
| --- | ---: | ---: | ---: | ---: |
| $F_2(t)$ | 0 | 544623 | 985041 | 1011377 |
| $F_3(t)$ | 0 | 122786 | 240470 | 323000 |

Induct on the accounting order. Each actual $(k+1)$st pair or triple counted at least $k$ predecessors of its type on this leg. If the previous counts are at most $u,v$, their payments total at most $F_2(u)$ and $F_3(v)$ by the induction hypothesis and the price bound. If needed `charge` tightens each by taking the minimum with the sum of the individual `refund` bounds. Call the resulting upper bounds $U_2,U_3$.

Use $U_4=0$ before the four-edge stage. After it use the smaller of $D_4$ and the sum of the upper bounds from `exposed` below, one per four-edge gap. Limit a pair or triple payment on **both** legs to

$$
(M-U_2-U_3-U_4)_+
$$

and a triple also to $(N-U_3-\lceil U_4/(1-\delta)\rceil)_+$. If even the crude bounds leave enough space, individual bounds are unnecessary. If the upper estimates exhaust a budget, paying zero preserves the inductive limits.

### Pricing a four-edge route

For `four_routes` take all $w$ next to $v_i$ at distance one or three from $v_j$, then all $x$ next to $w$ at distance two from $v_j$, then common neighbours $z$ of $x,v_j$ different from $w$. Exclude any interior point on the visible walk and demand a definite preference win at gap four. Both windows have 12 steps. Each end sees the walk through offset seven at least, so both endpoints used in the overlap counts of Section 3 are visible in each orientation.

Consider the start. At the finish use reversed time, reversed arrows and the guards in reverse order. The function `load_end` counts the visible neighbours of $w$ other than $v_i$, giving $m$, and those later than $i$, giving $l$. Reject $l>1$. For the moment suppose $w,z$ are off $W$ and there are no **unseen later neighbours** of $w$ in this orientation at either end. Then $x$ also lies off $W$. Indeed a hidden occurrence later than the window would be a later neighbour of $w$, and one earlier than the window would be a later neighbour of $z$ in reversed time. Section 6 corrects the other cases.

To bound the triple factors, count possible finishes through each neighbour $u$ of $w$ at gaps $3,5,7,9$. Ignore preference for this upper count. If the last position is outside the window, allow it when $u$ is within one plus the number of missing steps of the last visible vertex. For $u\ne x$ omit $u$ on the visible walk. For $u=x$, let $o$ count visible neighbours of $x$ with indices $\le i+1$. None can be a finish.

* If $l=0$, a retained triple from this start cannot have gap above nine. A long finish would have a mark from a short triple through the same middle, necessarily from a later neighbour of $w$. Thus for $u=x$ take $c$ to be the count of possible short finishes capped by $4-o$. For the other $u$ use one factor $1-p^2$ per possible finish, capping their total count at eight since there are at most two actual choices per gap.
* If $l=1$, a particular middle can contribute only if this row has a short mark. For $u=x$ take $c=4-o$ if there is any possible short finish and zero otherwise. For every other $u$ with at least one possible short finish use a factor $q+p q^5$ to cover the whole group.

These rules give lower bounds on the factors for the non-compulsory conditions. A hidden **earlier** neighbour adds just one compulsory closure to $m$ at this end. It can only remove other off-walk choices in these bounds. Its effect is handled in Section 6.

`END_PRICE` stores $\lfloor 2^{23}G\rfloor$ with $a=q^l(q+p q^5)^v(1-p^2)^e$. The five indices are $m,l,c,v,e$. The table `ORDER` stores $\lfloor 2^{23}I(M_4,T_4-M_4)\rfloor$, indexed by $M_4,T_4$. Start with $\lfloor Lp^4\rfloor$, multiply by both end entries and floor after dividing by $2^{46}$. Multiply by the order entry and floor after dividing by $2^{23}$. This is `price_four`. All roundings here decrease the payment.

### Limiting and recovering four-edge payments

On a proposed leg, `load_end` also bounds all the earlier pair and triple payments at gaps through seven. The earlier endpoints are visible. For pairs count all the contacts at offsets $2,4,6$. For triples count all the choices at offsets $3,5,7$, excluding a site only where the earlier route's own guard and the current window both see it. No preference losses are presumed. With $u,v$ these two counts, pay only if

$$
F_2(u)+F_3(v)+D_4\le M,\qquad
F_3(v)+\lceil D_4/(1-\delta)\rceil\le N.
$$

For a fixed gap and leg all candidates use the same window. At gap four allocate capacity $D_4$, and at gap six deduct an upper bound on the amount at gap four. For each leg group sum the raw charges to get $V$. If the available capacity is $d$, multiply each charge by $\min(1,d/\max(1,V))$ and round down. Use the smaller of the two leg results. The sums therefore fit on both legs. This completes the induction on the three limits.

The upper bound `exposed` is needed in this induction and in the refunds below. Fix a leg and gap, keep only the intersection with the original pricing window, and enumerate all possible completions of the four-edge route. Its endpoints are available at every call. Exclude visible coincidences, definite preference losses at gap four and known violations of the later-neighbour limit. Every paid candidate in the role survives. Use only compulsory and later contacts visible in this intersection. For $c$, count only visible adjacencies of $x$ to the four potential short finishes. Even in the $l=1$ branch a positive visible count triggered the full allowance and cannot exceed $4-o$. Ignore the other groups.

In `overlap` use only the available endpoints among offsets four and six. The present route is still included in both directions, so subtraction of this one route is valid. Dropping an endpoint can only lower the total and double counts used by the original calculation. The bound $I$ decreases in either of those counts when the other is fixed. All these changes thus **increase** the rounded estimate of what might have been paid. Sum it and cap at $D_4$. This is an upper bound on the provisional payment even if the candidate is false.

## 5. Where a false route gets its payment

If an apparent interior vertex occurs on $W$ outside the guarded window, the route may contribute nothing to the true charge. Its provisional payment then has to be removed or covered by another true charge. These deductions are called refunds. Extra deductions always weaken the final bound and are safe.

### Chord roles

For a pair, a middle point later than $j$ gives a forward chord at the first leg. A point earlier than $i$ gives one at the last leg. For the other two kinds of route the analogous **forward roles** occur when $w$ is later than $j$ or $z$ earlier than $i$. The chord contains the route interval. A **reverse role** occurs if $w$ is earlier than $i$ or $z$ later than $j$. Its interval abuts the route interval. All these contacts give chords because the guards exclude immediate neighbours in reverse roles. Only the forward arc of a chord is known to be closed, so its charge has to cover the reverse roles too.

Pay a forward role in full. Pay a reverse four-edge role in full. For a reverse triple let $h$ denote the chord gap and $n=h+g$ the combined span. Pay it in full if $n\le14$. If $n\ge16$, pay a fraction $1-d$ from the chord and use the rule below for the remaining share $d\le1/2$. These spans are even. If both interiors of a triple are on the walk, either a forward role suffices or two reverse roles together suffice. For four-edge routes with $w,z$ both off the walk, see Section 6.

### A reverse triple can leave a true pair

Consider just one reverse role with $n\ge16$ and the other interior point off the walk. For example, if $w=v_a$ with $a<i$, removing the reverse leg gives the true pair $v_a\to z\to v_j$ of gap $n$. Its two legs each have $E$ units reserved by Section 3. Charge this triple's share $d$ to the end with the surviving outer leg, here $z\to v_j$.

For this pair and this end, all such triples have the same surviving leg and middle arc. The possible chord lengths are $h=n-g$ for $g=3,5,7,9$. They are at least seven and differ by at most six. Orient the chord segment $A_0,\ldots,A_h$ starting at the walk site used as an interior point of the triple. For the example, $A_0=v_a$ and $A_h=v_i$. The other end of the pair works in reversed time.

* Use $d=\delta$ for $h=7$ and $h\ge17$.
* For $h=9,11,13,15$ check the odd positions from $\max(7,h-6)$ through $h-2$. If any is adjacent to $A_0$, use $d=0$. Otherwise use $d=d_h$ defined below. This test is `crowded`.

Among the four lengths from 9 through 15 at most one can use a positive share for this fixed pair and end. A smaller participating length would force the adjacency test at the larger one. In particular a participating 7 rules out all such positive shares. If every effective share is at most $\delta$, the payments sum to at most $N$ on the surviving leg, so their shares use at most $\delta N=E$.

For the remaining case suppose length $h$ has the positive special share. Every other participating length is larger. Of these, only lengths $\ge17$ need a share. If there are $t$ of them, then $t\le(h-9)/2$ since $n\le h+9$ and their largest length is at most $n-3$. In decreasing order of chord length these are the first $t$ users, with shorter triple gaps.

A user preceded by $s$ such users counted at least $s$ earlier triples through the same middle on its surviving leg. On the opposite leg the fixed on-walk interior site is adjacent to all $s$ intervening starts (or finishes in reverse time). At most one of these pair contacts can fail the preference test at gap two. The original guarded window sees these endpoints and cannot see the fixed interior site. Hence a valid upper price for that user is

$$
B_s=\texttt{PRICE}[3][\max(0,s-1),0,0,0,s,s].
$$

The symmetry of the two legs permits the same bound in the reverse orientation. Extra users with zero share can only reduce the price. In order $s=0,1,2,3$ the entries are $122786,95453,58674,28966$. The code takes

$$
d_h=\min\left(\frac12,\ \min_{0\le t\le(h-9)/2}
\frac{E-\delta\sum_{s<t}B_s}{B_t}\right)
$$

and checks $d_h\ge\delta$. Hence $\delta\sum_{s<t}B_s+d_h B_t\le E$ for every possible $t$. This proves the per-end reserve even when several false triples depend on one true pair.

## 6. Computing the refunds in short windows

A chord can support a forward first-leg role and a forward last-leg role, each at most $M$. In either reverse role the bound for a share $\delta$ is

$$
(1-\delta)S_3+S_4\le N-E.
$$

For $h\ge17$ leave the whole chord out of the local sum. It covers all four roles because $2(M+N-E)=2616634 \le C$. Section 7 uses part of the unused forward capacity at $h=17$. For $3\le h\le15$ start with $C$ and deduct the following amounts.

### Forward and reverse refunds for the shorter routes

**Forward.** In each time direction `chords` puts the far chord vertex in the interior next to the near end. Try every smaller gap for which the far vertex lies beyond the guard. For a pair check adjacency to the other endpoint. For a triple try common neighbours of that endpoint and the far vertex, excluding visible guard violations. Reject definite preference losses where the prefix is available. Every paid false candidate in the role passes these tests. For $a$ possible pairs and $b$ possible triples deduct the minimum of $M$, $F_2(a)+F_3(b)$ and the sum of individual upper bounds. The four-edge forward roles are counted separately below.

**Reverse.** For $h=9,11,13,15$, `short_reserve` at each orientation must cover $(1-d)S_3+S_4$. When the adjacency test gives $d=0$ deduct $N$. Otherwise use $d=d_h$ and deduct

$$
\left\lceil(1-d)N+(d-\delta)\frac{D_4}{1-\delta}\right\rceil .
$$

Indeed, substituting $S_3\le N-S_4/(1-\delta)$ leaves an affine expression in $S_4$ maximized at $D_4$ for $d\ge\delta$. This also covers the full four-edge part. For combined intervals $n\le14$ the formula uses the same $d$ for the initial fraction and `reverse_refunds` deducts the remaining $d$ times the triple payment upper bound. For $h\le7$ there was no flat deduction, so the routine deducts the full amount at these short combined intervals.

To see the enumeration, orient the combined interval so the triple comes first. The point at $g$ must be adjacent to the point at $n$. The other interior vertex must be a common neighbour of positions 0 and $n$. Test the guard and any available preference, and use `refund` on the triple segment. An interior point inside the guard is impossible. If the common neighbour is on the visible chord segment outside the guard, the other leg already gets a full forward refund. Thus the code can omit every common neighbour on the combined interval. The same argument applies in the other orientation. All fractional refunds round upwards.

**The remaining split $7+9$.** With $h\le7$ only $h=7,g=9$ can give $n>14$. Orient this interval $Y_0,\ldots,Y_{16}$ with the chord first. The triple connects $Y_7$ to $Y_{16}$ through $Y_0$ and a site $z$. Use either time orientation. `projected_refund` sees only through $Y_{14}$.

* Require $Y_0$ adjacent to $Y_7$ and $d(Y_0,Y_{14})\le4$. Count neighbours $z$ of $Y_0$ within distance three of $Y_{14}$, excluding visible sites as above. At most two can be actual choices because $z$ must neighbour $Y_{16}$ as well.
* At the leg joining $Y_7$ to $Y_0$, count contacts of $Y_0$ with $Y_9,Y_{11},Y_{13}$. For $Y_9$ in forward time the pricing prefix at $Y_7$ had two steps, so a possible win using just those two suffices. In reverse time the test is at $Y_9$ with five preceding moves visible. Require a definite win in that case.
* Let $u$ be this lower bound on the original pair count. Reserve the raw triple price with $(u,0,0)$ on this leg and zero on the opposite leg for a first possible choice. For a second reserve the price with $(u,1,0)$ here, since whichever came second counted the other on this leg. Multiply the sum by $1-\delta$ and round upwards.

The projection can issue a refund even when the last two steps never complete the configuration. This only lowers $S$.

### Refunds for four-edge routes

The following deductions are made by `four_refunds`. In the start orientation let $g$ be 4 or 6 with guards $l,r$. The finish orientation exchanges the guards and reads the walk backwards. The function `exposed` always checks the preference in the original time direction.

**An outer interior site is on the walk.** If $w$ is later than the window, the first leg is a forward chord of gap $n>g+r$. Up to 15 use the upper bound `exposed` at each possible gap, sum and cap at $D_4$ for this leg. Beyond 15 the $M$ reserve already covers it. If $w$ is earlier, the reverse chord gap $h$ exceeds $l$. For $h\le7$ take the combined interval of length $h+g\le13$, check the chord at its first $h$ steps and use `exposed` from position $h$. For $h\ge9$ the reverse reserves already include these payments. One role suffices if both $w,z$ are on the walk.

**The points $w,z$ are off the walk.** For each hidden walk neighbour $v_t$ of $w$, meaning $t<i-l$ or $t>j+r$, use the pair from $v_i$ to $v_t$ through $w$, in increasing time order. Its even gap $a=|t-i|$ is at least four. It is therefore a true pair without any preference condition. Use the same rule at $z$ in reversed time.

* If the contact is later in the oriented segment, refund the full provisional payment. The later-neighbour restriction or the rule for long triples could have failed. A hidden occurrence of $x$ itself always gives such a contact at one end.
* For an earlier contact refund a fraction $p$ of the payment. In the absence of later hidden contacts, the only extra cost is a compulsory closure per earlier contact, by Section 4. If there are $k$ such closures altogether, their multiplier is $q^k\ge 1-kp$. This also justifies charging the fractions to the **rounded, capped** payment. Before the missing factors it is already a lower bound. The case $kp\ge1$ needs no positive charge.

At either endpoint of a fixed pair, roles looking towards the other endpoint use at most $D_4$ in total. Roles looking away use at most $pD_4$. For $a\ge16$ these are covered by

$$
H_4=D_4+\lceil pD_4\rceil=50440
$$

per endpoint, separate from the $E$ for triples. Thus one long pair can support both uses at once.

For $a\le14$ make explicit local deductions. Enumerate the common neighbours of the two contact sites and exclude any on the visible walk. No off-walk $w$ is lost. For a later contact, the interval of length $a$ contains both route endpoints. Sum `exposed` over $g$ with $a>g+r$ and cap at $D_4$. For an earlier contact with $a>l$ and $a+g\le12$ use the combined interval of length $a+g$. Find the common neighbours of positions 0 and $a$, put the leg at position $a$ and deduct the corresponding upper bound times $p$, rounded up. For the other earlier contacts ($a+g>12$) just reserve $\lceil pD_4\rceil$ once per such endpoint and direction at length $a$ if any gap qualifies. The shared cap justifies this last deduction. No separate test at length four is needed since an earlier contact at distance four always has $a+g\le12$.

The deductions can cover more than one explanation of a false route. Each deduction decreases the claimed charge. The argument requires only that every overpayment is covered. `incremental_cost` assigns each payment and deduction to the end of its own test window.

## 7. Two extra charges after a point leaves memory

Write a segment starting at the point in question as $Y_0,Y_1,\ldots$. For a proposed interior neighbour $w$ of one end, in the direction into the segment, sum the numbers of common neighbours of $w$ and the sites at offsets $3,5,7,9$. Use zero unless the distance is two. At distance two the number is one for an axial difference and two otherwise. Round the sum up to the next member of $(0,1,2,4,8)$, allowing equality. Denote this bound by $t$. Even ignoring guard and preference exclusions it bounds the number of triples using that leg. We only use this interpretation when the candidate interior differs from those opposite endpoints, as it must in the cases below.

### Pairs across 16 steps

Consider a common neighbour $w$ of $Y_0,Y_{16}$. Reject $Y_1,Y_{15}$. Let $u$ count the contacts of $w$ with $Y_2,Y_4,\ldots,Y_{14}$, a contact meaning adjacency. Pay only if $u\le1$. Then $w$ lies outside the segment, since any other odd position would have two contacts. Write $t,t'$ for the above bounds from the two ends. Write $P_2((u,t),(u,t'))$ for the integer pair price with these pair and triple counts and no shared-middle counts.

The extra charge in `FAR_PAIR` is

$$
K(u,t,t')=\min\{P_2((u,t),(u,t'))-2(E+H_4),\ M-D_4-N-F_2(u)\}.
$$

The table checks nonnegativity. If $w$ is outside the whole walk, the true pair price covers this in addition to its $2(E+H_4)$ reserve. Both predecessor counts are at most one, so both outgoing transfers vanish. Indeed there are at most $u$ earlier pairs at either leg. If $w$ is on the walk elsewhere, the pair uses a forward chord of gap at least 17. There is only one gap-16 pair for that directed leg in this role. All shorter provisional pairs in the role have their remaining endpoint among the $u$ contacts. With the other routes they cost at most $F_2(u)+N+D_4$. Thus even this false payment fits in the same $M$.

### Chords across 17 steps

For the chord $Y_0\to Y_{17}$ consider its two forward roles separately. For the first role use $w=Y_{17}$ and work from $Y_0$. For the last use $w=Y_0$ and work backwards from $Y_{17}$. Only when $w$ has **no** contacts at even offsets 2 through 14 from the chosen end, allow

$$
J(t)=M-D_4-F_3(t)-\max_{t'} K(0,t,t').
$$

There are no shorter provisional pairs in that role, the four-edge routes cost at most $D_4$, the triples at most $F_3(t)$, and the last term reserves for the only possible false gap-16 pair. That pair would have $u=0$ by the very same contact test. The table checks symmetry of $K(0,t,t')$ and nonnegativity of $J$. If a contact is present, charge zero extra here.

Together with Section 6 this proves (1) with the local charges plus any subset of these extra charges, taken at most once each. On one step at most two 16-pairs and two 17-chord roles can finish. Their total $c$ is bounded by

$$
B_* = 2(\max K + \max J)=2(391623+578754)=1940754.
$$

### What is stored

`contact_data` uses one byte per neighbour direction, split into two four-bit codes. In both codes the remainder modulo five indexes the five possible triple bounds.

* At the start keep contacts only through step 12. The quotient by five counts zero or one contact. The value 10 disallows the direction if there are two or more, or the neighbour is $Y_1$.
* At the finish look back through at most 14 steps. The quotient is zero for no contacts, one for some but none at offset two, and two for contact at offset two. For a 16-pair, that last bit of information supplies the missing test at $Y_{14}$. The omitted immediate reversal excludes $Y_{15}$.
* For the first role at 17, the missing $Y_{14}$ test is adjacency of the current endpoint to the site three moves back, kept in a seventh byte. For the last role an unseen contact at offset 14 is impossible. It would give endpoint distance two over 14 steps, so that suffix would be retained by the next section.

The head information is available when the site drops from memory. Along a shortest continuation towards that site every used coordinate moves only towards it. A possible neighbour of the site on this continuation has a fixed sign on its axis. `head_axes` picks the code for that sign on each live axis. An axis with zero separation never contributes. `rotate_headers` carries these three codes with the permutation of axes at each move. At distance two each choice of a move towards the site gives a possible pair centre, with its start code on the axis of the **remaining** step. At distance one the head code is on the axis of the step to the site. These are the two table lookups in `returns`.

## 8. The finite transfer

Use the longest suffix with length $l$ in steps satisfying one of these rules.

* $l\le12$.
* $l\le15$ and $l+$ endpoint distance $\le17$.
* $l=13$, the endpoint distance is five and site 7 is adjacent to site 0 or at distance two from site 13.

Eligibility survives deletion of either end step. This follows from the triangle inequality for the second rule and the 12-step cutoff for the exception. Therefore a forgotten site never needs to re-enter a word. Reject any move onto a remembered point. Every simple path is still allowed.

All local charges and deductions can be evaluated on a retained prefix plus the next move. Up to length 13 this is automatic. A chord up to length 15 has distance one. A length-14 reverse triple deduction or a length-14 hidden-contact deduction for a four-edge route has endpoint distance two. The only four-edge deductions of length 15 come from a forward chord. The remaining four-edge windows use at most 13 steps. A pair-pricing window of length 14 has distance at most three over its 13-step prefix, and the length-15 one has distance two over its 14-step prefix. For the projection the 14-step distance is at most four, so the 13-step prefix has distance at most five. In the distance-five case, in one orientation sites 0 and 7 are adjacent. In the other, chronological sites 7 and 13 are distinct neighbours of site 14 and hence at distance two. This explains the exception in the retention rule.

Normalize each word by scanning from the newest step backwards. Assign axes in order of first occurrence, with each first sign positive. The newest step is $+x$. On appending a step bring its axis to the front, orient it positively and preserve the relative order and signs of the others. Removing the oldest step requires no relabelling of the other steps. One may carry unused axes in the frame as well. This gives a consistent interpretation of offsets to forgotten points. The six directions use codes $0,\ldots,5$ in opposite pairs. The five nonreversing choices are $0,2,3,4,5$.

`transfer` builds the words in increasing length. Row zero is a sentinel and row one the one-step word. For each extension inherit the destination and local cost from the suffix with the oldest step removed. Reject a landing at the oldest point separately. For a valid extension add exactly the terms requiring this full window, **even if the extension itself is too long to retain**. If eligible, create its new row. Otherwise keep the inherited destination. Prefix closure and deletion of the newest step give each normalized word one predecessor up to symmetry. Directions on unused axes need only one new representative, but each direction gets its own column and counts with its full multiplicity.

There are 18103793 rows with the sentinel and shorter prefixes. The active counts at lengths 12, 13, 14 and 15 are respectively 4162866, 4100215, 4156426 and 4566392. The program checks that the 16985899 active rows have no destinations outside the active set except the sentinel.


## 9. A positive function on histories

This step explains why looking past a word is legitimate. Ignoring a future return would weaken the bound. Subtracting its entire weight independently for every old point could subtract some walks twice.

Let $s$ be the current row. Each nonzero move $e$ to row $s_e$ has weight $w_e=A_e/D$ with $D=2^{28}$. Section 10 rounds this weight **up** from $p\exp(-c_{\rm local}/L)$, where $c_{\rm local}$ is the signed local increment through Section 6. The extra charges of Section 7 are kept separate. Vectors $v,h$ on the active rows have $v>0$ and $0\le h\le v$. Both vanish at the sentinel.

### Starting and following a target

When a move drops an old site, let its age be the number of steps since it was visited, including this move. The age is between 13 and 16. Write $k=18-\text{age}$. Start a target only if the new distance to the dropped site is exactly $k$. Continue it only on moves reducing the distance by one. It expires on reaching distance zero. Such a return would make the walk nonsimple.

There is **at most one target per $k$** at any time. The current time and $k$ specify the unique time when its site was visited. A step can start several different targets. At $k=2$ the segment has length 16 and at $k=1$ it has length 17. The code can then use the Section 7 charges. For example, a point dropped at age 13 and distance five can contribute at age 16 after three consecutive steps towards it. A move away makes the target expire, since it can no longer reach distance zero by age 18. Omitting a charge whose target is absent only weakens (1).

For a word of length $l$ the oldest point drops exactly when a nonzero destination has length at most $l$. This is the test `dest < hi` in `returns`. At that drop $k=17-l$. Other points dropped by this move are exactly the drops in the shorter suffix if the destination was inherited. Otherwise no point drops. The code therefore computes initial target values by length, inheriting their sum for the shorter suffix **before** multiplying by this row's weight. The same frame can be used on all common suffixes by keeping the order of unused axes. Only one value per row and move is needed during this construction.

### Allowances

Use shares $(\alpha_0,\ldots,\alpha_5)=(674,128,97,59,28,14)/1000$. They sum to one. Define $P_i(s)=\lfloor\alpha_i h(s)\rfloor$. Set

$$
H=\left\lceil\frac{2L^2}{2L-B_*}\right\rceil=11074660.
$$

For $0\le c\le B_*$ the Taylor bound gives

$$
1-\exp(-c/L) \ge (c/L)(1-c/(2L))\ge c/H. \tag{2}
$$

For one target let $I_k$ be the amount due immediately. At $k=1,2$ it is $\lfloor P_0(s)c_k/H\rfloor$ where $c_k$ is its extra chord or pair charge. At $k=3,4,5$ put $I_k=0$. At $k=0$, a forbidden return, put

$$
I_0=\left\lfloor P_0(s)(H-B_*)/H\right\rfloor.
$$

Even if a return coincides with other payments, all the immediate amounts together are at most $P_0(s)$. The bounds used here hold for the tables even on a nonsimple extension.

Use $R_0=0$ and recursively define the allowance for **future** effects of one target by

$$
R_k=\min\left(P_k(s),\ \sum_{e\ \text{towards the target}}
      \left\lfloor w_e (R_{k-1}+I_{k-1})(s_e)\right\rfloor\right).
$$

The child uses the transformed offset and codes. A zero destination contributes zero. The function `debt` inside `returns` returns $R_k+I_k$. At $k=1$ a direction requiring immediate reversal contributes nothing. At $k=2$ the centre test uses the two end sites even if the next move to the centre is blocked. Only the *future* term requires a nonzero continuation.

Let $Z_e$ be the sum of $R_k+I_k$ at the child for targets newly started by move $e$. Define the row correction computed as `loss` by

$$
E_s=\sum_e\lfloor w_e Z_e\rfloor.
$$

### Why the subtraction works

For a simple history $W$ ending in state $s$ define

$$
U(W)=v(s)-\sum_{\text{pending targets}} R_k.
$$

Immediate amounts are **not** subtracted here. Since each positive $k$ occurs at most once,

$$
v(s)\ge U(W)\ge v(s)-(1-\alpha_0)h(s)\ge\alpha_0 v(s)>0.
$$

In particular $U(W)\ge P_0(s)$. Consider a nonzero move and propagate all old and new targets to its child.

* If the child is simple, let $c$ be the sum of the extra charges due there. By (2), $(1-e^{-c/L})U(We)$ covers the sum of the immediate amounts. Thus the unweighted difference $v(s_e)-e^{-c/L}U(We)$ covers **all** the child values $R_k+I_k$.
* If the child is nonsimple, leave it out entirely. The available difference is $v(s_e)$. The future parts use at most $(1-\alpha_0)h(s_e)$ and all immediate amounts together use at most $\alpha_0h(s_e)$. This also covers a collision with an old point for which there was no target.

Multiply by the row weights and sum. Each old target is covered to at least its parent $R_k$ by the recursion. The new ones contribute at least $E_s$. Therefore if the finite comparison gives

$$
\sum_e w_e v(s_e)-E_s\le \rho v(s),\qquad 0<\rho<1, \tag{3}
$$

then

$$
\sum_{e:\,We\ {\rm simple}} w_e e^{-c(We)/L} U(We)
\le \rho v(s)-\sum R_k
\le \rho U(W).
$$

This proves contraction on complete simple histories although (3) only uses rows of length at most 15. No independence of the possible returns is assumed.


## 10. Arithmetic and conclusion

### Matrix weights

For a local charge $c_{\rm local}=10000a+b$ with $0\le b<10000$, compute upper bounds on $Dp\exp(-a/1000)$ and $D\exp(-b/L)$, rounding each upwards to an integer. Multiply, divide by $D$ and round upwards once more. This gives the integer weight $A_e$. For $\exp(-x)$ at $x\ge0$ use its degree-18 Taylor polynomial. At $x<0$ take the reciprocal of the positive degree-17 lower bound on $\exp(x)$. Taylor's remainder has the required sign in each case. The polynomials use exact fractions. The program checks the cost range and both factor ranges before using the tables.

### Integer ranges

* Positions are signed base-64 digits. Two sites of a window differ by at most 16 steps, and the extra neighbour probes keep each coordinate within 20. The three low-to-high positions represent $x+64y+4096z$. The return offsets stored in 16 bits have norm at most five. The 3-bit direction words use at most 45 bits. The temporary block recoding also fits in 64 bits.

* The row indices fit in signed 32 bits. Here are loose bounds for every local sum. Each chord contributes less than $3000000$ before refunds, and each of its four role limits is below $1100000$. There are seven chord lengths. The seven pair windows have at most two choices each. The four triple windows have at most twelve choices each. A single pair or triple is below $1000000$ before any cap. Each forward-role sum uses at most seven pairs and eight triples. For each even length 6 through 14 there are at most four splits into a reverse chord and a triple, two orientations and two common neighbours. The projection adds at most four individual bounds.
* Each four-edge window has at most $6\cdot6\cdot2=72$ choices by construction, with raw prices at most $\lfloor Lp^4\rfloor=28096$. For a fixed leg the sum in `exposed` has at most twelve such terms. At each of the ten refund lengths 6 through 15, allow two orientations, two gaps, two sorts of contact and two common neighbours per test, each amount at most $D_4$. These bounds, even added in absolute value to all the preceding local bounds, stay below $2^{31}$. The small contact counts stored in a signed byte are at most four.
* The largest product for `price_four` is at most $28096\cdot 2^{46}<2^{63}$, with division by $2^{46}$ before the priority multiplication. For the proportional allocation, a single entry is at most its group total, so the result before taking the minimum is at most $D_4$. Products for this calculation and for fractional refunds use signed 64 bits. For the latter, prices are below $10^6$ and the actual numerator and denominator are below $2^{43}$. Even after adding a denominator for upward rounding, $(10^6+1)2^{43}<2^{63}$. The scaled four-edge reserve in `charge` also fits since both factors are at most $10^6$.

* The two upward-rounded factors lie in $[1,D]$, so their product fits in signed 64 bits. The code checks $h<2^{31}$. A single target value is at most $h$, since its immediate and future shares fit within one. Products with a weight and sums over at most three approaching directions thus fit in 64 bits. So do products with $H$ or $B_*$ after the share division. A newly dropped point has $k=2,3,4,5$. All new values on one move sum to at most $(\alpha_2+\alpha_3+\alpha_4+\alpha_5+\alpha_0 B_*/H)h < h/2$. This justifies the signed 32-bit accumulation in `issued`. The program also checks the result is below $2^{30}$. Consequently the sum over five moves forming `loss` is below $5\cdot2^{30}$ and the final vector is checked with `loss` below $2^{32}$.
* The search checks $0<v<2^{32}$ on active rows before each product. The sentinel has value zero. Five products sum to less than $5\cdot2^{60}<2^{63}$. The final margin subtracts such a sum from the nonnegative $D(v+E_s)<2^{61}$. No floating-point computation is needed.

### Exact row test

Starting from $2^{29}$ on active rows, take 17 sweeps of the rounded matrix and set $h=\lfloor988v/1000\rfloor$. Compute the corrections once using this $h$. The next 105 sweeps divide the corrected sum by $D-62500$ and keep each component at least $h_s$. After sweeps 39, 60, 81 and 102, replace $v$ componentwise by $\max(h,v+120(v-v_{\rm previous}))$. This extrapolation shortens the search. A regular update before extrapolation is below $2^{36}$ in magnitude by the bounds above and $D-62500>2^{27}$. The extrapolation therefore fits in signed 64 bits. The program checks the allowed range again before the next product.

The search only supplies a candidate vector. Success depends on the following separate pass at the original $D$.

For every active row it computes

$$
m_s=D(v_s+E_s)-\sum_e A_e v(s_e),
\qquad b_*=\min_s\lfloor m_s/v_s\rfloor.
$$

The observed local cost range was $[-996535,12731374]$. The final vector ranged from 1 to 886140636. The minimum margin was 238421035 and $b_*=54900$, so (3) holds with

$$
\rho=1-b_*/D=\frac{67095139}{67108864}.
$$

### Exponential decay and thinning

At time 12 there are finitely many possible prefixes and no pending targets. The lower bound on $U$ is uniform since there are finitely many active states. Iterating Section 9 and summing the initial prefix weights therefore bounds the sum of (1) over all simple $m$-step paths by $C_0\rho^{m-12}$ for $m\ge12$, for a finite constant $C_0$. By the union bound this controls the event that any selected path of length $m$ exists.

For an open-arc probability $b\ge p$, choose one such path deterministically on that event. Keep each open arc independently with probability $p/b$. The resulting law is the one at $p$. With conditional probability $(p/b)^m$ the chosen path survives, and deletion cannot create a shorter or earlier competitor. Hence the event at $b$ has probability at most $C_0\rho^{-12}(\rho b/p)^m$.

A connection to the boundary at lattice distance $m$ implies a selected path of length at least $m$. Its prefix of length $m$ is selected too. A better prefix would improve the whole path by concatenation, deleting a cycle if necessary. Thus $\rho b<p$ rules out percolation. The program chooses $b=(\lceil Lp/\rho\rceil-1)/L$ and verifies

$$
b=\frac{230277}{1000000},\qquad
\frac{\rho b}{p}=\frac{15450467323503}{15450473758720}<1.
$$

For the upper end, [Gomes, Pereira and Sanchis, Theorem 2.1, page 4](https://arxiv.org/pdf/2106.10388#page=4) gives $p_c\le x$ where at $d=3$ their equation is $x^3-3x+1=0$ in $(0,1)$. See also [Yu and Wierman](https://doi.org/10.1017/jpr.2020.111). The polynomial is strictly decreasing there. Its negative value at $868241/2500000$ is checked exactly. The improvement in this submission is entirely on the lower side.

## Reproduction

Run `python -I run.py` with Python 3.12 and NumPy 2.2.6. The program builds the entire table in memory. No data file, random seed or network access is needed. Allow for machine-dependent timing and the 2 GiB limit in the [verification contract](https://lefttosolve.com/physics/verify). Diagnostics go to standard error. The final standard output line is

```json
{"interval": ["230277/1000000", "868241/2500000"]}
```

The comparison with `claim.json` checks reproducibility of the endpoints. The argument above connects the finite inequalities to the [infinite-lattice problem](https://lefttosolve.com/physics/p/cubic-lattice-bond-percolation-threshold).
