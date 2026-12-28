# Free-space compactness beyond first crossings

This is a second analytical argument for [the original claim](A6_CONSISTENCY_AND_STABILITY.md), submitted for independent review. It gives a one-sided splitting lemma, an open neighborhood of each record mass and a low-dimensional small-mass interval. No numerical stability hypothesis enters.

Let $A,b>0$, $d=1,2,3$, $X=H^2(\mathbb R^d;\mathbb C)$ or its subspace with Fourier support in the closed ball of radius $\Lambda$. Write
$$
F=\int c(|u|^2)|\Delta u|^2-2|\nabla u|^2+b|u|^4/2,\quad
c(r)=1+A/(1+r),\quad M=\|u\|_2^2,\quad
I(m)=\inf_{X,M=m}F,\quad J(m)=I(m)/m .
$$
Use $I(0)=0$, $q_0=(1+A)^{-1}$, $e_0=-q_0$ and $\Lambda>\sqrt{q_0}$ in the cutoff case. For the bulk trial assume also $\Lambda>\sqrt{q_s}$ as below.

## Theorem

If $0<b<2Aq_0^2$, put $r_s=\sqrt{2A/b}-1-A$, $q_s=1/c(r_s)$ and $e_s=-q_s+br_s/2$. For each $h\in(e_s,e_0)$ the first mass $m$ with $J(m)=h$ exists. **Every mass in some open interval containing m** has a smooth localized minimizer and every minimizing sequence there converges along a subsequence in $H^2$ after translations. In dimensions one and two this also holds for all sufficiently small positive masses. Localization here means finite norm and decay at infinity. No uniqueness, exponential rate, winding or exhaustive mass classification is asserted.

### Bounds and trials

The square identity follows from $2\Re\int\bar u\Delta u=-2\|\nabla u\|^2$. It bounds $F/M$ below by $\inf_{r\ge0}e(r)$ with $e(r)=-1/c(r)+br/2$. Differentiation gives the minimum above. At or above threshold $e(r)>e_0$ for $r>0$, excluding attainment because normalized Fourier packets concentrating near the shell approach $e_0$ at any fixed mass (their Fourier $L^1$ norm tends to zero). These packets give $I(m)\le e_0m$ throughout.

Below threshold, modulate a smooth ball cutoff of radius R, unit transition and height $\sqrt{r_s}$ at a carrier of squared length $q_s$. Bulk energy per norm tends to $e_s$ with boundary errors $O(R^{d-1})$ in both integrals. For spectral restriction apply a **smooth** multiplier supported inside the allowed ball and one near the carrier. After demodulation the rejected squared $H^2$ norm is bounded by a constant times the sum of squared first and second derivative norms of the envelope, hence $O(R^{d-1})$. The retained field and its Laplacian are uniformly bounded by convolution. The change in the quadratic derivative integrals with weight held fixed is $O(R^{d-1/2})$ by Cauchy–Schwarz. The weight change costs at most $C\|u-\tilde u\|_2\||\Delta u|^2\|_2$ using the original field, also $O(R^{d-1/2})$. The quartic follows by the same estimate with cubic factors. No uniform sharp-projection bound on $L^\infty$ is needed.

Since $q^2-2q\ge q^2/2-2$, near minimizers have $\|u\|_{H^2}^2\le C m$ for error at most $m$. Scaling by $\sqrt{s/m}$ thus gives uniformly bounded first and second energy derivatives in s on compact positive mass ranges. Comparing infima both ways gives local Lipschitz continuity. At zero the nonlinear remainder from the quadratic functional is bounded by $C\|u\|_\infty^2(\|\Delta u\|_2^2+M)=O(m^2)$ on these trials. Hence $J(0+)=e_0$. First crossings follow by continuity. There $I(t)>ht$ for $0<t<m$, so every proper split costs strictly more.

### Compactness whenever J is below dilution and every proper split is strict

If the maximum amplitude vanishes the nonlinear remainder vanishes, contradicting $J<e_0$. Even local mass vanishing is excluded by the uniform Hölder bound of any order $0<\alpha<\min(1,2-d/2)$. Translate a point of large amplitude to zero. Pass to a subsequence weakly in X and locally strongly in $C^0,H^1$ with nonzero limit v. Set $w_j=u_j-v$, $t=M(v)$. Quadratic norms split by weak convergence and fourth powers by local convergence and Hölder on the tail of v. With $c_j=c(|u_j|^2)$,
$$
\int c_j|\Delta u_j|^2=\int c(|v|^2)|\Delta v|^2+
\int c_j|\Delta w_j|^2+o(1)
$$
by dominated convergence on $c_j\Delta v$ and weak convergence of $\Delta w_j$.

**Why a lower bound suffices.** Replacing $c_j$ globally by $c(|w_j|^2)$ in the last integral can fail. For example $w_j=j^{-2}\phi(x)e^{ijx_1}$ on a smooth compact patch where v is nonzero has a nonvanishing limiting defect $\int(c(|v|^2)-c(0))|\phi|^2$. For uncut X take $0\le\chi_R\le1$ zero inside R and one beyond 2R with scaled bounded derivatives. At fixed R, $\Delta(\chi_Rw_j)-\chi_R\Delta w_j\to0$ in $L^2$. Mass, gradient and quartic integrals change by $o_j(1)$. On the annulus $w_j\to0$ uniformly, and outside it the coefficient error is bounded by $C\sup_{|x|>R}|v|$. Dropping the nonnegative interior energy therefore gives
$$
F(u_j)\ge F(v)+I(M(\chi_Rw_j))-C\sup_{|x|>R}|v|-o_j(1).
$$
First take the lower limit in j and then send R to infinity using $H^2\subset C_0$. In cutoff X keep $w_j$ intact since it is bounded in $H^3$ and locally strongly convergent in $H^2$. The same tail estimate works. Thus $I(m)\ge F(v)+I(m-t)$ in either space. Strictness forces $t=m$. Interpolation gives strong $H^1$ and the energy identity then forces $\|\Delta w_j\|_2\to0$ since $c_j\ge1$ and $F(v)\ge I(m)$. Conversely a split at equality gives a noncompact minimizing sequence by separating two near minimizers arbitrarily far, using density of smooth rapidly decreasing trials (smooth Fourier support inside the ball for cutoff X), then normalizing. This separation also proves ordinary subadditivity.

### Open intervals, including the endpoint-split issue

Continuity alone gives no uniform split gap near zero. At a record m every minimizer v has
$$
D(v)=\left.\partial_s F(\sqrt{s/m}v)\right|_{s=m}\le h<e_0 ,
$$
since the trial lies strictly above $hs$ to the left and touches at m. Suppose strict splitting fails at $m_j\to m$. By continuity the smaller split $s_j$ must tend to zero. Choose trials $v_j$ at $m_j-s_j$ with error $o(s_j)$. Their rescalings to m minimize asymptotically, hence converge modulo translations by the preceding proof. Continuity of the amplitude derivative and the uniform Taylor bound give
$$
I(m_j)\le I(m_j-s_j)+(h+o(1))s_j
< I(m_j-s_j)+I(s_j)
$$
eventually, a contradiction. Below-dilution persists by continuity. The argument works more generally at any compact mass where all minimizing multipliers are strictly below $e_0$.

### Additional small-mass result

For $d<3$ use a smooth band-limited normalized envelope at carrier $\sqrt{q_0}e_1$ with longitudinal inverse width $\epsilon^2$, transverse inverse widths $\epsilon$ and squared amplitude factor $m\epsilon^{d+1}$. Put $D=(1+A)\|(\Delta+q_0)u\|_2^2$. Then $D=O(m\epsilon^4)$ and the nonlinear correction is
$(b/2-Aq_0^2+o(1))m^2\epsilon^{d+1}\|\phi\|_4^4$
by substitution in rescaled variables. Thus $J(m)<e_0$ for every fixed m in these dimensions.

For near minimizers of small mass t in any of the three dimensions, $0<D\le Ct$ and
$\|u\|_\infty^2\le C\sqrt{tD}$. Indeed apply Fourier Cauchy–Schwarz with weight $\delta^2+(|k|^2-q_0)^2$, $\delta=\sqrt{D/t}$. Its reciprocal integrates to at most $C/\delta$ by splitting near the regular sphere and its complement (integrable fourth-power tail). For $1\le a\le2$, exact subtraction gives, with $r=|u|^2$,
$$
F(\sqrt a u)/a-aF(u)+(a-1)e_0t
=(a-1)\left[-D+Aa\int\frac{r^2|\Delta u|^2}{(1+r)(1+ar)}\right].
$$
The positive correction inside brackets is at most $Ct^2D$. Taking infima by a minimizing sequence gives $J(at)-e_0\le a(J(t)-e_0)$ uniformly for sufficiently small t. Iterate by factors at most two. Whenever $J(m)<e_0$ at sufficiently small m, all smaller t have $J(t)>J(m)$, including those at dilution. This proves the interval claim. In dimension three the packet powers tie and this reasoning alone supplies no small-mass binding.

### Regularity

The real differential on X gives $G=\nu u$ in the uncut space, with $G$ as in [the derivation](A6_FOUNDATIONAL_DERIVATION.md), or its projected identity. Band limitation gives all Sobolev orders. Otherwise $P=c\Delta u$ satisfies
$(1-\Delta)P=P+2\Delta u-\nu u+c'|\Delta u|^2u+b|u|^2u$.
The right side lies in $L^2+L^1$. The Bessel kernel belongs to $L^{8/3}\cap L^2$ for these dimensions (worst singularity $1/|x|$ in three dimensions, exponential tail). The $L^2$ source gains two derivatives. Thus $P,\Delta u\in L^{8/3}$, upgrading the square term to $L^{4/3}$. Young with the $L^2$ kernel gives $P,\Delta u\in L^4$, hence $P\in H^2$. Inversion of c in the unitized $H^2$ algebra gives $u\in H^4$. At $u\in H^s$, integer $s\ge4$, the same equation gives $P\in H^s$, hence $u\in H^{s+2}$. This proves smoothness.
