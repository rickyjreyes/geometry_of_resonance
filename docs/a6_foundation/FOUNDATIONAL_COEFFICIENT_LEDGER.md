# Coefficient ledger

Let $U,L,T,E$ denote units of field amplitude, length, time and integrated energy in three dimensions. All spatial terms below have density unit $E/L^3$. The source is P09 (3–10) with spectral (43–45) notation. Equal letters in S004 imply no coefficient identification.

| Quantity | Units | Status and restriction |
|---|---|---|
| $\psi,\delta$ | $U$ | complex scalar and positive regularization amplitude, chosen |
| $a_4$ | $EL/U^2$ | positive high-frequency stiffness, PFF matching |
| $a_2$ | $E/(U^2L)$ | positive magnitude of negative gradient term, PFF matching |
| $\beta_F$ | $E/(U^4L^3)$ | positive quartic saturation, independent of observable exponent |
| $\kappa_r$ | $EL$ | positive reciprocal feedback strength introduced by closure |
| $M_N$ | $U^2L^3$ | fixed input for variation, conserved in first-order dynamics |
| $\chi,\eta$ | $ET^2/(U^2L^3),ET/(U^2L^3)$ | positive wave kinetic and first-order symplectic coefficients respectively, independent choices |
| $\mu$ | $E/(U^2L^3)$ | coefficient of added norm in wave potential, independent |

Change variables using $k_s^2=a_2/(2a_4)$ and $\psi=\delta u$. The volume factor is $k_s^{-3}$. Hence $E_s=a_4\delta^2 k_s$, $M_s=\delta^2 k_s^{-3}$, $A=\kappa_r/(a_4\delta^2)$, $b=4\beta_F\delta^2 a_4/a_2^2$. The two time units are $\sqrt{\chi M_s/E_s}$ and $\eta M_s/E_s$. The wave offset $m_2=\mu M_s/E_s$ is dimensionless. The quadratic physical wave frequency squared is
$$
\frac{a_4+\kappa_r/\delta^2}{\chi}
\left(|k|^2-\frac{a_2}{2(a_4+\kappa_r/\delta^2)}\right)^2+
\frac{\mu-a_2^2/[4(a_4+\kappa_r/\delta^2)]}{\chi}.
$$
Thus Eq. (504)'s gap includes a subtraction. Its fourth-order spatial coefficient is a squared quantity with units $L^4/T^2$. The bare P09 (11) scale and the full dilute minimum differ by $\sqrt{1+A}$ in wavenumber.

Strict improvement over dilution at some norm requires and, by the trial argument, is implied by
$\kappa_r a_2^2>2\beta_F(a_4\delta^2+\kappa_r)^2$. It selects a region, not SI numbers. For $A=4,b=0.1$, the threshold is $0.32$, the vacuum gap needs $m_2>0.2$ for strict positivity and the free-space global energy bound needs $m_2\ge 1-\sqrt{0.8}+0.25$. These different thresholds leave a region of locally stable linear vacuum with lower-energy large packets.

The second-order branch needs $m_2=-\nu$ for neutral nonzero stationary fields. This fixes a multiplier given an offset. It need not uniquely determine a profile. A bending-energy identification would additionally require $\pi B_{\rm phys}=\hbar c_{\rm light}$ with $B_{\rm phys}$ in energy times length and an admissible inertial tensor. No such input is fixed by the above rescaling.

