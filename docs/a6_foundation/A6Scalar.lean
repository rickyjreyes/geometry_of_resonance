import Std

/- Denominator-cleared polynomial identities. No PDE hypotheses. -/
namespace A6Referee
variable {R : Type} [Lean.Grind.CommRing R]

-- Sum for both real components with r = |u|² and f = component of Δu.
theorem residual (A q r u f : R) (hq : (1+A)*q=1) :
    (1+r+A)*f^2 + (1+r)*(2*u*f+q*u^2) =
    (1+r)*(f+q*u)^2 + A*(f+q*(1+r)*u)^2 - A*q^2*r*(1+r)*u^2 := by
  grind

-- m = |u|², Q = -2 Im(conj u p). Multiply the velocity identity by 4m².
theorem chargeSquare (a b c d m Q : R)
    (hm : m=a^2+b^2) (hQ : Q=2*(b*c-a*d)) :
    4*m^2*(c^2+d^2)=(2*m*c-Q*b)^2+(2*m*d+Q*a)^2+m*Q^2 := by
  grind

theorem chargeInterval (w s m x : R) :
    (x-2*m*(w-s))*(x-2*m*(w+s)) =
      4*m^2*(w^2-s^2)+x^2-4*m*w*x := by grind

-- Proportional charges y=xt/m and x-y. Clear denominators.
theorem splitCost (x m t : R) :
    (x*t)^2*(m-t)+(x*(m-t))^2*t=x^2*t*(m-t)*m := by grind

theorem leftSlope (x y : R) : (x+y)^2-x^2=y*(2*x+y) := by grind

theorem radialWork (v w : R) : (v+w)^2-v^2-2*v*w=w^2 := by grind
end A6Referee

#print axioms A6Referee.residual
#print axioms A6Referee.chargeSquare
#print axioms A6Referee.chargeInterval
#print axioms A6Referee.splitCost
#print axioms A6Referee.leftSlope
#print axioms A6Referee.radialWork
