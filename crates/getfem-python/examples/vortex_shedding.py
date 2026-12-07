#!/usr/bin/env python3
"""Vortex shedding behind a cylinder, with GetFEM-rs: the DFG benchmark 2D-2
of Schaefer and Turek (1996). A channel 2.2 x 0.41 with a cylinder of
diameter D = 0.1 at (0.2, 0.2) (gmsh, curved P2 triangles), the parabolic
inflow of maximum Um = 1.5 (mean U = 1), no slip on the walls and the
cylinder, do nothing at the outflow; nu = 1e-3, Re = U D / nu = 100.
Incompressible Navier-Stokes, Taylor-Hood P2/P1, BDF2 in time (backward
Euler at the first step) written as GWFL terms, Newton at each step. Drag
and lift from the cylinder's Dirichlet multiplier (the traction on it):
cD = 2 F_x / (U^2 D), cL = 2 F_y / (U^2 D). Prints t, cD, cL every 20
steps, then the extrema of cD and cL and the Strouhal number St = D / (U T)
over the last 2 s against FeatFlow's reference (Q2/P1disc, level 6,
Crank-Nicolson, dt = 1/200, the DFG benchmark pages of TU Dortmund);
writes vortex_shedding_<step>.vtu (velocity, pressure, vorticity) over the
last period."""
import os

import numpy as np

import getfem_rs as gf

nu = 1e-3; Um = 1.5; H = 0.41; D = 0.1; U = 2*Um/3  # U: mean inflow
dt = 0.005; T = 8.                                 # time step, end
FLUID, WALLS, OUTFLOW, CYLINDER = 1, 10, 11, 20    # the file's physical tags

m = gf.Mesh("import", "gmsh", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "../../../data/examples/cylinder.msh"))
m.transform([[1, 0, 0], [0, 1, 0]])  # the file's mesh in the plane z = 0, made 2D
mfu = gf.MeshFem(m, 2); mfu.set_classical_finite_element(2)
mfp = gf.MeshFem(m, 1); mfp.set_classical_finite_element(1)
mim = gf.MeshIm(m, 6)

md = gf.Model()
md.add_fem_variable("u", mfu)
md.add_fem_variable("p", mfp)
md.add_fem_data("u1", mfu)  # u at the previous steps
md.add_fem_data("u2", mfu)
for k, v in [("nu", nu), ("Um", Um), ("H", H), ("dt", dt),
             ("a0", 1.), ("a1", 1.), ("a2", 0.)]:  # backward Euler first
  md.add_initialized_data(k, v)
md.add_linear_term(mim, "nu*Grad_u:Grad_Test_u - p*Div_Test_u + Div_u*Test_p")
md.add_nonlinear_term(mim, "((a0*u - a1*u1 + a2*u2)/dt + Grad_u*u).Test_u")
md.add_Dirichlet_condition_with_multiplier(mim, "u", mfu, WALLS,
                                           "[4*Um*X(2)*(H-X(2))/(H*H); 0]")
mult = md.add_Dirichlet_condition_with_multiplier(mim, "u", mfu, CYLINDER)

mfw = gf.MeshFem(m, 1); mfw.set_classical_finite_element(2)  # vorticity
n = int(round(T/dt))
t, cd, cl = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
print("     t      cD        cL      Newton")
for k in range(1, n + 1):
  nit, conv, info = md.solve()
  md.set_variables([("u2", "u1"), ("u1", "u")])
  if k == 1:
    for k_, v in [("a0", 1.5), ("a1", 2.), ("a2", 0.5)]:  # BDF2 from now on
      md.set_variable(k_, v)
  # the force on the cylinder: the integral of its multiplier (the traction)
  F = [gf.asm_generic(mim, 0, "%s(%d)" % (mult, i), CYLINDER, md) for i in (1, 2)]
  t[k], cd[k], cl[k] = k*dt, 2*F[0]/(U*U*D), 2*F[1]/(U*U*D)
  if k % 20 == 0:
    print("%6.3f  %8.5f  %8.5f  %d" % (t[k], cd[k], cl[k], nit))
  if t[k] > T - 0.35 and k % 7 == 0:
    mfu.export_to_vtu("vortex_shedding_%i.vtu" % k, md.variable("u"), "velocity",
                      mfp, md.variable("p"), "pressure",
                      mfw, md.interpolation("Grad_u(2,1) - Grad_u(1,2)", mfw), "vorticity")

# the last periods: from the upward zero crossings of cL
w = t > T - 2.
up = [k for k in range(1, n + 1) if w[k] and cl[k - 1] < 0 <= cl[k]]
tz = [t[k - 1] + dt*cl[k - 1]/(cl[k - 1] - cl[k]) for k in up]
period = (tz[-1] - tz[0])/(len(tz) - 1)
print("cD max %.4f (FeatFlow 3.2200)" % cd[w].max())
print("cL max %.4f, min %.4f (FeatFlow 0.9859, -1.0206)" % (cl[w].max(), cl[w].min()))
print("St     %.4f (FeatFlow 0.30188), %d periods" % (D/(U*period), len(tz) - 1))
