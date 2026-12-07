//! Vortex shedding behind a cylinder: the DFG benchmark 2D-2 of Schaefer
//! and Turek (1996). A channel 2.2 x 0.41 with a cylinder of diameter D =
//! 0.1 at (0.2, 0.2) (gmsh, curved P2 triangles), the parabolic inflow of
//! maximum Um = 1.5 (mean U = 1), no slip on the walls and the cylinder, do
//! nothing at the outflow; nu = 1e-3, Re = U D / nu = 100. Incompressible
//! Navier-Stokes, Taylor-Hood P2/P1, BDF2 in time (backward Euler at the
//! first step) written as GWFL terms, Newton at each step. Drag and lift
//! from the cylinder's Dirichlet multiplier (the traction on it): cD = 2 F_x
//! / (U^2 D), cL = 2 F_y / (U^2 D). Prints t, cD, cL every 20 steps, then
//! the extrema of cD and cL and the Strouhal number St = D / (U T) over the
//! last 2 s against FeatFlow's reference (Q2/P1disc, level 6,
//! Crank-Nicolson, dt = 1/200, the DFG benchmark pages of TU Dortmund);
//! writes target/showcase/vortex_shedding/vortex_shedding_<step>.vtu
//! (velocity, pressure, vorticity) over the last period.

use getfem::fem::mesh_fem::MeshFem;
use getfem::fem::mesh_im::MeshIm;
use getfem::io::gmsh::{GmshOptions, import_from_gmsh};
use getfem::io::vtk::{Format, VtuExport};
use getfem::linalg::tensor::Mat;
use getfem::model::{Model, Newton};

// the file's physical tags
const WALLS: usize = 10;
const CYLINDER: usize = 20;

fn main() {
  let (nu, um, h, d) = (1e-3, 1.5, 0.41, 0.1);
  let u_mean = 2.0 * um / 3.0;
  let (dt, t_end) = (0.005, 8.0);
  let dir = env!("CARGO_MANIFEST_DIR");
  let out = format!("{dir}/../../target/showcase/vortex_shedding");
  std::fs::create_dir_all(&out).unwrap();
  let g = import_from_gmsh(
    &format!("{dir}/../../data/examples/cylinder.msh"),
    &GmshOptions::default(),
  )
  .unwrap();
  let mesh = g.mesh;
  // the file's 3D mesh in the plane z = 0, made 2D
  mesh
    .modify(|m| m.transform(&Mat::from_rows(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]])))
    .unwrap();
  let mfu = MeshFem::new(&mesh, 2)
    .with_classical_finite_element(2)
    .unwrap();
  let mfp = MeshFem::new(&mesh, 1)
    .with_classical_finite_element(1)
    .unwrap();
  let mfw = MeshFem::new(&mesh, 1) // vorticity
    .with_classical_finite_element(2)
    .unwrap();
  let mim = MeshIm::new(&mesh).with_integration_method(6).unwrap();

  let mut md = Model::new();
  md.add_fem_variable("u", &mfu).unwrap();
  md.add_fem_variable("p", &mfp).unwrap();
  let zero = vec![0.0; mfu.nb_dof().unwrap()];
  md.add_fem_data("u1", &mfu, &zero).unwrap(); // u at the previous steps
  md.add_fem_data("u2", &mfu, &zero).unwrap();
  for (k, v) in [("nu", nu), ("Um", um), ("H", h), ("dt", dt)] {
    md.add_scalar_data(k, v).unwrap();
  }
  // backward Euler first
  for (k, v) in [("a0", 1.0), ("a1", 1.0), ("a2", 0.0)] {
    md.add_scalar_data(k, v).unwrap();
  }
  md.add_linear_term(
    &mim,
    None,
    "nu*Grad_u:Grad_Test_u - p*Div_Test_u + Div_u*Test_p",
  )
  .unwrap();
  md.add_nonlinear_term(&mim, None, "((a0*u - a1*u1 + a2*u2)/dt + Grad_u*u).Test_u")
    .unwrap();
  md.add_Dirichlet_condition_with_multiplier(
    &mim,
    "u",
    &mfu,
    WALLS,
    Some("[4*Um*X(2)*(H-X(2))/(H*H); 0]"),
  )
  .unwrap();
  let mult = md
    .add_Dirichlet_condition_with_multiplier(&mim, "u", &mfu, CYLINDER, None)
    .unwrap();

  let integral = |md: &mut Model, expr: &str| {
    let ws = md.workspace_mut();
    ws.clear_expressions();
    ws.add_expression(expr, &mim, CYLINDER).unwrap();
    ws.assembly(0, false).unwrap();
    ws.assembled_potential()
  };
  let n = (t_end / dt).round() as usize;
  let (mut t, mut cd, mut cl) = (vec![0.0; n + 1], vec![0.0; n + 1], vec![0.0; n + 1]);
  println!("     t      cD        cL      Newton");
  for k in 1..=n {
    let rep = Newton::default().solve(&mut md, None).unwrap();
    assert!(
      rep.converged(),
      "step {k}: {:?} {}",
      rep.status,
      rep.message
    );
    md.set_variables(&[("u2", "u1"), ("u1", "u")]).unwrap();
    if k == 1 {
      // BDF2 from now on
      for (k, v) in [("a0", 1.5), ("a1", 2.0), ("a2", 0.5)] {
        md.set_variable(k, &[v][..]).unwrap();
      }
    }
    // the force on the cylinder: the integral of its multiplier (the traction)
    let f = [1, 2].map(|i| integral(&mut md, &format!("{mult}({i})")));
    t[k] = k as f64 * dt;
    cd[k] = 2.0 * f[0] / (u_mean * u_mean * d);
    cl[k] = 2.0 * f[1] / (u_mean * u_mean * d);
    if k % 20 == 0 {
      println!(
        "{:6.3}  {:8.5}  {:8.5}  {}",
        t[k], cd[k], cl[k], rep.iterations
      );
    }
    if t[k] > t_end - 0.35 && k % 7 == 0 {
      let w = md
        .interpolation("Grad_u(2,1) - Grad_u(1,2)", &mfw, -1)
        .unwrap();
      let mut vtu = VtuExport::new(&format!("{out}/vortex_shedding_{k}.vtu"), Format::Binary);
      vtu.exporting(&mfu).unwrap();
      vtu
        .write_point_data(&mfu, md.variable("u").unwrap(), "velocity")
        .unwrap();
      vtu
        .write_point_data(&mfp, md.variable("p").unwrap(), "pressure")
        .unwrap();
      vtu.write_point_data(&mfw, &w, "vorticity").unwrap();
      vtu.write().unwrap();
    }
  }

  // the last periods: from the upward zero crossings of cL
  let last = |k: usize| t[k] > t_end - 2.0;
  let tz: Vec<f64> = (1..=n)
    .filter(|&k| last(k) && cl[k - 1] < 0.0 && cl[k] >= 0.0)
    .map(|k| t[k - 1] + dt * cl[k - 1] / (cl[k - 1] - cl[k]))
    .collect();
  let period = (tz[tz.len() - 1] - tz[0]) / (tz.len() - 1) as f64;
  let ext = |c: &[f64], f: fn(f64, f64) -> f64, init: f64| {
    (0..=n).filter(|&k| last(k)).map(|k| c[k]).fold(init, f)
  };
  println!(
    "cD max {:.4} (FeatFlow 3.2200)",
    ext(&cd, f64::max, f64::MIN)
  );
  println!(
    "cL max {:.4}, min {:.4} (FeatFlow 0.9859, -1.0206)",
    ext(&cl, f64::max, f64::MIN),
    ext(&cl, f64::min, f64::MAX)
  );
  println!(
    "St     {:.4} (FeatFlow 0.30188), {} periods",
    d / (u_mean * period),
    tz.len() - 1
  );
}
