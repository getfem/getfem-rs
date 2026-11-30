//! The sphere of regular_ball_shell_mesh: all elements outward.

use getfem_geom::geotrans::{compute_unit_element_normal, geotrans_descriptor};
use getfem_geom::mesh::MeshData;
use getfem_geom::regular_mesh::regular_ball_shell_mesh;
use getfem_linalg::vect_sp;

#[test]
fn sphere_outward_normals() {
  for gt in [
    "GT_QK(1,2)",
    "GT_PK(1,3)",
    "GT_QK(2,2)",
    "GT_PK(2,2)",
    "GT_QK(2,1)",
  ] {
    let pgt = geotrans_descriptor(gt).unwrap();
    let n = pgt.dim() + 1;
    let org: Vec<f64> = (1..=n).map(|i| i as f64).collect();
    for sym in 0..=n {
      for ns in [1, 2, 3] {
        let m = regular_ball_shell_mesh(&pgt, &org, 2.0, 0.0, [ns, 1], sym, false).unwrap();
        let m: MeshData = (*m.snapshot()).clone();
        assert!(m.convex_index().count() > 0);
        for cv in m.convex_index() {
          let (t, g) = (m.trans_of_convex(cv), m.points_of_convex(cv));
          let xc = vec![1.0 / 3.0; t.dim()];
          let mut nrm = vec![0.0; n];
          compute_unit_element_normal(g.matmul(&t.grad(&xc)).data(), n, &mut nrm);
          let x = t.transform(&xc, &g).unwrap();
          let r: Vec<f64> = x.iter().zip(&org).map(|(a, b)| (a - b) / 2.0).collect();
          let c = vect_sp(&nrm, &r);
          assert!(
            c > 0.5,
            "{gt}, symmetries {sym}, nsubdiv {ns}: element {cv} inward ({c})"
          );
        }
      }
    }
  }
}
