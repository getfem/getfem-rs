//! Interpolate transformations (port of getfem_generic_assembly_interpolation):
//! the target element and reference point of each source point.

use std::collections::BTreeMap;
use std::sync::Arc;

use getfem_geom::geotrans::{GeotransInvConvex, Inverse};
use getfem_geom::mesh::{Mesh, MeshData};
use getfem_geom::search::RTree;
use getfem_linalg::tensor::Tensor;

use crate::defs::Defs;
use crate::semantic::{Ctx, analyse_str};
use crate::{Error, Result};

/// An interpolate transformation, as registered in a workspace.
#[derive(Clone, Debug)]
pub enum InterpolateTransformation {
  /// the target point is an expression of the source point (GetFEM
  /// add_interpolate_transformation_from_expression)
  Expression {
    source: Mesh,
    target: Mesh,
    expr: String,
  },
  /// the neighbor element across an inner face (GetFEM neighbor_element)
  Neighbor,
  /// raytracing or projection onto contact boundaries and obstacles
  Contact(crate::contact::Contact),
}

/// A transformation ready for one assembly (one per transformation: size
/// does not matter).
#[allow(clippy::large_enum_variant)]
pub(crate) enum InitializedTransformation {
  Expression {
    source_geometry: u64,
    target: Arc<MeshData>,
    boxes: Arc<Boxes>,
  },
  Neighbor,
  Contact(Box<crate::contact::InitializedContact>),
}

/// The analysed expression of a transformation from expression.
pub(crate) fn analyse_expression(
  expr: &str,
  source_dim: usize,
  defs: &Defs,
) -> Result<crate::semantic::Tree> {
  let ctx = Ctx {
    meshdim: source_dim,
    ref_elt_dim: source_dim,
    option: 1,
    ..Ctx::default()
  };
  Ok(analyse_str(expr, defs, &ctx)?.0)
}

impl InitializedTransformation {
  /// the initialized transformation of t (its expression is checked,
  /// compiled with the assembly); boxes: the boxes of a target mesh (kept
  /// by the workspace while the mesh is unchanged)
  pub(crate) fn new(
    t: &InterpolateTransformation,
    defs: &Defs,
    boxes: &mut dyn FnMut(&MeshData) -> Result<Arc<Boxes>>,
  ) -> Result<Self> {
    match t {
      InterpolateTransformation::Neighbor => Ok(InitializedTransformation::Neighbor),
      InterpolateTransformation::Contact(_) => Err(Error::Internal(
        "contact transformation initialized apart".into(),
      )),
      InterpolateTransformation::Expression {
        source,
        target,
        expr,
      } => {
        analyse_expression(expr, source.dim(), defs)?;
        let target = target.snapshot();
        Ok(InitializedTransformation::Expression {
          source_geometry: source.snapshot().geometry_version(),
          boxes: boxes(&target)?,
          target,
        })
      }
    }
  }
}

/// Bounding boxes of the target convexes, enlarged as GetFEM does (by 0.2
/// times the largest extent, times 1e-4 for linear elements).
pub(crate) struct Boxes {
  tree: RTree,
  bounds: BTreeMap<usize, (Vec<f64>, Vec<f64>)>,
}

impl Boxes {
  pub(crate) fn new(m: &MeshData) -> Result<Self> {
    let n = m.dim();
    let mut tree = RTree::new(n, 0.0);
    let mut bounds = BTreeMap::new();
    for cv in m.convex_index() {
      let pts = m.ind_points_of_convex(cv);
      let (mut lo, mut hi) = (m.point(pts[0]).to_vec(), m.point(pts[0]).to_vec());
      for &p in &pts[1..] {
        for (k, &x) in m.point(p).iter().enumerate() {
          lo[k] = lo[k].min(x);
          hi[k] = hi[k].max(x);
        }
      }
      let mut h = (0..n).map(|k| hi[k] - lo[k]).fold(0.0, f64::max);
      if m.trans_of_convex(cv).is_linear() {
        h *= 1e-4;
      }
      lo.iter_mut().for_each(|v| *v -= h * 0.2);
      hi.iter_mut().for_each(|v| *v += h * 0.2);
      tree.add_box(&lo, &hi, cv)?;
      bounds.insert(cv, (lo, hi));
    }
    Ok(Boxes { tree, bounds })
  }

  /// The target convex and reference point of p (GetFEM
  /// interpolate_transformation_expression::transform): boxes by
  /// decreasing rating, inversion tolerance 1e-4, else the nearest convex
  /// within 5e-3 in reference coordinates.
  /// (the nodes of the convex and the reference point in w: g, inv.xref)
  pub(crate) fn locate(
    &self,
    m: &MeshData,
    p: &[f64],
    w: &mut LocateWork,
  ) -> Result<Option<usize>> {
    w.rated.clear();
    for cv in self.tree.find_boxes_at_point(p)? {
      let (lo, hi) = &self.bounds[&cv];
      let mut r: f64 = 1.0;
      for i in 0..p.len() {
        let h = hi[i] - lo[i];
        if h > 0.0 {
          r = r.min((hi[i] - p[i]).min(p[i] - lo[i]) / h);
        }
      }
      w.rated.push((r, cv));
    }
    w.rated
      .sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut best: Option<(f64, usize)> = None;
    for k in (0..w.rated.len()).rev() {
      let cv = w.rated[k].1;
      let gt = m.trans_of_convex(cv);
      m.points_of_convex_into(cv, &mut w.g);
      gt.invert_into(&w.g, p, 1e-4, false, &mut w.gic, &mut w.inv)?;
      if !w.inv.converged {
        continue;
      }
      if w.inv.inside {
        return Ok(Some(cv));
      }
      let d = gt.convex_ref().is_in(&w.inv.xref)?;
      if best.is_none_or(|b| d < b.0) {
        best = Some((d, cv));
        std::mem::swap(&mut w.g, &mut w.best_g);
        w.best_xref.clone_from(&w.inv.xref);
      }
    }
    Ok(match best.filter(|b| b.0 < 5e-3) {
      Some((_, cv)) => {
        std::mem::swap(&mut w.g, &mut w.best_g);
        w.inv.xref.clone_from(&w.best_xref);
        Some(cv)
      }
      None => None,
    })
  }
}

/// The work of Boxes::locate, kept across points: the candidate convexes,
/// the nodes and the inversion (GetFEM geotrans_inv_convex), the best
/// candidate outside
pub(crate) struct LocateWork {
  rated: Vec<(f64, usize)>,
  pub g: Tensor<f64>,
  gic: GeotransInvConvex,
  pub inv: Inverse,
  best_g: Tensor<f64>,
  best_xref: Vec<f64>,
}

impl Default for LocateWork {
  fn default() -> Self {
    LocateWork {
      rated: vec![],
      g: Tensor::zeros(&[0, 0]),
      gic: GeotransInvConvex::default(),
      inv: Inverse {
        xref: vec![],
        converged: false,
        inside: false,
        residual: 0.0,
      },
      best_g: Tensor::zeros(&[0, 0]),
      best_xref: vec![],
    }
  }
}

/// Error for a transformation used from another mesh.
pub(crate) fn wrong_mesh(name: &str) -> Error {
  Error::InvalidArgument(format!(
    "transformation {name} is used on another mesh than its source mesh"
  ))
}
