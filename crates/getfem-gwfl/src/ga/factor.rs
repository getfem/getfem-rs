//! Factored test tensors (docs/design/factored-tests.md), vector terms: the
//! test function of a variable of a finite element space is replaced by
//! the test function of a fixed-size stand-in of the same shape (whose test
//! functions are the unit directions); the term compiled as it is gives C,
//! the element vector is Z C (Z the base of the element at the point).

use getfem_xsmm::{Gemm, GemmShape};

use super::kernel_gemm;
use super::{CompileCtx, ExecState, Ext, Instruction, InstructionSet, NONE, TensorId, VarKey};
use crate::defs::Support;
use crate::lexer::Tok;
use crate::semantic::{Der, Src, Tree, Ty};

#[cfg(test)]
thread_local! {
  /// tests: the test tensors in full (no stand-ins)
  pub(crate) static NO_FACTOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The kind of a part of the base: plain, on a side of the level set
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Kind {
  Plain,
  XfemPlus,
  XfemMinus,
}

impl Kind {
  /// the side of the level set (base_of)
  pub(crate) fn side(self) -> i8 {
    match self {
      Kind::Plain => 0,
      Kind::XfemPlus => 1,
      Kind::XfemMinus => -1,
    }
  }
}

/// A part of the base used by a test function: its kind, its derivative
/// (Val, Grad: also for a divergence, Hess), its size (q, q n, q n n)
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Part {
  pub kind: Kind,
  pub der: Der,
  pub size: usize,
}

impl Part {
  /// the order of the parts (by kind, then derivative)
  fn cmp_key(&self, o: &Part) -> std::cmp::Ordering {
    let d = |p: &Part| p.der as u8;
    (self.kind, d(self)).cmp(&(o.kind, d(o)))
  }
}

/// the index of the part (kind, der) of parts
fn part_index(parts: &[Part], p: &Part) -> Option<usize> {
  parts.binary_search_by(|q| q.cmp_key(p)).ok()
}

/// p added to the parts (in order), if not there
fn add_part(parts: &mut Vec<Part>, p: Part) {
  if let Err(i) = parts.binary_search_by(|q| q.cmp_key(&p)) {
    parts.insert(i, p);
  }
}

/// A test function of a term: its variable (on its transformation, if
/// interpolated), its elementary transformation (name, destination
/// variable: the tests of the destination mapped onto the variable), the
/// parts of its base; base false: a fixed-size or im variable (no base: its
/// own tests, an identity at the point, one part; im: per point)
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Side {
  pub var: VarKey,
  pub elem: Option<(String, String)>,
  pub parts: Vec<Part>,
  pub base: bool,
  pub im: bool,
}

/// The test functions of a term
pub(crate) type Sides = Vec<Side>;

/// A term with its test functions replaced by their stand-ins: the tree,
/// its test functions
pub(crate) struct Rewritten {
  pub tree: Tree,
  pub sides: Sides,
}

/// A selection per test function of the kind of its tests kept (the
/// elementary transformation, None: plain), the others zero; None: all (one
/// kind)
pub(crate) type Only = [Option<Option<(String, String)>>; 2];

/// The factored terms among trees (order 1 or 2; keep: the trees allowed)
/// grouped by their test functions: per tree its parts (group, selection;
/// none: not factored; a test function of several kinds, plain and
/// elementary: one part per kind), per group its test functions with the
/// union of their derivatives
pub(crate) fn groups(
  trees: &[Tree],
  cx: &CompileCtx,
  order: usize,
  keep: impl Fn(&Tree) -> bool,
) -> (Vec<Vec<(usize, Only)>>, Vec<Sides>) {
  let mut groups: Vec<Sides> = vec![];
  let mut of = vec![];
  for t in trees {
    let parts = if keep(t) {
      match rewrite(t, cx, order, None, &[None, None]) {
        Some(rw) => vec![(rw, [None, None])],
        None => split(t, cx, order),
      }
    } else {
      vec![]
    };
    let mut list = vec![];
    for (rw, only) in parts {
      let same = |g: &Sides| {
        let key = |s: &Side| (s.var.clone(), s.elem.clone());
        g.iter().map(key).eq(rw.sides.iter().map(key))
      };
      let g = match groups.iter().position(same) {
        Some(k) => {
          for (s, r) in groups[k].iter_mut().zip(rw.sides) {
            r.parts.into_iter().for_each(|p| add_part(&mut s.parts, p));
          }
          k
        }
        None => {
          groups.push(rw.sides);
          groups.len() - 1
        }
      };
      list.push((g, only));
    }
    of.push(list);
  }
  (of, groups)
}

/// The groups coupling an internal variable (internal: of its side) to a
/// finite element one: the parts of the finite element side made the
/// same per variable and position (the union), as the corrections of the
/// condensation combine the blocks of several internal variables
pub(crate) fn unify_condensed(groups: &mut [Sides], internal: impl Fn(&Side) -> bool) {
  let mut union: Vec<((usize, VarKey), Vec<Part>)> = vec![];
  let fem_side = |g: &Sides| match g.len() {
    2 if internal(&g[0]) != internal(&g[1]) => Some(usize::from(internal(&g[0]))),
    _ => None,
  };
  for g in groups.iter() {
    if let Some(k) = fem_side(g) {
      let key = (k, g[k].var.clone());
      match union.iter_mut().find(|(x, _)| *x == key) {
        Some((_, u)) => g[k].parts.iter().for_each(|p| add_part(u, p.clone())),
        None => union.push((key, g[k].parts.clone())),
      }
    }
  }
  for g in groups.iter_mut() {
    if let Some(k) = fem_side(g) {
      let key = (k, g[k].var.clone());
      if let Some((_, u)) = union.iter().find(|(x, _)| *x == key) {
        g[k].parts.clone_from(u);
      }
    }
  }
}

/// t split by the kinds of its test functions (a test function plain and
/// through an elementary transformation): one rewritten term per
/// combination of kinds, the others zero; none if t is not of that form
fn split(t: &Tree, cx: &CompileCtx, order: usize) -> Vec<(Rewritten, Only)> {
  let Some(r) = t.root else {
    return vec![];
  };
  // the kinds per test function, among the reachable test leaves
  let mut kinds: [Vec<Option<(String, String)>>; 2] = [vec![], vec![]];
  let mut stack = vec![r];
  while let Some(i) = stack.pop() {
    let n = &t.n[i];
    if let Ty::Field {
      src, test: true, ..
    } = n.ty
    {
      let el = (src == Src::Elem).then(|| (n.elementary_name.clone(), n.elementary_target.clone()));
      let k = &mut kinds[usize::from(n.test == 2)];
      if !k.contains(&el) {
        k.push(el);
      }
    }
    stack.extend(&n.children);
  }
  if kinds.iter().all(|k| k.len() <= 1) {
    return vec![];
  }
  // the combinations: a selection per test function of several kinds
  let opts = |k: &Vec<Option<(String, String)>>| -> Vec<Option<Option<(String, String)>>> {
    if k.len() > 1 {
      k.iter().cloned().map(Some).collect()
    } else {
      vec![None]
    }
  };
  let mut out = vec![];
  for a in opts(&kinds[0]) {
    for b in opts(&kinds[1]) {
      let only = [a.clone(), b];
      match rewrite(t, cx, order, None, &only) {
        Some(rw) => out.push((rw, only)),
        None => return vec![],
      }
    }
  }
  out
}

/// The term t (order 1 or 2) with its test functions replaced by their
/// stand-ins: per test function, a stand-in of the derivatives used (in
/// order, of sizes q, q n, q n n; those of force if given: the derivatives
/// of a group), each occurrence the identity on its part (a divergence: the
/// trace of the gradient's); None if t has test functions of another kind
/// (interpolated, elementary, XFEM)
pub(crate) fn rewrite(
  t: &Tree,
  cx: &CompileCtx,
  order: usize,
  force: Option<&[Side]>,
  only: &Only,
) -> Option<Rewritten> {
  #[cfg(test)]
  if NO_FACTOR.get() {
    return None;
  }
  let r = t.root?;
  let root = &t.n[r];
  let names = [&root.name_test1, &root.name_test2];
  let interps = [&root.interp_test1, &root.interp_test2];
  // per test function: the variable, the size of each part (0: unused)
  let mut sides = vec![];
  let mut nobase = [false; 2];
  for k in 0..order {
    let u = names[k].clone();
    let support = cx.defs.var(&u).map(|v| v.support.clone());
    let fem = matches!(support, Some(Support::Fem { .. }));
    // a fixed-size or im variable: on the other side of a matrix term (its
    // own tests, no base)
    nobase[k] = matches!(support, Some(Support::Fixed | Support::ImData)) && interps[k].is_empty();
    // interpolated: on a transformation (assembled at each point) or the
    // neighbour element (per element)
    if u.is_empty() || !(fem || nobase[k]) {
      return None;
    }
    sides.push((
      VarKey::of(&u, interps[k]),
      None::<Option<(String, String)>>,
      Vec::<Part>::new(),
    ));
  }
  if nobase[..order].iter().all(|&b| b) || (order == 1 && nobase[0]) {
    return None;
  }
  // the occurrences: (node, side, part, proper sizes, divergence), among
  // the nodes reachable from the root (the arena keeps orphans, e.g. of a
  // derivation)
  let mut occ = vec![];
  let (mut reach, mut stack) = (vec![], vec![r]);
  while let Some(i) = stack.pop() {
    reach.push(i);
    stack.extend(&t.n[i].children);
  }
  for (i, n) in reach.into_iter().map(|i| (i, &t.n[i])) {
    let Ty::Field { src, der: d, test } = n.ty else {
      // a test function from anything but a plain field: not here
      if n.nb_test_functions() > 0 && n.children.is_empty() {
        return None;
      }
      continue;
    };
    if !test {
      continue;
    }
    // the side of this test function: 1 (test 1) or 2 (test 2)
    let k = usize::from(n.test == 2);
    let (u, kind, parts) = sides.get_mut(k)?;
    if nobase[k] {
      // its own tests kept: the identity of its components
      if src != Src::Plain || d != Der::Val || n.name != u.name() {
        return None;
      }
      *kind = Some(None);
      add_part(
        parts,
        Part {
          kind: Kind::Plain,
          der: Der::Val,
          size: n.sizes[0],
        },
      );
      continue;
    }
    let tr = match u {
      VarKey::Interp(_, tr) => tr.as_str(),
      _ => "",
    };
    // the side of the level set (a part of the base: a jump Xfem_plus -
    // Xfem_minus on one test function, two parts), the elementary
    // transformation (one per test function)
    let (src_ok, pk) = match src {
      Src::Plain | Src::Elem => (tr.is_empty(), Kind::Plain),
      Src::XfemPlus => (tr.is_empty(), Kind::XfemPlus),
      Src::XfemMinus => (tr.is_empty(), Kind::XfemMinus),
      Src::Interp => (n.interpolate_name == tr, Kind::Plain),
      _ => (false, Kind::Plain),
    };
    let el = (src == Src::Elem).then(|| (n.elementary_name.clone(), n.elementary_target.clone()));
    // a test function of the kind not selected: zero (the term split by
    // kinds, see groups)
    let zero = only[k].as_ref().is_some_and(|sel| *sel != el);
    if !src_ok || n.name != u.name() || (!zero && kind.as_ref().is_some_and(|k| *k != el)) {
      return None;
    }
    if !zero {
      *kind = Some(el);
    }
    let der = if d == Der::Div { Der::Grad } else { d };
    // a divergence: the gradient's stand-in is q x q (q = n)
    let proper = if d == Der::Div {
      let q = cx.defs.var(u.name())?.qdim();
      vec![q, q]
    } else {
      n.sizes[n.nb_test_functions()..].to_vec()
    };
    let part = Part {
      kind: pk,
      der,
      size: proper.iter().product(),
    };
    if !zero {
      add_part(parts, part.clone());
    }
    occ.push((i, k, part, proper, d == Der::Div, zero));
  }
  // a side without test functions: not here; the derivatives of the group
  let mut sides: Sides = sides
    .into_iter()
    .zip(nobase)
    .map(|((var, elem, parts), nb)| {
      Some(Side {
        im: nb
          && matches!(
            cx.defs.var(var.name()).map(|v| &v.support),
            Some(Support::ImData)
          ),
        var,
        elem: elem?,
        parts,
        base: !nb,
      })
    })
    .collect::<Option<_>>()?;
  if let Some(f) = force {
    for (s, fs) in sides.iter_mut().zip(f) {
      if s.parts.iter().any(|p| !fs.parts.contains(p)) {
        return None;
      }
      s.parts.clone_from(&fs.parts);
    }
  }
  // each occurrence: the identity on its derivative's part
  let mut t2 = t.clone();
  for (i, k, part, proper, div, zero) in occ {
    let parts = &sides[k].parts;
    // (a part of a zero occurrence may be missing: any offset)
    let j = part_index(parts, &part).unwrap_or(0);
    let s: usize = parts.iter().map(|p| p.size).sum();
    let off: usize = parts[..j].iter().map(|p| p.size).sum();
    let p = part.size;
    let n = &t.n[i];
    let mut leaf = n.clone();
    leaf.ty = Ty::Field {
      src: Src::StandIn,
      der: part.der,
      test: true,
    };
    leaf.sizes = std::iter::once(s).chain(proper).collect();
    leaf.data = vec![0.0; s * p];
    if !zero {
      (0..p).for_each(|j| leaf.data[off + j + s * j] = 1.0);
    }
    if div {
      leaf.parent = Some(i);
      leaf.children.clear();
      t2.n.push(leaf);
      let l = t2.n.len() - 1;
      let m = &mut t2.n[i];
      m.ty = Ty::Op(Tok::Trace);
      m.children = vec![l];
    } else {
      t2.n[i] = leaf;
    }
  }
  // the scalar factors out of the products: the coefficients then a sum of
  // constants (folded) times scalars, their structure known
  super::rewrite::scalars_out(&mut t2);
  Some(Rewritten { tree: t2, sides })
}

/// A separable term (a rank-1 A): its root, under scalar factors, divisors
/// and signs without test functions (wrap, outermost first: Mult, Div with
/// their scalar node, UnaryMinus), the product of x (the first test
/// function only) and y (the second only)
pub(crate) struct Separable {
  pub x: usize,
  pub y: usize,
  pub wrap: Vec<(Tok, usize)>,
}

/// t (rewritten with its stand-ins) if separable
pub(crate) fn separable(t: &Tree) -> Option<Separable> {
  let scalar = |i: usize| t.n[i].test == 0 && t.n[i].tensor_proper_size() == 1;
  let side = |i: usize, k: usize| t.n[i].test == k && t.n[i].tensor_proper_size() == 1;
  let (mut i, mut wrap) = (t.root?, vec![]);
  loop {
    let n = &t.n[i];
    match (n.ty, &n.children[..]) {
      (Ty::Op(Tok::Mult), &[a, b]) if side(a, 1) && side(b, 2) => {
        return Some(Separable { x: a, y: b, wrap });
      }
      (Ty::Op(Tok::Mult), &[a, b]) if side(a, 2) && side(b, 1) => {
        return Some(Separable { x: b, y: a, wrap });
      }
      (Ty::Op(Tok::Mult), &[a, b]) if scalar(a) => {
        wrap.push((Tok::Mult, a));
        i = b;
      }
      (Ty::Op(Tok::Mult), &[a, b]) if scalar(b) => {
        wrap.push((Tok::Mult, b));
        i = a;
      }
      (Ty::Op(Tok::Div), &[a, b]) if scalar(b) => {
        wrap.push((Tok::Div, b));
        i = a;
      }
      (Ty::Op(Tok::UnaryMinus), &[a]) => {
        wrap.push((Tok::UnaryMinus, usize::MAX));
        i = a;
      }
      _ => return None,
    }
  }
}

/// A factored term: the coefficients (C of a vector term, A[s1 + S1 s2] of a
/// matrix term), per test function its variable and the parts of the base
/// Z (values, gradients, Hessians: NONE where not used), its element vector
/// or matrix elems[e]
#[derive(Clone, Debug)]
pub(crate) struct Factored {
  pub a: TensorId,
  pub z: [Vec<TensorId>; 2],
  pub v: [u32; 2],
  pub e: u32,
  pub order: usize,
  /// the constants giving the structure of A (see structure), None: unknown
  pub structure: Option<Vec<TensorId>>,
  /// an interpolated test function: assembled at each point (the target
  /// element changes)
  pub per_point: bool,
  /// the separable terms: their coefficient vectors [c1, c2] (A = c1 c2^T;
  /// a above NONE when there are only these); with several columns (a
  /// rank r: S1 x r, S2 x r), A = sum_c c1(:, c) c2(:, c)^T
  pub rank1: Vec<[TensorId; 2]>,
  /// per test function the variable of Z (the destination of an
  /// elementary transformation, else v) and the matrix of the
  /// transformation (tests of zv x tests of v; NONE: none)
  pub zv: [u32; 2],
  pub elem: [TensorId; 2],
  /// a vector term into the condensed right-hand side (a correction of
  /// the condensation)
  pub cond: bool,
}

/// The structure of the coefficients a known at compile time: a constant,
/// or a sum of constants times scalars (scalars read at the points, a field
/// lambda(x) times a constant pattern): these constants, None otherwise
pub(crate) fn structure(gis: &InstructionSet, a: TensorId) -> Option<Vec<TensorId>> {
  let base = |t: TensorId| *gis.alias.get(&t).unwrap_or(&t);
  let producer = |t: TensorId| {
    let i = gis
      .instructions
      .iter()
      .rev()
      .find(|i| i.out().map(base) == Some(t));
    i.copied()
  };
  let (mut leaves, mut stack) = (vec![], vec![base(a)]);
  while let Some(t) = stack.pop() {
    if gis.is_constant(t) {
      leaves.push(t);
      continue;
    }
    match producer(t)? {
      Instruction::Add { a, b, .. } | Instruction::Sub { a, b, .. } => {
        stack.extend([base(a), base(b)])
      }
      Instruction::ScalarMult { a, .. } | Instruction::ScalarDiv { a, .. } => stack.push(base(a)),
      _ => return None,
    }
  }
  Some(leaves)
}

/// A nonzero block (k1, k2) of the coefficients A of a factored matrix term:
/// the columns c2 of Z2 meeting a nonzero, with their nonzero entries (c1,
/// index in A)
#[derive(Clone, Debug, Default)]
struct Block {
  k: (usize, usize),
  cols: Vec<(usize, Vec<(usize, usize)>)>,
  /// A_k1k2 = alpha I on all the columns (contiguous bases): Z1 and Z2
  /// contracted as they are, alpha the value of A at this index
  alpha: Option<usize>,
}

/// A column c2 of a merged block, with its entries (k1, c1, index in A)
type MergedCol = (usize, Vec<(usize, usize, usize)>);

/// The plan of a factored term for (points, layout): per test function the
/// base size nb, the copies nv of the element (1 in format 10), the offsets
/// of the columns c = a + td r of Z in the buffer; a vector term: the index
/// in C of each column (for copy 0, copy k at + k td) and td; a matrix term:
/// its nonzero blocks, by GEMM, format 10, the stashed operands per block (W,
/// the columns of Z2)
#[derive(Clone, Debug, Default)]
pub(crate) struct FactState {
  key: Option<(usize, u32)>,
  nb: [usize; 2],
  nv: [usize; 2],
  zcols: [Vec<usize>; 2],
  /// vector term: the index of each column in C (copy 0), td
  cidx: Vec<usize>,
  td: usize,
  blocks: Vec<Block>,
  /// several copies: the blocks of one copy k2 of the second test function
  /// merged, (k2, their columns)
  merged: Vec<(usize, Vec<MergedCol>)>,
  /// per merged k2: A_k2 sparse (at most half its entries nonzero): W from
  /// its entries in the order of the element matrix (by GEMM directly into
  /// it), else by a GEMM (rows i1 + nb1 k1, reordered)
  sparse: Vec<bool>,
  by_gemm: bool,
  /// the blocks diagonal and equal (A = δ_k1k2 S, vectorized elements):
  /// the scalar block alone, assembled to every component (format 10)
  opt10: bool,
  stash: Vec<(Vec<f64>, Vec<f64>)>,
  /// A of a merged k2, transposed; the columns of Z2 (work)
  at: Vec<f64>,
  y: Vec<f64>,
  /// separable terms: per side the index in c of each column of Z (copy
  /// 0), td and the size of c; the rank of each pair (the columns of c1,
  /// c2), their sum; by GEMM over the points; w1, w2 (work); their stash
  r1cidx: [Vec<usize>; 2],
  r1td: [usize; 2],
  r1s: [usize; 2],
  r1rank: Vec<usize>,
  r1n: usize,
  r1gemm: bool,
  r1w: [Vec<f64>; 2],
  r1stash: (Vec<f64>, Vec<f64>),
}

/// The plan of the factored term fm (rare: out of line)
#[cold]
#[inline(never)]
fn plan(fm: &Factored, m: &ExecState, nq: usize) -> FactState {
  let mut st = FactState {
    key: Some((nq, m.layouts)),
    ..FactState::default()
  };
  // per test function: (nb, td, q), the columns of Z and their (a, r)
  let mut sides = vec![];
  for k in 0..fm.order {
    let d = m.dims[fm.zv[k] as usize];
    let (nb, td, q) = (d.nb, d.td.max(1), d.qdim);
    // the columns r: the derivatives in order, r = (offset of the part) + m
    let (mut cols, mut ar, mut r0) = (vec![], vec![], 0);
    for &z in &fm.z[k] {
      let rz = m.range(z);
      let nm = rz.len() / (nb * td);
      for mm in 0..nm {
        for a in 0..td {
          cols.push(rz.start + nb * (a + td * mm));
          ar.push((a, r0 + mm));
        }
      }
      r0 += nm;
    }
    st.nb[k] = nb;
    st.nv[k] = q / td;
    st.zcols[k] = cols;
    sides.push((td, q, ar));
  }
  // s = k td + a + q r for copy k of the column (a, r)
  let sidx = |k: usize, (a, r): (usize, usize), td: usize, q: usize| k * td + a + q * r;
  if fm.order == 1 {
    let (td, q, ar) = &sides[0];
    st.cidx = ar.iter().map(|&x| sidx(0, x, *td, *q)).collect();
    st.td = *td;
    return st;
  }
  // separable terms: c indexed as a vector term per side
  if !fm.rank1.is_empty() {
    for (k, (td, q, ar)) in sides.iter().enumerate() {
      st.r1cidx[k] = ar.iter().map(|&x| sidx(0, x, *td, *q)).collect();
      st.r1td[k] = *td;
      st.r1s[k] = q * ar.len() / td;
    }
    let s1 = st.r1s[0].max(1);
    st.r1rank = fm.rank1.iter().map(|c| m.range(c[0]).len() / s1).collect();
    st.r1n = st.r1rank.iter().sum();
    let nd = st.nb[0] * st.nv[0] * st.nb[1] * st.nv[1];
    st.r1gemm = nd * nq * st.r1n >= gemm_min();
  }
  if fm.a == NONE {
    return st;
  }
  let [(td1, q1, ar1), (td2, q2, ar2)] = [&sides[0], &sides[1]];
  let (nv1, nv2) = (st.nv[0], st.nv[1]);
  let (nc1, nc2) = (ar1.len(), ar2.len());
  let s1n = q1 * nc1 / td1;
  // the structure of A by its constants: the nonzero entries, the equal ones
  let leaves: Vec<&[f64]> = fm
    .structure
    .iter()
    .flatten()
    .map(|&t| &m.buffer[m.range(t)])
    .collect();
  let known = fm.structure.is_some();
  let nonzero = |i: usize| !known || leaves.iter().any(|l| l[i] != 0.0);
  let equal = |i: usize, j: usize| known && leaves.iter().all(|l| l[i] == l[j]);
  let contiguous =
    |cols: &[usize], nb: usize| cols.iter().enumerate().all(|(j, &o)| o == cols[0] + nb * j);
  let contig = contiguous(&st.zcols[0], st.nb[0]) && contiguous(&st.zcols[1], st.nb[1]);
  for k2 in 0..nv2 {
    for k1 in 0..nv1 {
      let cols: Vec<(usize, Vec<(usize, usize)>)> = (0..nc2)
        .map(|c2| {
          let e: Vec<_> = (0..nc1)
            .map(|c1| {
              (
                c1,
                sidx(k1, ar1[c1], *td1, *q1) + s1n * sidx(k2, ar2[c2], *td2, *q2),
              )
            })
            .filter(|&(_, i)| nonzero(i))
            .collect();
          (c2, e)
        })
        .filter(|(_, e)| !e.is_empty())
        .collect();
      if cols.is_empty() {
        continue;
      }
      // alpha I: one entry per column, on the diagonal, all equal
      let i0 = cols[0].1[0].1;
      let ident = contig
        && nc1 == nc2
        && cols.len() == nc2
        && cols
          .iter()
          .enumerate()
          .all(|(j, (c2, e))| *c2 == j && e.len() == 1 && e[0].0 == j && equal(e[0].1, i0));
      st.blocks.push(Block {
        k: (k1, k2),
        cols,
        alpha: ident.then_some(i0),
      });
    }
  }
  // format 10: the diagonal blocks only, equal in pattern and values
  let same = |b: &Block| {
    let b0 = &st.blocks[0].cols;
    b.cols.len() == b0.len()
      && b.cols.iter().zip(b0).all(|((c, e), (c0, e0))| {
        c == c0
          && e.len() == e0.len()
          && e
            .iter()
            .zip(e0)
            .all(|(&(x, i), &(x0, i0))| x == x0 && equal(i, i0))
      })
  };
  // (not with separable terms: they assemble every copy)
  st.opt10 = !fm.per_point
    && fm.rank1.is_empty()
    && fm.elem == [NONE; 2]
    && known
    && *td1 == 1
    && *td2 == 1
    && nv1 == nv2
    && nv1 > 1
    && st.blocks.len() == nv1
    && st.blocks.iter().all(|b| b.k.0 == b.k.1 && same(b));
  if st.opt10 {
    st.blocks.truncate(1);
    st.nv = [1, 1];
  }
  let (nb1, nb2) = (st.nb[0], st.nb[1]);
  let madds: usize = st
    .blocks
    .iter()
    .map(|b| nb1 * nb2 * b.cols.len() * nq)
    .sum();
  st.by_gemm = madds >= gemm_min();
  // several copies: the blocks of one k2 merged (the rows of all k1, the
  // union of their columns)
  if st.nv != [1, 1] {
    for k2 in 0..st.nv[1] {
      let mut cols: Vec<MergedCol> = vec![];
      for b in st.blocks.iter().filter(|b| b.k.1 == k2) {
        for (c2, ents) in &b.cols {
          let k = match cols.iter().position(|(c, _)| c == c2) {
            Some(k) => k,
            None => {
              cols.push((*c2, vec![]));
              cols.len() - 1
            }
          };
          cols[k].1.extend(ents.iter().map(|&(c1, i)| (b.k.0, c1, i)));
        }
      }
      if !cols.is_empty() {
        let nnz: usize = cols.iter().map(|(_, e)| e.len()).sum();
        let dense = nv1 * cols.len() * st.zcols[0].len();
        st.sparse.push(2 * nnz <= dense);
        st.merged.push((k2, cols));
      }
    }
  }
  let ns = if st.nv == [1, 1] {
    st.blocks.len()
  } else {
    st.merged.len()
  };
  st.stash = vec![(vec![], vec![]); ns];
  st
}

/// Point: the factored vector term f, el(i nv + k) += sum_col Z(i, col) coeff
/// C(k td + a + q r) for the columns col = (a, r) of Z
#[inline(never)]
pub(crate) fn factored_vec(gis: &InstructionSet, f: usize, m: &mut ExecState, ext: &mut impl Ext) {
  let fm = &gis.factored[f];
  // at each point: one point per assembly
  let (ipt, nq) = if fm.per_point {
    (0, 1)
  } else {
    (m.ipt, m.nbpt)
  };
  if ipt == 0 && m.fact[f].key != Some((nq, m.layouts)) {
    m.fact[f] = plan(fm, m, nq);
  }
  let rc = m.range(fm.a);
  let st = &m.fact[f];
  let (nb, nv) = (st.nb[0], st.nv[0]);
  let el = &mut m.elems[fm.e as usize];
  if ipt == 0 {
    el.clear();
    el.resize(nb * nv, 0.0);
  }
  let (buf, cv) = (&m.buffer, &m.buffer[rc]);
  z_times_c(
    el,
    buf,
    &st.zcols[0],
    cv,
    &st.cidx,
    (nb, st.td, nv, m.coeff),
  );
  if ipt + 1 == nq {
    let el = through_elem(fm, &m.buffer, &m.ranges, el, 1, &mut m.pt_elem);
    if fm.cond {
      ext.cond_vector(fm.v[0] as usize, el);
    } else {
      ext.vector(fm.v[0] as usize, el);
    }
  }
}

/// The element vector or matrix el on the tests of zv (nd1 x nd2) onto
/// those of v: M1^T el M2 with the matrices of the elementary
/// transformations (as GetFEM ga_instruction_elementary_trans_base), el
/// itself without; w work
#[inline(always)]
fn through_elem<'a>(
  fm: &Factored,
  buf: &[f64],
  ranges: &[super::TensorRange],
  el: &'a [f64],
  nd2: usize,
  w: &'a mut Vec<f64>,
) -> &'a [f64] {
  if fm.elem == [NONE; 2] {
    el
  } else {
    elem_trans(fm, buf, ranges, el, nd2, w)
  }
}

/// through_elem with a transformation (rare: out of line)
#[cold]
#[inline(never)]
fn elem_trans<'a>(
  fm: &Factored,
  buf: &[f64],
  ranges: &[super::TensorRange],
  el: &'a [f64],
  nd2: usize,
  w: &'a mut Vec<f64>,
) -> &'a [f64] {
  let mats = fm
    .elem
    .map(|e| (e != NONE).then(|| &buf[field_range(ranges, e)]));
  let nd1 = el.len() / nd2;
  // M1^T el: rows nr1 -> nc1
  let (mut cur, mut rows) = (el.to_vec(), nd1);
  if let Some(m1) = mats[0] {
    let nc1 = m1.len() / rows;
    let mut o = vec![0.0; nc1 * nd2];
    for c in 0..nd2 {
      for i in 0..nc1 {
        o[i + nc1 * c] = (0..rows)
          .map(|j| m1[j + rows * i] * cur[j + rows * c])
          .sum();
      }
    }
    (cur, rows) = (o, nc1);
  }
  // (.) M2: columns nr2 -> nc2
  if let Some(m2) = mats[1] {
    let nc2 = m2.len() / nd2;
    let mut o = vec![0.0; rows * nc2];
    for c in 0..nc2 {
      for j in 0..nd2 {
        let x = m2[j + nd2 * c];
        if x != 0.0 {
          for i in 0..rows {
            o[i + rows * c] += cur[i + rows * j] * x;
          }
        }
      }
    }
    cur = o;
  }
  *w = cur;
  w
}

/// the range of tensor s (as ExecState::range, borrowing the ranges only)
fn field_range(ranges: &[super::TensorRange], s: TensorId) -> std::ops::Range<usize> {
  let r = ranges[s as usize];
  r.off as usize..(r.off + r.len) as usize
}

/// el(k + nv i) += Z(i, col) coeff C(cidx(col) + k td) over the columns
/// col of Z (nv copies of the element)
fn z_times_c(
  el: &mut [f64],
  buf: &[f64],
  zcols: &[usize],
  cv: &[f64],
  cidx: &[usize],
  (nb, td, nv, coeff): (usize, usize, usize, f64),
) {
  let s = (nb, td, coeff);
  match nv {
    1 => vec_kernel::<1>(el, buf, zcols, cv, cidx, s),
    2 => vec_kernel::<2>(el, buf, zcols, cv, cidx, s),
    3 => vec_kernel::<3>(el, buf, zcols, cv, cidx, s),
    _ => {
      for (&o, &ci) in zcols.iter().zip(cidx) {
        for (i, &y) in buf[o..o + nb].iter().enumerate() {
          for k in 0..nv {
            el[nv * i + k] += coeff * cv[ci + k * td] * y;
          }
        }
      }
    }
  }
}

/// el(k + NV i) += Z(i, col) coeff C(cidx(col) + k td): a column of the base
/// at a time, the NV copies of each base function together
fn vec_kernel<const NV: usize>(
  el: &mut [f64],
  buf: &[f64],
  zcols: &[usize],
  cv: &[f64],
  cidx: &[usize],
  (nb, td, coeff): (usize, usize, f64),
) {
  let (eo, _) = el.as_chunks_mut::<NV>();
  for (&o, &ci) in zcols.iter().zip(cidx) {
    let cc: [f64; NV] = std::array::from_fn(|k| coeff * cv[ci + k * td]);
    if cc.iter().all(|&x| x == 0.0) {
      continue;
    }
    for (e, &y) in eo.iter_mut().zip(&buf[o..o + nb]) {
      for k in 0..NV {
        e[k] += cc[k] * y;
      }
    }
  }
}

/// Point: the factored matrix term f, K(d1, d2) += coeff sum_(c1, c2) Z1(i1,
/// c1) A(s1, s2) Z2(i2, c2) (d = i nv + k), by its nonzero blocks (k1, k2):
/// accumulated (small) or by a GEMM over the points of W = coeff Z1 A_k1k2
/// (on the columns of Z2 that meet a nonzero) and Z2
#[inline(never)]
pub(crate) fn factored_mat(gis: &InstructionSet, f: usize, m: &mut ExecState, ext: &mut impl Ext) {
  let fm = &gis.factored[f];
  // at each point: one point per assembly
  let (ipt, nq) = if fm.per_point {
    (0, 1)
  } else {
    (m.ipt, m.nbpt)
  };
  if ipt == 0 && m.fact[f].key != Some((nq, m.layouts)) {
    m.fact[f] = plan(fm, m, nq);
  }
  let st = &mut m.fact[f];
  let ([nb1, nb2], [nv1, nv2]) = (st.nb, st.nv);
  let nd1 = nb1 * nv1;
  let el = &mut m.elems[fm.e as usize];
  if ipt == 0 {
    el.clear();
    el.resize(nd1 * nb2 * nv2, 0.0);
  }
  // the points by chunks of STASH_POINTS (cut elements: many points)
  let start = ipt - ipt % STASH_POINTS;
  let np = STASH_POINTS.min(nq - start);
  let p = ipt - start;
  // A (its nonzero blocks)
  if fm.a != NONE {
    let ra = field_range(&m.ranges, fm.a);
    let (buf, av, coeff) = (&m.buffer, &m.buffer[ra], m.coeff);
    let [zc1, zc2] = [&st.zcols[0], &st.zcols[1]];
    let col1 = |c: usize| &buf[zc1[c]..zc1[c] + nb1];
    let col2 = |c: usize| &buf[zc2[c]..zc2[c] + nb2];
    let w = &mut m.pt_elem;
    // one copy on each side: the block is the whole element matrix
    let whole = nv1 == 1 && nv2 == 1;
    if !st.by_gemm && !whole {
      // the merged blocks of each k2: W(i1 nv1 + k1, j) = coeff sum A Z1(i1,
      // c1), then the columns (i2 nv2 + k2) of el += W(:, j) Z2(i2, c2_j)
      for (k2, cols) in &st.merged {
        let nk = cols.len();
        w.clear();
        w.resize(nd1 * nk, 0.0);
        for (wj, (_, ents)) in w.chunks_exact_mut(nd1).zip(cols) {
          for &(k1, c1, i) in ents {
            let x = coeff * av[i];
            for (i1, &z) in col1(c1).iter().enumerate() {
              wj[i1 * nv1 + k1] += x * z;
            }
          }
        }
        // the columns i2 nv2 + k2, 6 columns of W at a time
        let y = &mut st.y;
        y.clear();
        cols
          .iter()
          .for_each(|(c2, _)| y.extend_from_slice(col2(*c2)));
        let ldc = nd1 * nv2;
        for (wc, yc) in w.chunks(6 * nd1).zip(y.chunks(6 * nb2)) {
          contract_strided(wc.len() / nd1, el, yc, wc, (ldc, nd1 * k2));
        }
      }
    }
    if st.by_gemm && !whole {
      // per merged k2: W = coeff Z1 A_k2 at the point, stashed with the
      // columns of Z2: A_k2 sparse, from its entries (rows i1 nv1 + k1);
      // dense, by a GEMM (Z1 packed, A_k2 transposed; rows i1 + nb1 k1)
      let nc1 = zc1.len();
      w.clear();
      w.extend(zc1.iter().flat_map(|&o| &buf[o..o + nb1]));
      let merged = st.merged.iter().zip(&st.sparse);
      for (((_, cols), &sparse), (sw, sz)) in merged.zip(&mut st.stash) {
        let nk = cols.len();
        let nw = nv1 * nk;
        sw.resize(nd1 * nk * np, 0.0);
        sz.resize(nb2 * nk * np, 0.0);
        let wp = &mut sw[nd1 * nk * p..nd1 * nk * (p + 1)];
        let at = &mut st.at;
        if sparse {
          wp.fill(0.0);
        } else {
          at.clear();
          at.resize(nw * nc1, 0.0);
        }
        for (j, (c2, ents)) in cols.iter().enumerate() {
          for &(k1, c1, i) in ents {
            let x = coeff * av[i];
            if sparse {
              let wc = &mut wp[nd1 * j + k1..nd1 * (j + 1)];
              let rows = wc.iter_mut().step_by(nv1);
              rows.zip(col1(c1)).for_each(|(y, z)| *y += x * z);
            } else {
              at[k1 + nv1 * j + nw * c1] = x;
            }
          }
          let o = nb2 * (j + nk * p);
          sz[o..o + nb2].copy_from_slice(col2(*c2));
        }
        if !sparse {
          gemm((nb1, nw, nc1), (nb1, nw, nb1), false, w, at, wp);
        }
      }
    }
    for (b, (sw, sz)) in st.blocks.iter().zip(&mut st.stash) {
      if !whole {
        break;
      }
      let nk = b.cols.len();
      if !st.by_gemm {
        // the whole matrix: the columns contracted at once; Z1, Z2 as they
        // are for alpha I
        if nk <= 6 {
          if let Some(i) = b.alpha {
            let (z1, z2) = (
              &buf[zc1[0]..zc1[0] + nb1 * nk],
              &buf[zc2[0]..zc2[0] + nb2 * nk],
            );
            contract(nk, el, z2, z1, coeff * av[i]);
            continue;
          }
          w.resize(nb1 * nk + nb2 * nk, 0.0);
          let (wp, zp) = w.split_at_mut(nb1 * nk);
          for (j, (c2, ents)) in b.cols.iter().enumerate() {
            weighted(&mut wp[nb1 * j..nb1 * (j + 1)], ents, av, coeff, &col1);
            zp[nb2 * j..nb2 * (j + 1)].copy_from_slice(col2(*c2));
          }
          contract(nk, el, &zp[..nb2 * nk], wp, 1.0);
          continue;
        }
        // many columns: one at a time
        for (c2, ents) in &b.cols {
          for (i2, &y) in col2(*c2).iter().enumerate() {
            let col = &mut el[nb1 * i2..nb1 * (i2 + 1)];
            for &(c1, i) in ents {
              let x = coeff * av[i] * y;
              col.iter_mut().zip(col1(c1)).for_each(|(o, z)| *o += x * z);
            }
          }
        }
        continue;
      }
      // W and the columns of Z2, stashed
      sw.resize(nb1 * nk * np, 0.0);
      sz.resize(nb2 * nk * np, 0.0);
      let wp = &mut sw[nb1 * nk * p..nb1 * nk * (p + 1)];
      for (j, (c2, ents)) in b.cols.iter().enumerate() {
        weighted(&mut wp[nb1 * j..nb1 * (j + 1)], ents, av, coeff, &col1);
        let o = nb2 * (j + nk * p);
        sz[o..o + nb2].copy_from_slice(col2(*c2));
      }
    }
    if st.by_gemm && p + 1 == np {
      // W Z2^T over the stashed points: the whole matrix (one copy on each
      // side) directly; per merged k2 its columns (i2 nv2 + k2), directly
      // (sparse) or the rows i1 + nb1 k1 put in the order of the element
      // matrix
      if whole {
        for (b, (sw, sz)) in st.blocks.iter().zip(&st.stash) {
          let kk = b.cols.len() * np;
          gemm((nb1, nb2, kk), (nb1, nb2, nb1), true, sw, sz, el);
        }
      } else {
        let merged = st.merged.iter().zip(&st.sparse);
        for (((k2, cols), &sparse), (sw, sz)) in merged.zip(&st.stash) {
          let kk = cols.len() * np;
          if sparse {
            let el = &mut el[nd1 * k2..];
            gemm((nd1, nb2, kk), (nd1, nb2, nd1 * nv2), true, sw, sz, el);
            continue;
          }
          // (written by the GEMM: no zeroing)
          w.resize(nd1 * nb2, 0.0);
          gemm((nd1, nb2, kk), (nd1, nb2, nd1), false, sw, sz, w);
          for (i2, kc) in w.chunks_exact(nd1).enumerate() {
            let col = &mut el[nd1 * (i2 * nv2 + k2)..nd1 * (i2 * nv2 + k2 + 1)];
            for (k1, kr) in kc.chunks_exact(nb1).enumerate() {
              for (i1, &x) in kr.iter().enumerate() {
                col[i1 * nv1 + k1] += x;
              }
            }
          }
        }
      }
    }
  }
  if st.r1n > 0 {
    separable_terms(fm, st, el, (&m.buffer, &m.ranges, m.coeff), (p, np));
  }
  if ipt + 1 == nq {
    let v = fm.v.map(|v| v as usize);
    if st.opt10 {
      ext.matrix_opt10(v[0], v[1], m.dims[v[0]].qdim, el);
    } else {
      let nd2 = st.nb[1] * st.nv[1];
      let el = through_elem(fm, &m.buffer, &m.ranges, el, nd2, &mut m.pt_elem);
      ext.matrix(v[0], v[1], el);
    }
  }
}

/// The separable terms of the factored matrix term fm at point p of np
/// (rare: out of line): per column c of c1 and c2 (their rank),
/// w1 = Z1 c1(:, c), w2 = Z2 c2(:, c), el += coeff w1 w2^T (accumulated,
/// or one GEMM over the points)
#[inline(never)]
fn separable_terms(
  fm: &Factored,
  st: &mut FactState,
  el: &mut [f64],
  (buf, ranges, coeff): (&[f64], &[super::TensorRange], f64),
  (p, np): (usize, usize),
) {
  let nr = st.r1n;
  let cols = fm
    .rank1
    .iter()
    .zip(&st.r1rank)
    .flat_map(|(cc, &r)| (0..r).map(move |c| (cc, c)));
  for (j, (cc, c)) in cols.enumerate() {
    for (k, &t) in cc.iter().enumerate() {
      let w = &mut st.r1w[k];
      w.clear();
      w.resize(st.nb[k] * st.nv[k], 0.0);
      let cf = if k == 0 { coeff } else { 1.0 };
      let sz = (st.nb[k], st.r1td[k], st.nv[k], cf);
      let s = st.r1s[k];
      let cv = &buf[field_range(ranges, t)][s * c..s * (c + 1)];
      z_times_c(w, buf, &st.zcols[k], cv, &st.r1cidx[k], sz);
    }
    let [w1, w2] = &st.r1w;
    if st.r1gemm {
      let (s1, s2) = &mut st.r1stash;
      let (n1, n2) = (w1.len(), w2.len());
      s1.resize(n1 * nr * np, 0.0);
      s2.resize(n2 * nr * np, 0.0);
      let o = j + nr * p;
      s1[n1 * o..n1 * (o + 1)].copy_from_slice(w1);
      s2[n2 * o..n2 * (o + 1)].copy_from_slice(w2);
    } else {
      for (col, &y) in el.chunks_exact_mut(w1.len()).zip(w2) {
        col.iter_mut().zip(w1).for_each(|(e, x)| *e += x * y);
      }
    }
  }
  if st.r1gemm && p + 1 == np {
    let (n1, n2) = (st.r1w[0].len(), st.r1w[1].len());
    let (s1, s2) = &st.r1stash;
    gemm((n1, n2, nr * np), (n1, n2, n1), true, s1, s2, el);
  }
}

/// w = coeff sum_(c1, i) A(i) Z1(:, c1) over the entries of a column
/// (written by the first: no zeroing)
fn weighted<'a>(
  w: &mut [f64],
  ents: &[(usize, usize)],
  av: &[f64],
  coeff: f64,
  col1: &impl Fn(usize) -> &'a [f64],
) {
  for (n, &(c1, i)) in ents.iter().enumerate() {
    let x = coeff * av[i];
    if n == 0 {
      w.iter_mut().zip(col1(c1)).for_each(|(o, y)| *o = x * y);
    } else {
      w.iter_mut().zip(col1(c1)).for_each(|(o, y)| *o += x * y);
    }
  }
}

/// el(m + M n) += sum_k s a(n + N k) b(m + M k), nk = 1..6 columns of a, b
fn contract(nk: usize, el: &mut [f64], a: &[f64], b: &[f64], s: f64) {
  match nk {
    1 => acc_contract::<1, false>(el, a, b, s, (0, 0)),
    2 => acc_contract::<2, false>(el, a, b, s, (0, 0)),
    3 => acc_contract::<3, false>(el, a, b, s, (0, 0)),
    4 => acc_contract::<4, false>(el, a, b, s, (0, 0)),
    5 => acc_contract::<5, false>(el, a, b, s, (0, 0)),
    _ => acc_contract::<6, false>(el, a, b, s, (0, 0)),
  }
}

/// el(off + m + ldc n) += sum_k s a(n + N k) b(m + M k): contract into
/// every ldc-th column of el, from row off
fn contract_strided(nk: usize, el: &mut [f64], a: &[f64], b: &[f64], ld: (usize, usize)) {
  match nk {
    1 => acc_contract::<1, true>(el, a, b, 1.0, ld),
    2 => acc_contract::<2, true>(el, a, b, 1.0, ld),
    3 => acc_contract::<3, true>(el, a, b, 1.0, ld),
    4 => acc_contract::<4, true>(el, a, b, 1.0, ld),
    5 => acc_contract::<5, true>(el, a, b, 1.0, ld),
    _ => acc_contract::<6, true>(el, a, b, 1.0, ld),
  }
}

#[cfg(test)]
thread_local! {
  /// tests: another GEMM threshold
  pub(crate) static TEST_GEMM_MIN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// products of at least this many multiply-adds per GEMM call by GEMM, the
/// smaller ones accumulated per point (i9-13900K, serial OpenBLAS: 3D
/// stiffness contractions, 1200, faster accumulated; 3D mass, 1500, and
/// elasticity faster by GEMM; m14-fused.md); all accumulated without
/// libxsmm
const GEMM_MIN: usize = 1400;

pub(super) fn gemm_min() -> usize {
  #[cfg(test)]
  if let Some(g) = TEST_GEMM_MIN.get() {
    return g;
  }
  if Gemm::available() {
    GEMM_MIN
  } else {
    usize::MAX
  }
}

/// el[off + m + ldc n] += sum_k (s a[n + N k]) b[m + M k]: the columns n
/// of el (of length ldc, from row off; STRIDED false: ldc = M, off = 0)
fn acc_contract<const I: usize, const STRIDED: bool>(
  el: &mut [f64],
  av: &[f64],
  bv: &[f64],
  s: f64,
  (ldc, off): (usize, usize),
) {
  let (nn, mm) = (av.len() / I, bv.len() / I);
  let (ldc, off) = if STRIDED { (ldc, off) } else { (mm, 0) };
  let bk: [&[f64]; I] = std::array::from_fn(|k| &bv[mm * k..mm * (k + 1)]);
  for (n, col) in el.chunks_exact_mut(ldc).enumerate().take(nn) {
    let col = &mut col[off..off + mm];
    let ak: [f64; I] = std::array::from_fn(|k| s * av[n + nn * k]);
    for (m, o) in col.iter_mut().enumerate() {
      let mut x = ak[0] * bk[0][m];
      for k in 1..I {
        x += ak[k] * bk[k][m];
      }
      *o += x;
    }
  }
}

/// points stashed at most for one product
pub(super) const STASH_POINTS: usize = 128;

/// C (+)= A op(B) (B transposed), the shape's kernel or, without one, a
/// plain loop
pub(super) fn gemm(
  (m, n, k): (usize, usize, usize),
  (lda, ldb, ldc): (usize, usize, usize),
  accumulate: bool,
  a: &[f64],
  b: &[f64],
  c: &mut [f64],
) {
  let s = GemmShape {
    ta: false,
    tb: true,
    m,
    n,
    k,
    lda,
    ldb,
    ldc,
    accumulate,
  };
  if kernel_gemm(&s, a, b, c) {
    return;
  }
  for j in 0..n {
    for i in 0..m {
      let v: f64 = (0..k).map(|l| a[i + l * lda] * b[j + l * ldb]).sum();
      let o = &mut c[i + j * ldc];
      *o = if accumulate { *o + v } else { v };
    }
  }
}
