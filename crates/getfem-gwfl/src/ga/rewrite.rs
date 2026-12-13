//! Contractions pushed into tensor products (compile time, on a copy of the
//! analysed tree, which stays GetFEM's): with c without test functions,
//! contracting the last indices of x ⊗ y,
//!
//! - (x ⊗ y) : c = x ⊗ (y : c) if the contracted indices are y's,
//! - (x ⊗ y) : c = (x : c) ⊗ y if y is a scalar (per test function),
//! - (s A) : c = s (A : c) for a scalar s,
//!
//! the same for `.` (one index). `((Grad_Test2_u @ Grad_Test_u) : Id) : Id`
//! becomes `tr(Grad_Test2_u) ⊗ tr(Grad_Test_u)`: an outer product of
//! vectors instead of the product of the gradients (81 times larger in 3D).

use crate::lexer::Tok;
use crate::semantic::{Der, Node, Src, Tree, Ty};

// test only: the rewrite off (the reference of the tests)
#[cfg(test)]
thread_local! {
  pub(crate) static OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// the trees rewritten, None if nothing applies to any
pub(crate) fn all(trees: &[Tree]) -> Option<Vec<Tree>> {
  #[cfg(test)]
  if OFF.with(|o| o.get()) {
    return None;
  }
  let rw: Vec<Option<Tree>> = trees.iter().map(push_contractions).collect();
  rw.iter().any(Option::is_some).then(|| {
    rw.into_iter()
      .zip(trees)
      .map(|(r, t)| r.unwrap_or_else(|| t.clone()))
      .collect()
  })
}

/// The trees with the derivatives of the target points of transformations
/// (Interpolate_derivative) written on the test functions of the variable:
/// of a contact transformation (is_contact), Cv Test_u + Cg:Grad_Test_u at
/// the source, Cv Interpolate(Test_u, tr) at the target, the coefficients C
/// computed by the transformation at the point (Ty::InterpDerCoef; the
/// variable of qdim the dimension n); of another, its derivative der (a
/// tree on test function 1; none: zero); None: nothing to rewrite,
/// Some(None): not ported
pub(crate) fn derivatives(
  trees: &[Tree],
  is_contact: impl Fn(&str) -> bool,
  qdim: impl Fn(&str) -> Option<usize>,
  der: &crate::ga::TransDerFn,
) -> Option<Option<Vec<Tree>>> {
  let at = |t: &Tree| -> Vec<usize> {
    let mut found = vec![];
    let mut stack: Vec<usize> = t.root.into_iter().collect();
    while let Some(i) = stack.pop() {
      let n = &t.n[i];
      if n.ty == Ty::InterpolateDerivative {
        found.push(i);
      }
      stack.extend(&n.children);
    }
    found
  };
  if trees.iter().all(|t| at(t).is_empty()) {
    return None;
  }
  let mut out = trees.to_vec();
  for t in &mut out {
    // a derivative may read another transformation (nested): its own
    // derivatives done in the next round
    let mut rounds = 0;
    let mut found = at(t);
    while !found.is_empty() {
      rounds += 1;
      if rounds > MAX_NESTING {
        return Some(None);
      }
      for i in found {
        let n = &t.n[i];
        let ok = if is_contact(&n.interpolate_name_der) {
          qdim(&n.name).is_some_and(|q| contact_derivative(t, i, q))
        } else {
          match der(&n.interpolate_name_der, &n.name, &n.interpolate_name) {
            Some(Some(d)) => graft(t, i, &d),
            Some(None) => {
              t.n[i].ty = Ty::Zero;
              true
            }
            None => false,
          }
        };
        if !ok {
          return Some(None);
        }
      }
      found = at(t);
    }
  }
  Some(Some(out))
}

/// transformations nested at most this deep in derivatives (a cycle: not
/// ported)
const MAX_NESTING: usize = 16;

/// the tree d (on test function 1) in place of node i of t, on the test
/// function of node i; false if of other sizes
fn graft(t: &mut Tree, i: usize, d: &Tree) -> bool {
  let Some(r) = d.root else {
    return false;
  };
  if d.n[r].sizes != t.n[i].sizes {
    return false;
  }
  let test2 = t.n[i].test == 2;
  // the reachable nodes of d, their places in t (the root at i)
  let (mut order, mut stack) = (vec![], vec![r]);
  while let Some(j) = stack.pop() {
    order.push(j);
    stack.extend(&d.n[j].children);
  }
  let mut at = vec![usize::MAX; d.n.len()];
  for &j in &order {
    at[j] = if j == r { i } else { t.push(d.n[j].clone()) };
  }
  let parent = t.n[i].parent;
  for &j in &order {
    let mut z = d.n[j].clone();
    if test2 && z.test == 1 {
      z.test = 2;
      z.name_test2 = std::mem::take(&mut z.name_test1);
      z.interp_test2 = std::mem::take(&mut z.interp_test1);
    }
    z.children = z.children.iter().map(|&c| at[c]).collect();
    z.parent = if j == r {
      parent
    } else {
      z.parent.map(|p| at[p])
    };
    t.n[at[j]] = z;
  }
  true
}

/// the contact derivative at node i of t written on the test functions of
/// its variable (of qdim q), false if not of the form handled
fn contact_derivative(t: &mut Tree, i: usize, q: usize) -> bool {
  let d = t.n[i].clone();
  let nt = d.nb_test_functions();
  let n = match d.sizes[nt..] {
    [n] if n == q => n,
    _ => return false,
  };
  let src = if d.interpolate_name.is_empty() {
    Src::Plain
  } else {
    Src::Interp
  };
  let zeros = |z: &mut Node| z.data = vec![0.0; z.sizes.iter().product()];
  // a node of the tests of d: a test leaf (der) or an operation
  let tested = |t: &mut Tree, ty: Ty, proper: &[usize], children: Vec<usize>| {
    let mut z = d.clone();
    z.ty = ty;
    z.sizes.truncate(nt);
    z.sizes.extend_from_slice(proper);
    zeros(&mut z);
    if matches!(ty, Ty::Field { .. }) {
      z.interpolate_name_der.clear();
    }
    let z = t.push(z);
    for &c in &children {
      t.n[c].parent = Some(z);
    }
    t.n[z].children = children;
    z
  };
  let coef = |t: &mut Tree, part: usize, proper: &[usize]| {
    let mut z = Node::new(Ty::InterpDerCoef, d.pos);
    z.test = 0;
    z.name.clone_from(&d.name);
    z.interpolate_name.clone_from(&d.interpolate_name);
    z.interpolate_name_der.clone_from(&d.interpolate_name_der);
    z.der1 = part;
    z.sizes = proper.to_vec();
    zeros(&mut z);
    t.push(z)
  };
  let field = |der| Ty::Field {
    src,
    der,
    test: true,
  };
  let cv = coef(t, 0, &[n, n]);
  let tv = tested(t, field(Der::Val), &[n], vec![]);
  let mut top = tested(t, Ty::Op(Tok::Mult), &[n], vec![cv, tv]);
  if src == Src::Plain {
    let cg = coef(t, 1, &[n, n, n]);
    let tg = tested(t, field(Der::Grad), &[n, n], vec![]);
    let g = tested(t, Ty::Op(Tok::Colon), &[n], vec![cg, tg]);
    top = tested(t, Ty::Op(Tok::Plus), &[n], vec![top, g]);
  }
  // the subtree in place of node i
  let mut z = t.n[top].clone();
  z.parent = d.parent;
  for &c in &z.children {
    t.n[c].parent = Some(i);
  }
  t.n[i] = z;
  true
}

/// the rewritten tree, None if nothing applies
fn push_contractions(t: &Tree) -> Option<Tree> {
  let r = t.root?;
  let mut w = t.clone();
  let mut changed = false;
  walk(&mut w, r, &mut changed);
  changed.then_some(w)
}

fn walk(t: &mut Tree, i: usize, changed: &mut bool) {
  for c in t.n[i].children.clone() {
    walk(t, c, changed);
  }
  rule(t, i, changed);
}

/// number of contracted indices of a contraction node with these operands
fn contracted(t: &Tree, i: usize) -> Option<(usize, usize, usize)> {
  let k = match t.n[i].ty {
    Ty::Op(Tok::Colon) => 2,
    Ty::Op(Tok::Dot) => 1,
    _ => return None,
  };
  let [a, c] = t.n[i].children[..] else {
    return None;
  };
  let nc = &t.n[c];
  (nc.test == 0 && nc.tensor_order() == k).then_some((k, a, c))
}

fn order(t: &Tree, i: usize) -> usize {
  t.n[i].tensor_order()
}

fn scalar(t: &Tree, i: usize) -> bool {
  t.n[i].test == 0 && t.n[i].tensor_order() == 0
}

fn rule(t: &mut Tree, i: usize, changed: &mut bool) {
  let Some((k, a, c)) = contracted(t, i) else {
    return;
  };
  let op = t.n[i].ty;
  // the rules below only for tensors with tests (without, nothing to gain)
  let tests = t.n[a].nb_test_functions() > 0;
  // a sum, a difference, a negation, a division by a scalar: the
  // contraction of each term ((x + y) : c = x : c + y : c)
  match (t.n[a].ty, &t.n[a].children[..]) {
    _ if !tests => {}
    (Ty::Op(Tok::Plus | Tok::Minus), &[x, y]) => {
      let c2 = t.copy_subtree(c);
      let (zx, zy) = (contraction(t, op, i, x, c), contraction(t, op, i, y, c2));
      return distributed(t, i, t.n[a].ty, vec![zx, zy], &[zx, zy], changed);
    }
    (Ty::Op(Tok::UnaryMinus), &[x]) => {
      let z = contraction(t, op, i, x, c);
      return distributed(t, i, t.n[a].ty, vec![z], &[z], changed);
    }
    (Ty::Op(Tok::Div), &[x, y]) if scalar(t, y) => {
      let z = contraction(t, op, i, x, c);
      return distributed(t, i, t.n[a].ty, vec![z, y], &[z], changed);
    }
    _ => {}
  }
  let [x, y] = t.n[a].children[..] else {
    return;
  };
  // a matrix product: the test-free factor moved onto c, (x M) : c =
  // x : (c M'), (M y) : c = y : (M' c); with tests on both, (x y) : c =
  // x : (c y'), a contraction of the tests of x with those of c y'
  if tests && k == 2 && t.n[a].ty == Ty::Op(Tok::Mult) && order(t, x) == 2 && order(t, y) == 2 {
    let (sx, sy) = (proper(t, x), proper(t, y));
    let (keep, w) = if t.n[y].test == 0 {
      let mt = new_node(t, Ty::Op(Tok::Quote), i, None, &[sy[1], sy[0]], vec![y]);
      (
        x,
        new_node(t, Ty::Op(Tok::Mult), i, None, &[sx[0], sx[1]], vec![c, mt]),
      )
    } else if t.n[x].test == 0 {
      let mt = new_node(t, Ty::Op(Tok::Quote), i, None, &[sx[1], sx[0]], vec![x]);
      (
        y,
        new_node(t, Ty::Op(Tok::Mult), i, None, &[sy[0], sy[1]], vec![mt, c]),
      )
    } else {
      let yt = new_node(t, Ty::Op(Tok::Quote), i, Some(y), &[sy[1], sy[0]], vec![y]);
      (
        x,
        new_node(
          t,
          Ty::Op(Tok::Mult),
          i,
          Some(y),
          &[sx[0], sx[1]],
          vec![c, yt],
        ),
      )
    };
    t.n[i].children = vec![keep, w];
    t.n[keep].parent = Some(i);
    t.n[w].parent = Some(i);
    *changed = true;
    if t.n[w].test == 0 {
      rule(t, i, changed);
    }
    return;
  }
  let (ty, left, right) = match t.n[a].ty {
    Ty::Op(Tok::Mult) if order(t, x) == 0 => {
      let z = contraction(t, op, i, y, c);
      (Ty::Op(Tok::Mult), x, z)
    }
    Ty::Op(Tok::Mult) if order(t, y) == 0 => {
      let z = contraction(t, op, i, x, c);
      (Ty::Op(Tok::Mult), y, z)
    }
    Ty::Op(Tok::TMult) if order(t, y) >= k => {
      let z = contraction(t, op, i, y, c);
      (Ty::Op(Tok::TMult), x, z)
    }
    Ty::Op(Tok::TMult) if order(t, y) == 0 && order(t, x) >= k => {
      let z = contraction(t, op, i, x, c);
      (Ty::Op(Tok::TMult), z, y)
    }
    _ => return,
  };
  t.n[i].ty = ty;
  t.n[i].children = vec![left, right];
  t.n[left].parent = Some(i);
  t.n[right].parent = Some(i);
  *changed = true;
  // the new contraction may push further
  let z = if left == x || left == y { right } else { left };
  rule(t, z, changed);
}

/// node i becomes ty over children; the new contractions zs may push
/// further
fn distributed(
  t: &mut Tree,
  i: usize,
  ty: Ty,
  children: Vec<usize>,
  zs: &[usize],
  changed: &mut bool,
) {
  t.n[i].ty = ty;
  for &ch in &children {
    t.n[ch].parent = Some(i);
  }
  t.n[i].children = children;
  *changed = true;
  for &z in zs {
    rule(t, z, changed);
  }
}

/// the proper sizes of node i (without the test indices)
fn proper(t: &Tree, i: usize) -> Vec<usize> {
  let n = &t.n[i];
  n.sizes[n.sizes.len() - n.tensor_order()..].to_vec()
}

/// a new node ty over children: the tests of node tests (none if None),
/// then the proper sizes
fn new_node(
  t: &mut Tree,
  ty: Ty,
  at: usize,
  tests: Option<usize>,
  proper: &[usize],
  children: Vec<usize>,
) -> usize {
  let mut z = Node::new(ty, t.n[at].pos);
  z.test = 0;
  if let Some(b) = tests {
    let nb = &t.n[b];
    z.sizes = nb.sizes[..nb.nb_test_functions()].to_vec();
    z.test = nb.test;
    z.name_test1 = nb.name_test1.clone();
    z.name_test2 = nb.name_test2.clone();
    z.interp_test1 = nb.interp_test1.clone();
    z.interp_test2 = nb.interp_test2.clone();
    z.nbc1 = nb.nbc1;
  }
  z.sizes.extend_from_slice(proper);
  z.data = vec![0.0; z.sizes.iter().product()];
  z.parent = Some(at);
  let z = t.push(z);
  for &ch in &children {
    t.n[ch].parent = Some(z);
  }
  t.n[z].children = children;
  z
}

/// a new node b op c (op: `:` or `.` over all indices of c), the tests of b
fn contraction(t: &mut Tree, op: Ty, at: usize, b: usize, c: usize) -> usize {
  let nb = &t.n[b];
  let keep = nb.sizes.len() - t.n[c].tensor_order();
  let mut z = Node::new(op, t.n[at].pos);
  z.sizes = nb.sizes[..keep].to_vec();
  z.data = vec![0.0; z.sizes.iter().product()];
  z.test = nb.test;
  z.name_test1 = nb.name_test1.clone();
  z.name_test2 = nb.name_test2.clone();
  z.interp_test1 = nb.interp_test1.clone();
  z.interp_test2 = nb.interp_test2.clone();
  z.nbc1 = nb.nbc1;
  z.children = vec![b, c];
  z.parent = Some(at);
  let z = t.push(z);
  t.n[b].parent = Some(z);
  t.n[c].parent = Some(z);
  z
}

/// Scalar factors without test functions moved out of the products (`*`,
/// `@`, `.`, `:`, `.*`): x op (s B) = s (x op B), x op (B / s) = (x op B) /
/// s, the same on the left. For the factored terms (ga/factor.rs): the
/// products of the stand-ins with constants then fold, the scalars (a field
/// lambda(x)) stay outside, where the structure of the coefficients is read
pub(crate) fn scalars_out(t: &mut Tree) {
  let Some(r) = t.root else {
    return;
  };
  // the nodes in post-order (explicit stack), then the new products
  let (mut order, mut stack) = (vec![], vec![(r, false)]);
  while let Some((i, done)) = stack.pop() {
    if done {
      order.push(i);
    } else {
      stack.push((i, true));
      stack.extend(t.n[i].children.iter().map(|&c| (c, false)));
    }
  }
  let mut work: std::collections::VecDeque<usize> = order.into();
  while let Some(i) = work.pop_front() {
    if let Some(z) = scalar_out(t, i) {
      work.push_back(z);
      work.push_back(i);
    }
  }
}

/// a factor without test functions of size 1 (a scalar, or a field of
/// shape [1]: compiled as a scalar factor)
fn size1(t: &Tree, i: usize) -> bool {
  t.n[i].test == 0 && t.n[i].tensor_proper_size() == 1
}

/// node i = x op (s B) (or with B / s, or on the left) becomes s (x op B) (or
/// (x op B) / s): the new product x op B, None if nothing applies
fn scalar_out(t: &mut Tree, i: usize) -> Option<usize> {
  let product = matches!(
    t.n[i].ty,
    Ty::Op(Tok::Mult | Tok::TMult | Tok::Dot | Tok::Colon | Tok::DotMult)
  );
  let [a, b] = t.n[i].children[..] else {
    return None;
  };
  if !product || size1(t, a) || size1(t, b) {
    return None;
  }
  // the operand s B (or B s, B / s): its scalar and its tensor
  let factor = |o: usize| -> Option<(Tok, usize, usize)> {
    let n = &t.n[o];
    match (n.ty, &n.children[..]) {
      (Ty::Op(Tok::Mult), &[x, y]) if size1(t, x) && !size1(t, y) => Some((Tok::Mult, x, y)),
      (Ty::Op(Tok::Mult), &[x, y]) if size1(t, y) && !size1(t, x) => Some((Tok::Mult, y, x)),
      (Ty::Op(Tok::Div), &[x, y]) if size1(t, y) => Some((Tok::Div, y, x)),
      _ => None,
    }
  };
  let (side, (op, s, bb)) = factor(b)
    .map(|f| (1, f))
    .or_else(|| factor(a).map(|f| (0, f)))?;
  // the product without the scalar: node i's tests and sizes
  let mut z = t.n[i].clone();
  z.children = if side == 1 { vec![a, bb] } else { vec![bb, b] };
  z.parent = Some(i);
  let z = t.push(z);
  for &ch in &t.n[z].children.clone() {
    t.n[ch].parent = Some(z);
  }
  t.n[i].ty = Ty::Op(op);
  t.n[i].children = if op == Tok::Div {
    vec![z, s]
  } else {
    vec![s, z]
  };
  t.n[s].parent = Some(i);
  Some(z)
}
