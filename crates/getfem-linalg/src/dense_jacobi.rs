//! The cyclic Jacobi method for small symmetric matrices, column-major:
//! eigenvalues and eigenvectors.

use crate::tensor::Mat;

/// Eigenvalues and eigenvectors (columns of Q) of A of size n <= 3 if
/// symmetric (to rounding, relative to its largest entry), by the cyclic
/// Jacobi method on its symmetric part; None otherwise
#[inline]
pub fn symmetric_eigen(a: &[f64], n: usize) -> Option<([f64; 9], [f64; 3])> {
  debug_assert!(n <= 3);
  let (mut amax, mut dmax) = (0.0f64, 0.0f64);
  for j in 0..n {
    for i in 0..n {
      amax = amax.max(a[i + n * j].abs());
      dmax = dmax.max((a[i + n * j] - a[j + n * i]).abs());
    }
  }
  if dmax > 4.0 * f64::EPSILON * amax {
    return None;
  }
  let mut s = [0.0; 9];
  for j in 0..n {
    for i in 0..n {
      s[i + n * j] = (a[i + n * j] + a[j + n * i]) / 2.0;
    }
  }
  let mut q = [0.0; 9];
  match n {
    1 => jacobi(&mut s, &mut q, 1),
    2 => jacobi(&mut s, &mut q, 2),
    _ => jacobi(&mut s, &mut q, 3),
  }
  let mut l = [0.0; 3];
  (0..n).for_each(|i| l[i] = s[i * (n + 1)]);
  Some((q, l))
}

/// The cyclic Jacobi method on the symmetric s (n x n, column-major): s
/// diagonal, q (zero on entry) its eigenvectors; inlined, so that a constant
/// n unrolls the loops
#[inline(always)]
fn jacobi(s: &mut [f64], q: &mut [f64], n: usize) {
  (0..n).for_each(|i| q[i * (n + 1)] = 1.0);
  let frob2: f64 = s[..n * n].iter().map(|x| x * x).sum();
  for _ in 0..50 {
    let mut off = 0.0;
    for j in 1..n {
      for p in 0..j {
        off += s[p + n * j] * s[p + n * j];
      }
    }
    if off <= f64::EPSILON.powi(3) * frob2 {
      break;
    }
    for j in 1..n {
      for p in 0..j {
        let apj = s[p + n * j];
        if apj == 0.0 {
          continue;
        }
        // the rotation in the (p, j) plane zeroing s_pj
        let th = (s[j + n * j] - s[p + n * p]) / (2.0 * apj);
        let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
        let c = 1.0 / (t * t + 1.0).sqrt();
        let sn = t * c;
        for k in 0..n {
          let (x, y) = (s[k + n * p], s[k + n * j]);
          s[k + n * p] = c * x - sn * y;
          s[k + n * j] = sn * x + c * y;
        }
        for k in 0..n {
          let (x, y) = (s[p + n * k], s[j + n * k]);
          s[p + n * k] = c * x - sn * y;
          s[j + n * k] = sn * x + c * y;
        }
        s[p + n * j] = 0.0;
        s[j + n * p] = 0.0;
        for k in 0..n {
          let (x, y) = (q[k + n * p], q[k + n * j]);
          q[k + n * p] = c * x - sn * y;
          q[k + n * j] = sn * x + c * y;
        }
      }
    }
  }
}

/// symmetric_eigen if positive definite (the domain of the spectral log)
#[inline]
pub fn positive_eigen(a: &[f64], n: usize) -> Option<([f64; 9], [f64; 3])> {
  symmetric_eigen(a, n).filter(|(_, l)| l[..n].iter().all(|&x| x > 0.0))
}

/// Eigenvalues of a symmetric matrix (its symmetric part), ascending
pub fn sym_eigenvalues(a: &Mat) -> Vec<f64> {
  let n = a.nrows();
  let d = a.data();
  let mut s: Vec<f64> = (0..n * n)
    .map(|k| (d[k] + d[k / n + n * (k % n)]) / 2.0)
    .collect();
  let mut q = vec![0.0; n * n];
  jacobi(&mut s, &mut q, n);
  let mut ev: Vec<f64> = (0..n).map(|i| s[i * (n + 1)]).collect();
  ev.sort_by(f64::total_cmp);
  ev
}
