//! gmm's dense LU helpers on column-major n x n slices (gmm_dense_lu.h,
//! bgeot's lu_det/lu_inverse): closed forms up to 3, Lu otherwise.

use crate::tensor::{Lu, Mat};

/// Inverse in place of a column-major n x n matrix, n <= 3, and its
/// determinant (closed forms; inf/NaN entries if singular).
fn small_inverse(a: &mut [f64]) -> f64 {
  match a.len() {
    1 => {
      let det = a[0];
      a[0] = 1.0 / det;
      det
    }
    4 => {
      let (x, b, c, d) = (a[0], a[2], a[1], a[3]);
      let det = x * d - b * c;
      a[0] = d / det;
      a[1] /= -det;
      a[2] /= -det;
      a[3] = x / det;
      det
    }
    9 => {
      let a0 = a[4] * a[8] - a[5] * a[7];
      let a1 = a[5] * a[6] - a[3] * a[8];
      let a2 = a[3] * a[7] - a[4] * a[6];
      let det = a[0] * a0 + a[1] * a1 + a[2] * a2;
      let a3 = a[2] * a[7] - a[1] * a[8];
      let a6 = a[1] * a[5] - a[2] * a[4];
      let a4 = a[0] * a[8] - a[2] * a[6];
      let a7 = a[2] * a[3] - a[0] * a[5];
      let a5 = a[1] * a[6] - a[0] * a[7];
      let a8 = a[0] * a[4] - a[1] * a[3];
      a.copy_from_slice(&[
        a0 / det,
        a3 / det,
        a6 / det,
        a1 / det,
        a4 / det,
        a7 / det,
        a2 / det,
        a5 / det,
        a8 / det,
      ]);
      det
    }
    _ => unreachable!("small_inverse: n <= 3"),
  }
}

/// Determinant of a column-major n x n matrix (bgeot::lu_det): closed
/// forms up to 3, LU otherwise.
pub fn lu_det(a: &[f64], n: usize) -> f64 {
  match n {
    1 => a[0],
    2 => a[0] * a[3] - a[1] * a[2],
    3 => {
      let a0 = a[4] * a[8] - a[5] * a[7];
      let a3 = a[5] * a[6] - a[3] * a[8];
      let a6 = a[3] * a[7] - a[4] * a[6];
      a[0] * a0 + a[1] * a3 + a[2] * a6
    }
    _ => Mat::from_data(&[n, n], a[..n * n].to_vec())
      .and_then(|m| Lu::new(&m))
      .map_or(0.0, |lu| lu.det()),
  }
}

/// Inverse in place of a column-major n x n matrix and its determinant
/// (bgeot::lu_inverse without assertion): singular, the determinant is 0
/// and the entries inf/NaN (n <= 3) or NaN; callers needing an error check
/// the determinant.
pub fn lu_inverse(a: &mut [f64], n: usize) -> f64 {
  let a = &mut a[..n * n];
  if n <= 3 {
    return small_inverse(a);
  }
  match Mat::from_data(&[n, n], a.to_vec()).and_then(|m| Lu::new(&m)) {
    Ok(lu) => {
      a.copy_from_slice(lu.inverse().data());
      lu.det()
    }
    Err(_) => {
      a.fill(f64::NAN);
      0.0
    }
  }
}
