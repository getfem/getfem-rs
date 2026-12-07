//! Raw FFI to the sequential MUMPS C interface (dmumps_c, MUMPS 5.9,
//! 32-bit MUMPS_INT). Struct transcribed from dmumps_c.h; the layout is
//! checked against the C header by ffi/tests.rs.
#![allow(non_camel_case_types)]

use std::os::raw::c_char;

pub type MumpsInt = i32;

#[repr(C)]
pub struct DMUMPS_STRUC_C {
  pub sym: MumpsInt,
  pub par: MumpsInt,
  pub job: MumpsInt,
  pub comm_fortran: MumpsInt,
  pub icntl: [MumpsInt; 60],
  pub keep: [MumpsInt; 500],
  pub cntl: [f64; 15],
  pub dkeep: [f64; 230],
  pub keep8: [i64; 150],
  pub n: MumpsInt,
  pub nblk: MumpsInt,
  pub nz_alloc: MumpsInt,
  pub nz: MumpsInt,
  pub nnz: i64,
  pub irn: *mut MumpsInt,
  pub jcn: *mut MumpsInt,
  pub a: *mut f64,
  pub nz_loc: MumpsInt,
  pub nnz_loc: i64,
  pub irn_loc: *mut MumpsInt,
  pub jcn_loc: *mut MumpsInt,
  pub a_loc: *mut f64,
  pub nelt: MumpsInt,
  pub eltptr: *mut MumpsInt,
  pub eltvar: *mut MumpsInt,
  pub a_elt: *mut f64,
  pub blkptr: *mut MumpsInt,
  pub blkvar: *mut MumpsInt,
  pub perm_in: *mut MumpsInt,
  pub sym_perm: *mut MumpsInt,
  pub uns_perm: *mut MumpsInt,
  pub colsca: *mut f64,
  pub rowsca: *mut f64,
  pub colsca_from_mumps: MumpsInt,
  pub rowsca_from_mumps: MumpsInt,
  pub colsca_loc: *mut f64,
  pub rowsca_loc: *mut f64,
  pub rowind: *mut MumpsInt,
  pub colind: *mut MumpsInt,
  pub pivots: *mut f64,
  pub rhs: *mut f64,
  pub redrhs: *mut f64,
  pub rhs_sparse: *mut f64,
  pub sol_loc: *mut f64,
  pub rhs_loc: *mut f64,
  pub rhsintr: *mut f64,
  pub irhs_sparse: *mut MumpsInt,
  pub irhs_ptr: *mut MumpsInt,
  pub isol_loc: *mut MumpsInt,
  pub irhs_loc: *mut MumpsInt,
  pub glob2loc_rhs: *mut MumpsInt,
  pub glob2loc_sol: *mut MumpsInt,
  pub nrhs: MumpsInt,
  pub lrhs: MumpsInt,
  pub lredrhs: MumpsInt,
  pub nz_rhs: MumpsInt,
  pub lsol_loc: MumpsInt,
  pub nloc_rhs: MumpsInt,
  pub lrhs_loc: MumpsInt,
  pub nsol_loc: MumpsInt,
  pub schur_mloc: MumpsInt,
  pub schur_nloc: MumpsInt,
  pub schur_lld: MumpsInt,
  pub mblock: MumpsInt,
  pub nblock: MumpsInt,
  pub nprow: MumpsInt,
  pub npcol: MumpsInt,
  pub ld_rhsintr: MumpsInt,
  pub info: [MumpsInt; 80],
  pub infog: [MumpsInt; 80],
  pub rinfo: [f64; 40],
  pub rinfog: [f64; 40],
  pub pivnul_list: *mut MumpsInt,
  pub mapping: *mut MumpsInt,
  pub singular_values: *mut f64,
  pub nb_singular_values: MumpsInt,
  pub size_schur: MumpsInt,
  pub listvar_schur: *mut MumpsInt,
  pub schur: *mut f64,
  pub wk_user: *mut f64,
  pub version_number: [c_char; 32],
  pub ooc_tmpdir: [c_char; 1024],
  pub ooc_prefix: [c_char; 256],
  pub write_problem: [c_char; 1024],
  pub lwk_user: MumpsInt,
  pub save_dir: [c_char; 1024],
  pub save_prefix: [c_char; 256],
  pub metis_options: [MumpsInt; 40],
  pub instance_number: MumpsInt,
}

/// DMUMPS_STRUC_C with room behind it: a MUMPS of another layout (another
/// version, 64-bit integers) writes into this allocation at JOB = -1, so
/// the version check after it is safe
#[repr(C)]
pub struct Struc {
  pub c: DMUMPS_STRUC_C,
  room: [u8; 16384],
}

impl std::ops::Deref for Struc {
  type Target = DMUMPS_STRUC_C;
  fn deref(&self) -> &DMUMPS_STRUC_C {
    &self.c
  }
}

impl std::ops::DerefMut for Struc {
  fn deref_mut(&mut self) -> &mut DMUMPS_STRUC_C {
    &mut self.c
  }
}

unsafe extern "C" {
  pub fn dmumps_c(p: *mut DMUMPS_STRUC_C);
}

#[cfg(test)]
mod tests;
