//! The MUMPS library of this process (library_info): what the build linked
//! and found (build.rs: library names and orderings, no folders), what this
//! process has seen of it (version, orderings used), no extra MUMPS calls.

use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// MUMPS' orderings: sequential (ICNTL(7) / INFOG(7) = 0, 2, 3, 4, 5, 6),
/// parallel (ICNTL(29) / INFOG(7) with INFOG(32) = 2: 1, 2)
const ORDERINGS: [&str; 8] = [
  "AMD",
  "AMF",
  "SCOTCH",
  "PORD",
  "METIS",
  "QAMD",
  "PT-SCOTCH",
  "ParMETIS",
];

/// the orderings used in this process (bits of ORDERINGS)
static USED: AtomicU8 = AtomicU8::new(0);
/// MUMPS' version, at its first initialization in this process
static VERSION: OnceLock<String> = OnceLock::new();

pub(crate) fn note_version(v: &str) {
  let _ = VERSION.set(v.trim().to_string());
}

/// after a successful analysis: INFOG(32), INFOG(7)
pub(crate) fn note_analysis(infog32: i32, infog7: i32) {
  let i = match (infog32, infog7) {
    (2, 1) => 6,
    (2, 2) => 7,
    (_, 0) => 0,
    (_, o @ 2..=6) => o as usize - 1,
    _ => return,
  };
  USED.fetch_or(1 << i, Ordering::Relaxed);
}

/// The MUMPS library of this process
#[derive(Clone, Debug)]
pub struct LibraryInfo {
  /// the libraries the build linked (GETFEM_MUMPS_LIB, names only)
  pub requested: &'static str,
  /// the file dmumps_c is loaded from; None: not a shared library (linked
  /// statically)
  pub path: Option<String>,
  /// MUMPS' version; None: not initialized yet in this process
  pub version: Option<String>,
  /// the MPI MUMPS (feature mpi), else the sequential one
  pub mpi: bool,
  /// the orderings available at build time; None: not checked
  /// (cross-compiled)
  pub orderings_at_build: Option<Vec<&'static str>>,
  /// the orderings this process has used so far
  pub orderings: Vec<&'static str>,
}

/// The MUMPS library of this process: build record, loaded file, what this
/// process has seen of it
pub fn library_info() -> LibraryInfo {
  let used = USED.load(Ordering::Relaxed);
  LibraryInfo {
    requested: env!("GETFEM_MUMPS_LIB_NAMES"),
    path: crate::threads::library_path(c"dmumps_c"),
    version: VERSION.get().cloned(),
    mpi: cfg!(feature = "mpi"),
    orderings_at_build: option_env!("GETFEM_MUMPS_ORDERINGS")
      .map(|s| s.split_whitespace().collect()),
    orderings: (0..ORDERINGS.len())
      .filter(|i| used & (1 << i) != 0)
      .map(|i| ORDERINGS[i])
      .collect(),
  }
}

impl fmt::Display for LibraryInfo {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let list = |v: &[&str]| match v.is_empty() {
      true => "none".to_string(),
      false => v.join(" "),
    };
    write!(
      f,
      "MUMPS {} {} ({}), orderings at build: {}, used: {}, built with GETFEM_MUMPS_LIB=\"{}\"",
      self.version.as_deref().unwrap_or("(not initialized yet)"),
      self.path.as_deref().unwrap_or("(linked statically)"),
      if self.mpi { "MPI" } else { "sequential" },
      self
        .orderings_at_build
        .as_deref()
        .map_or("unchecked".into(), list),
      list(&self.orderings),
      self.requested
    )
  }
}
