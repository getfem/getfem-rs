// Links MUMPS and checks it as a configure script would. The sequential one
// (default `dmumps_seq`, Debian libmumps-seq-dev) or with the feature mpi the
// MPI one (default `dmumps`, Debian libmumps-dev). Settings, space-separated
// lists: GETFEM_MUMPS_LIB the libraries (all of a static MUMPS, e.g. "dmumps
// mumps_common pord mpiseq openblas gfortran"), GETFEM_MUMPS_LIB_DIR their
// folders, GETFEM_MUMPS_INCLUDE the folders of dmumps_c.h (and of libseq's
// mpi.h; default /usr/include/mumps_seq for the sequential one). Checks,
// compiled and linked with these settings: src/ffi/mumps_abi_check.c, run
// unless cross-compiling (the struct layout as src/ffi/mumps_abi_layout.txt,
// MUMPS 5.9, its orderings); src/ffi/mumps_seq_check.c, which links only
// against a sequential MUMPS: the kind.
// With the feature mpi: src/ffi/mpi_in_place_check.f (compiled by MPIFC,
// default mpifort) checks MPI_IN_PLACE from Fortran in a shared library.
use std::env;
use std::path::Path;
use std::process::Command;

fn list(var: &str, default: &[&str]) -> Vec<String> {
  println!("cargo:rerun-if-env-changed={var}");
  match env::var(var) {
    Ok(v) => v.split_whitespace().map(String::from).collect(),
    Err(_) => default.iter().map(|s| s.to_string()).collect(),
  }
}

fn main() {
  for f in [
    "build.rs",
    "src/ffi/mumps_abi_check.c",
    "src/ffi/mumps_seq_check.c",
    "src/ffi/mumps_abi_layout.txt",
    "src/ffi/mpi_in_place_check.f",
    "src/ffi/mpi_in_place_loader.c",
  ] {
    println!("cargo:rerun-if-changed={f}");
  }
  let mpi = env::var_os("CARGO_FEATURE_MPI").is_some();
  let libs = list(
    "GETFEM_MUMPS_LIB",
    &[if mpi { "dmumps" } else { "dmumps_seq" }],
  );
  let dirs = list("GETFEM_MUMPS_LIB_DIR", &[]);
  let incs = list(
    "GETFEM_MUMPS_INCLUDE",
    if mpi {
      &[]
    } else {
      &["/usr/include/mumps_seq"]
    },
  );
  for d in &dirs {
    println!("cargo:rustc-link-search=native={d}");
  }
  for l in &libs {
    println!("cargo:rustc-link-lib={l}");
  }
  let setting = format!("GETFEM_MUMPS_LIB=\"{}\"", libs.join(" "));
  // recorded for library_info(): names only, no folders of the build machine
  println!("cargo:rustc-env=GETFEM_MUMPS_LIB_NAMES={}", libs.join(" "));
  // the C compiler (with the feature mpi MPI's wrapper) and the link flags
  let cc = match mpi {
    true => env::var("MPICC").unwrap_or_else(|_| "mpicc".into()).into(),
    false => cc::Build::new().get_compiler().path().to_path_buf(),
  };
  let out = env::var("OUT_DIR").unwrap();
  let exe = |name: &str| Path::new(&out).join(format!("{name}{}", env::consts::EXE_SUFFIX));
  // compiled and linked as the library will be; Err: the compiler's last lines
  let build = |name: &str| -> Result<(), String> {
    let mut c = Command::new(&cc);
    c.arg(format!("src/ffi/{name}.c")).arg("-o").arg(exe(name));
    c.args(incs.iter().map(|d| format!("-I{d}")));
    c.args(dirs.iter().map(|d| format!("-L{d}")));
    c.args(libs.iter().map(|l| format!("-l{l}")));
    let o = c.output().map_err(|e| format!("{}: {e}", cc.display()))?;
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    let tail: Vec<_> = err.lines().rev().take(4).collect();
    o.status
      .success()
      .then_some(())
      .ok_or_else(|| tail.into_iter().rev().collect::<Vec<_>>().join("\n"))
  };
  // layout, version, parallel analysis: compiled always (headers, libraries
  // found), run if native
  if let Err(e) = build("mumps_abi_check") {
    let hint = match env::var_os("GETFEM_MUMPS_LIB") {
      None => format!(
        "\nthe default name {}: if your MUMPS is called otherwise, set GETFEM_MUMPS_LIB \
         (e.g. GETFEM_MUMPS_LIB=dmumps), and GETFEM_MUMPS_LIB_DIR, GETFEM_MUMPS_INCLUDE \
         if not in standard folders",
        libs[0]
      ),
      Some(_) => String::new(),
    };
    panic!(
      "{setting}: cannot build src/ffi/mumps_abi_check.c against this MUMPS (GETFEM_MUMPS_INCLUDE=\"{}\", \
       GETFEM_MUMPS_LIB_DIR=\"{}\"; a static MUMPS needs all its libraries listed; {}):\n{e}{hint}",
      incs.join(" "),
      dirs.join(" "),
      match mpi {
        true => "the feature mpi needs an MPI MUMPS",
        false => "an MPI MUMPS (undefined MPI_Init) does not link without the feature mpi",
      }
    );
  }
  // the kind
  let seq = build("mumps_seq_check").is_ok();
  if seq == mpi {
    let (got, want) = match mpi {
      true => ("sequential", "an MPI one (feature mpi)"),
      false => ("an MPI", "the sequential one (no feature mpi)"),
    };
    panic!("{setting} is {got} MUMPS; the build needs {want}");
  }
  let sentinels = mpi.then(|| mpi_sentinels(Path::new(&out)));
  if env::var("TARGET").ok() != env::var("HOST").ok() {
    println!(
      "cargo:warning=cross-compiling: MUMPS not run at build time (layout, version, orderings unchecked)"
    );
    return;
  }
  let path = match cfg!(target_os = "macos") {
    true => "DYLD_LIBRARY_PATH",
    false => match cfg!(windows) {
      true => "PATH",
      false => "LD_LIBRARY_PATH",
    },
  };
  let sep = if cfg!(windows) { ";" } else { ":" };
  let mut run = Command::new(exe("mumps_abi_check"));
  let old = env::var(path).unwrap_or_default();
  run.env(
    path,
    dirs
      .iter()
      .cloned()
      .chain([old])
      .collect::<Vec<_>>()
      .join(sep),
  );
  let r = run.output().expect("run src/ffi/mumps_abi_check.c");
  let text = String::from_utf8_lossy(&r.stdout);
  assert!(
    r.status.success(),
    "{setting}: src/ffi/mumps_abi_check.c failed:\n{text}"
  );
  let value = |k: &str| {
    let p = format!("{k} ");
    text
      .lines()
      .find_map(|l| l.strip_prefix(&p))
      .unwrap_or("")
      .trim()
      .to_string()
  };
  let version = value("version");
  let layout = std::fs::read_to_string("src/ffi/mumps_abi_layout.txt").unwrap();
  let same = layout.lines().all(|l| text.lines().any(|t| t == l));
  if !version.starts_with("5.9.") || !same {
    panic!(
      "{setting} is MUMPS {version}{}; GetFEM-rs is built for MUMPS 5.9 with 32-bit integers",
      if same {
        ""
      } else {
        ", its struct laid out otherwise"
      }
    );
  }
  let orderings = value("orderings");
  println!("cargo:rustc-env=GETFEM_MUMPS_ORDERINGS={orderings}");
  if let Some(Some(sentinels)) = sentinels {
    mpi_in_place_check(Path::new(&out), &sentinels);
  }
}

fn target_os() -> String {
  env::var("CARGO_CFG_TARGET_OS").unwrap_or_default()
}

// Fortran MPI sentinels (MPI_IN_PLACE, MPI_BOTTOM, ...): COMMON blocks of
// mpif.h, compared by address. A static MPI MUMPS defines them in the module
// linking it; hidden in a shared library (rustc's default), MPI no longer
// recognizes them. On Linux, defined in Rust (src/lib.rs) and so exported,
// they bind to MPI's own. Some(names, sizes) if MPIFC compiled the check.
fn mpi_sentinels(out: &Path) -> Option<Vec<(String, usize)>> {
  println!("cargo:rerun-if-env-changed=MPIFC");
  let fc = env::var("MPIFC").unwrap_or_else(|_| "mpifort".into());
  let obj = out.join("mpi_in_place_check.o");
  let compiled = Command::new(&fc)
    .args(["-c", "-fPIC", "src/ffi/mpi_in_place_check.f", "-o"])
    .arg(&obj)
    .status()
    .is_ok_and(|s| s.success());
  let sentinels: Vec<(String, usize)> = match (compiled, target_os().as_str()) {
    (true, "linux") => {
      // nm -P: name type value size (hex); C: common
      let o = Command::new("nm").arg("-P").arg(&obj).output().expect("nm");
      String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|l| match l.split_whitespace().collect::<Vec<_>>()[..] {
          [name, "C", _, size] => Some((name.to_string(), usize::from_str_radix(size, 16).ok()?)),
          _ => None,
        })
        .collect()
    }
    _ => vec![],
  };
  let rs: String = sentinels
    .iter()
    .map(|(n, k)| {
      format!(
        "#[unsafe(no_mangle)]\n#[used]\nstatic mut {n}: Sentinel<{k}> = Sentinel([0; {k}]);\n"
      )
    })
    .collect();
  std::fs::write(out.join("mpi_sentinels.rs"), rs).unwrap();
  // on Linux the sentinels need it, else only the check
  let msg = format!("no MPI Fortran compiler ({fc}; set MPIFC): needed with the feature mpi");
  match (compiled, target_os() == "linux") {
    (true, _) => {}
    (false, true) => panic!("{msg}"),
    (false, false) => println!("cargo:warning={msg} (MPI_IN_PLACE from Fortran unchecked)"),
  }
  compiled.then_some(sentinels)
}

// The check library as rustc builds a cdylib: all hidden but the entry and
// the sentinels; loaded RTLD_LOCAL. Linux: an error, else a warning.
fn mpi_in_place_check(out: &Path, sentinels: &[(String, usize)]) {
  if target_os() == "windows" {
    return;
  }
  let fc = env::var("MPIFC").unwrap_or_else(|_| "mpifort".into());
  let lib = out.join("libmpi_in_place_check.so");
  let mut link = Command::new(&fc);
  link
    .args(["-shared", "-fPIC", "-o"])
    .arg(&lib)
    .arg(out.join("mpi_in_place_check.o"));
  if target_os() == "linux" {
    // the sentinels as src/lib.rs defines them, exported
    let c: String = sentinels
      .iter()
      .map(|(n, k)| format!("__attribute__((aligned(16))) char {n}[{k}] = {{0}};\n"))
      .collect();
    std::fs::write(out.join("mpi_sentinels.c"), c).unwrap();
    let names: String = sentinels.iter().map(|(n, _)| format!(" {n};")).collect();
    let script = out.join("mpi_in_place_check.map");
    std::fs::write(
      &script,
      format!("{{ global: mpi_in_place_check_;{names} local: *; }};\n"),
    )
    .unwrap();
    link
      .arg("-x")
      .arg("c")
      .arg(out.join("mpi_sentinels.c"))
      .arg("-x")
      .arg("none");
    link.arg(format!("-Wl,--version-script={}", script.display()));
  } else {
    link.arg("-Wl,-exported_symbol,_mpi_in_place_check_");
  }
  let cc = cc::Build::new().get_compiler().path().to_path_buf();
  let loader = out.join("mpi_in_place_loader");
  let mut build = Command::new(cc);
  build
    .arg("src/ffi/mpi_in_place_loader.c")
    .arg("-o")
    .arg(&loader);
  if target_os() == "linux" {
    build.arg("-ldl");
  }
  let succeeds = |c: &mut Command| c.status().is_ok_and(|s| s.success());
  let ok = succeeds(&mut link) && succeeds(&mut build) && succeeds(Command::new(&loader).arg(&lib));
  let msg = "MPI_IN_PLACE from Fortran code in a shared library not recognized by MPI: \
             a static MPI MUMPS gives wrong results in shared libraries (e.g. the Python module); \
             use a shared MUMPS";
  match (ok, target_os() == "linux") {
    (true, _) => {}
    (false, true) => panic!("{msg}"),
    (false, false) => println!("cargo:warning={msg}"),
  }
}
