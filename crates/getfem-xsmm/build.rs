// builds libxsmm 2.1.0 header-only (libxsmm.c) on the architectures where
// it generates kernels (x86_64, aarch64), cfg xsmm.
// Its release tarball: GETFEM_LIBXSMM_TARBALL (offline builds, packages),
// else downloaded once into target/<profile>/build; checked by sha256.
use std::path::{Path, PathBuf};
use std::process::Command;

const XSMM: &str = "libxsmm-2.1.0";
const URL: &str = "https://github.com/libxsmm/libxsmm/archive/refs/tags/2.1.0.tar.gz";
const SHA256: &str = "704ed8f99b61a767798ed1ee1cadc5d185ca449f466a2bae37930f68c65961e9";

fn run(cmd: &mut Command) -> String {
  let out = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
  assert!(
    out.status.success(),
    "{cmd:?}: {}",
    String::from_utf8_lossy(&out.stderr)
  );
  String::from_utf8_lossy(&out.stdout).into_owned()
}

// the file on stdin: sha256sum prefixes its line with \ for a name with \
fn sha256(f: &Path) -> Option<String> {
  let file = std::fs::File::open(f).ok()?;
  run(Command::new("sha256sum").stdin(file))
    .split_whitespace()
    .next()
    .map(str::to_owned)
}

fn sha256_ok(f: &Path) -> bool {
  sha256(f).as_deref() == Some(SHA256)
}

// HACK, to remove with the first libxsmm release after 2.1.0: on Windows,
// 2.1.0's PowerPC generator does not compile (it assumes a 64-bit long);
// its files from the fix 5fdf801e9c (PR #1114) replace the released ones.
// No offline support.
const LLP64_FIX: &str = "5fdf801e9c2bf91a929018ade31ebf1c24235f0a";
const LLP64_FILES: [(&str, &str); 4] = [
  (
    "generator_gemm_mma_microkernel.c",
    "18fc8eac894115c7122a0ab19a84b073eae9f534b8d74db91ec1d2e7f5d307c7",
  ),
  (
    "generator_ppc64le_instructions.c",
    "17e7edcce20857c2659026d04911eeaf7aca4a5191ddbe3975fdabdf378f7528",
  ),
  (
    "generator_ppc64le_instructions.h",
    "136d58f981a7333f372aea79d6f648800c79134b1de0d4fd14b23fc23924af3c",
  ),
  (
    "generator_ppc64le_reference.c",
    "5a8ff7d0969d7220c28d6db3e02f9a91379c03d7f9f92928516cf3dd141be419",
  ),
];

fn llp64_fix(src: &Path) {
  for (f, sum) in LLP64_FILES {
    let url = format!("https://raw.githubusercontent.com/libxsmm/libxsmm/{LLP64_FIX}/src/{f}");
    run(
      Command::new("curl")
        .args(["-sSfL", "-o"])
        .arg(src.join(f))
        .arg(&url),
    );
    assert!(
      sha256(&src.join(f)).as_deref() == Some(sum),
      "{url}: sha256 is not {sum}"
    );
  }
}

fn tarball(out: &Path) -> PathBuf {
  println!("cargo::rerun-if-env-changed=GETFEM_LIBXSMM_TARBALL");
  if let Some(t) = std::env::var_os("GETFEM_LIBXSMM_TARBALL") {
    let t = PathBuf::from(t);
    assert!(
      sha256_ok(&t),
      "GETFEM_LIBXSMM_TARBALL {t:?}: not {XSMM}.tar.gz (sha256 {SHA256})"
    );
    return t;
  }
  let cache = out
    .ancestors()
    .nth(2)
    .unwrap()
    .join(format!("{XSMM}.tar.gz"));
  if !sha256_ok(&cache) {
    let part = cache.with_extension("part");
    let ok = Command::new("curl")
      .args(["-sSfL", "-o"])
      .arg(&part)
      .arg(URL)
      .status();
    assert!(
      matches!(ok, Ok(s) if s.success()),
      "download of {URL} failed; offline: set GETFEM_LIBXSMM_TARBALL to that file"
    );
    assert!(sha256_ok(&part), "{URL}: sha256 is not {SHA256}");
    std::fs::rename(&part, &cache).unwrap();
  }
  cache
}

fn main() {
  println!("cargo::rustc-check-cfg=cfg(xsmm)");
  let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
  if arch == "x86_64" || arch == "aarch64" {
    println!("cargo::rerun-if-changed=libxsmm.c");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let t = tarball(&out);
    let (inc, src) = (format!("{XSMM}/include"), format!("{XSMM}/src"));
    // run in the tarball's folder: GNU tar reads D:\... as host:file
    let dir = t.parent().filter(|d| !d.as_os_str().is_empty());
    run(
      Command::new("tar")
        .current_dir(dir.unwrap_or(Path::new(".")))
        .arg("xzf")
        .arg(t.file_name().unwrap())
        .arg("-C")
        .arg(&out)
        .args([&inc, &src]),
    );
    let windows = std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows";
    if windows {
      llp64_fix(&out.join(&src));
    }
    cc::Build::new()
      .file("libxsmm.c")
      .include(out.join(&inc))
      .opt_level(2)
      .debug(false)
      .warnings(false)
      .compile("xsmm");
    // the system libraries of libxsmm; Windows (MinGW): no libdl, advapi32
    // (its large pages: OpenProcessToken, AdjustTokenPrivileges)
    let libs: &[&str] = if windows {
      &["pthread", "m", "advapi32"]
    } else {
      &["pthread", "dl", "m"]
    };
    for l in libs {
      println!("cargo:rustc-link-lib={l}");
    }
    println!("cargo::rustc-cfg=xsmm");
  }
}
