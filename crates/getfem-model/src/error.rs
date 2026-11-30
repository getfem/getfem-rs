#[derive(Debug)]
pub enum Error {
  NotImplemented(&'static str),
  InvalidArgument(String),
  Gwfl(getfem_gwfl::Error),
  Fem(getfem_fem::Error),
  Geom(getfem_geom::Error),
  Linalg(getfem_linalg::Error),
  Solve(String),
}

impl std::fmt::Display for Error {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Error::NotImplemented(m) => write!(f, "not implemented: {m}"),
      Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
      Error::Gwfl(e) => write!(f, "{e}"),
      Error::Fem(e) => write!(f, "{e}"),
      Error::Geom(e) => write!(f, "{e}"),
      Error::Linalg(e) => write!(f, "{e}"),
      Error::Solve(m) => f.write_str(m),
    }
  }
}

impl std::error::Error for Error {}

impl From<getfem_gwfl::Error> for Error {
  fn from(e: getfem_gwfl::Error) -> Self {
    Error::Gwfl(e)
  }
}

impl From<getfem_fem::Error> for Error {
  fn from(e: getfem_fem::Error) -> Self {
    Error::Fem(e)
  }
}

impl From<getfem_geom::Error> for Error {
  fn from(e: getfem_geom::Error) -> Self {
    Error::Geom(e)
  }
}

impl From<getfem_linalg::Error> for Error {
  fn from(e: getfem_linalg::Error) -> Self {
    Error::Linalg(e)
  }
}

pub type Result<T> = std::result::Result<T, Error>;
