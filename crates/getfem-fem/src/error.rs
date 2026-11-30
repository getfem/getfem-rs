#[derive(Debug)]
pub enum Error {
  InvalidArgument(String),
  NotImplemented(&'static str),
  Geom(getfem_geom::Error),
  Linalg(getfem_linalg::Error),
}

impl std::fmt::Display for Error {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
      Error::NotImplemented(m) => write!(f, "not implemented: {m}"),
      Error::Geom(e) => write!(f, "{e}"),
      Error::Linalg(e) => write!(f, "{e}"),
    }
  }
}

impl std::error::Error for Error {}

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
