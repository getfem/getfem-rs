#[derive(Debug)]
pub enum Error {
  Io(String),
  Format(String),
  Geom(getfem_geom::Error),
  Fem(getfem_fem::Error),
}

impl std::fmt::Display for Error {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Error::Io(m) => f.write_str(m),
      Error::Format(m) => write!(f, "format error: {m}"),
      Error::Geom(e) => write!(f, "{e}"),
      Error::Fem(e) => write!(f, "{e}"),
    }
  }
}

impl std::error::Error for Error {}

impl From<getfem_geom::Error> for Error {
  fn from(e: getfem_geom::Error) -> Self {
    Error::Geom(e)
  }
}

impl From<getfem_fem::Error> for Error {
  fn from(e: getfem_fem::Error) -> Self {
    Error::Fem(e)
  }
}

pub type Result<T> = std::result::Result<T, Error>;
