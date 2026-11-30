#[derive(Debug)]
pub enum Error {
  InvalidArgument(String),
  Parse(String),
  Singular,
  NotImplemented(&'static str),
  Linalg(getfem_linalg::Error),
}

impl std::fmt::Display for Error {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
      Error::Parse(m) => write!(f, "parse error: {m}"),
      Error::Singular => f.write_str("singular matrix"),
      Error::NotImplemented(m) => write!(f, "not implemented: {m}"),
      Error::Linalg(e) => write!(f, "{e}"),
    }
  }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// the dense algebra's errors as the geometry's own (Singular stops the
/// inversion of a geometric transformation)
impl From<getfem_linalg::Error> for Error {
  fn from(e: getfem_linalg::Error) -> Self {
    match e {
      getfem_linalg::Error::Singular(_) => Error::Singular,
      getfem_linalg::Error::InvalidArgument(m) => Error::InvalidArgument(m),
      e => Error::Linalg(e),
    }
  }
}
