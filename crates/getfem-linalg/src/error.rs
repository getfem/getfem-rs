#[derive(Debug)]
pub enum Error {
  InvalidArgument(String),
  Singular(String),
  Solver {
    solver: &'static str,
    code: i64,
    msg: String,
  },
}

impl std::fmt::Display for Error {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
      Error::Singular(m) => write!(f, "singular matrix{m}"),
      Error::Solver { solver, msg, .. } => write!(f, "{solver} failed: {msg}"),
    }
  }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
