#[derive(Debug)]
pub enum Error {
  Syntax {
    expr: String,
    pos: usize,
    msg: String,
  },
  Semantic {
    expr: String,
    pos: usize,
    msg: String,
  },
  /// valid GWFL whose support is deferred to a later milestone or dropped
  Unsupported {
    expr: String,
    pos: usize,
    msg: String,
  },
  InvalidArgument(String),
  Fem(getfem_fem::Error),
  Geom(getfem_geom::Error),
  Linalg(getfem_linalg::Error),
  Internal(String),
}

impl std::fmt::Display for Error {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Error::Syntax { expr, pos, msg } | Error::Semantic { expr, pos, msg } => {
        f.write_str(&caret(expr, *pos, msg))
      }
      Error::Unsupported { expr, pos, msg } => {
        f.write_str(&caret(expr, *pos, &format!("unsupported: {msg}")))
      }
      Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
      Error::Fem(e) => write!(f, "{e}"),
      Error::Geom(e) => write!(f, "{e}"),
      Error::Linalg(e) => write!(f, "{e}"),
      Error::Internal(m) => write!(f, "internal error: {m}"),
    }
  }
}

impl std::error::Error for Error {}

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

/// expression, a caret under pos, then the message
fn caret(expr: &str, pos: usize, msg: &str) -> String {
  let pos = pos.min(expr.len());
  let pad: String = expr[..pos]
    .chars()
    .map(|c| if c == '\n' { '\n' } else { ' ' })
    .collect();
  format!("{expr}\n{pad}|\nerror: {msg}")
}

pub type Result<T> = std::result::Result<T, Error>;
