// Build-time check of the MUMPS kind (build.rs only links it): it links
// only against a sequential MUMPS, whose MPI stubs (libseq) define the
// Fortran common block mpif_libseq.
extern char mpif_libseq_;
int main(void) {
  return mpif_libseq_;
}
