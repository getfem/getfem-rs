// Build-time check of the MUMPS GetFEM-rs links (build.rs compiles, links and
// runs it): the layout of DMUMPS_STRUC_C (against mumps_abi_layout.txt, the
// layout ffi.rs is transcribed from), MUMPS' version, and its orderings: each
// requested on a 10x10 grid Laplacian (PORD stops the process on tiny
// matrices); a sequential one is available if MUMPS used it (INFOG(7), else
// it falls back), a parallel one if MUMPS accepts it (INFOG(1) = -38: not
// built in). One process, also with an MPI MUMPS (no mpirun needed).
#include <stdio.h>
#include <stddef.h>
#include <string.h>
#include <mpi.h>
#include <dmumps_c.h>

// the analysis with ICNTL(7) = ord, ICNTL(28) = par, ICNTL(29) = tool:
// INFOG(1), INFOG(7) in used; version: MUMPS' version
static int analyse(int ord, int par, int tool, int *used, char *version) {
  static int irn[300], jcn[300];
  static double a[300];
  int k = 0;
  for (int i = 0; i < 10; i++) {
    for (int j = 0; j < 10; j++) {
      int p = 10 * i + j + 1;
      irn[k] = jcn[k] = p, a[k++] = 4;
      if (j > 0) irn[k] = p, jcn[k] = p - 1, a[k++] = -1;
      if (i > 0) irn[k] = p, jcn[k] = p - 10, a[k++] = -1;
    }
  }
  DMUMPS_STRUC_C s;
  memset(&s, 0, sizeof s);
  s.comm_fortran = -987654; // MPI_COMM_WORLD
  s.par = 1;
  s.sym = 2;
  s.job = -1;
  dmumps_c(&s);
  strncpy(version, s.version_number, 31);
  s.icntl[0] = s.icntl[1] = s.icntl[2] = -1;
  s.icntl[3] = 0;
  s.n = 100;
  s.nnz = k;
  s.irn = irn;
  s.jcn = jcn;
  s.a = a;
  s.icntl[6] = ord;
  s.icntl[27] = par;
  s.icntl[28] = tool;
  s.job = 1;
  dmumps_c(&s);
  int r = s.infog[0];
  *used = s.infog[6];
  s.job = -2;
  dmumps_c(&s);
  return r;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  printf("size %zu\n", sizeof(DMUMPS_STRUC_C));
  printf("sym %zu\n", offsetof(DMUMPS_STRUC_C, sym));
  printf("par %zu\n", offsetof(DMUMPS_STRUC_C, par));
  printf("job %zu\n", offsetof(DMUMPS_STRUC_C, job));
  printf("comm_fortran %zu\n", offsetof(DMUMPS_STRUC_C, comm_fortran));
  printf("icntl %zu\n", offsetof(DMUMPS_STRUC_C, icntl));
  printf("keep %zu\n", offsetof(DMUMPS_STRUC_C, keep));
  printf("cntl %zu\n", offsetof(DMUMPS_STRUC_C, cntl));
  printf("dkeep %zu\n", offsetof(DMUMPS_STRUC_C, dkeep));
  printf("keep8 %zu\n", offsetof(DMUMPS_STRUC_C, keep8));
  printf("n %zu\n", offsetof(DMUMPS_STRUC_C, n));
  printf("nblk %zu\n", offsetof(DMUMPS_STRUC_C, nblk));
  printf("nz_alloc %zu\n", offsetof(DMUMPS_STRUC_C, nz_alloc));
  printf("nz %zu\n", offsetof(DMUMPS_STRUC_C, nz));
  printf("nnz %zu\n", offsetof(DMUMPS_STRUC_C, nnz));
  printf("irn %zu\n", offsetof(DMUMPS_STRUC_C, irn));
  printf("jcn %zu\n", offsetof(DMUMPS_STRUC_C, jcn));
  printf("a %zu\n", offsetof(DMUMPS_STRUC_C, a));
  printf("nz_loc %zu\n", offsetof(DMUMPS_STRUC_C, nz_loc));
  printf("nnz_loc %zu\n", offsetof(DMUMPS_STRUC_C, nnz_loc));
  printf("irn_loc %zu\n", offsetof(DMUMPS_STRUC_C, irn_loc));
  printf("jcn_loc %zu\n", offsetof(DMUMPS_STRUC_C, jcn_loc));
  printf("a_loc %zu\n", offsetof(DMUMPS_STRUC_C, a_loc));
  printf("nelt %zu\n", offsetof(DMUMPS_STRUC_C, nelt));
  printf("eltptr %zu\n", offsetof(DMUMPS_STRUC_C, eltptr));
  printf("eltvar %zu\n", offsetof(DMUMPS_STRUC_C, eltvar));
  printf("a_elt %zu\n", offsetof(DMUMPS_STRUC_C, a_elt));
  printf("blkptr %zu\n", offsetof(DMUMPS_STRUC_C, blkptr));
  printf("blkvar %zu\n", offsetof(DMUMPS_STRUC_C, blkvar));
  printf("perm_in %zu\n", offsetof(DMUMPS_STRUC_C, perm_in));
  printf("sym_perm %zu\n", offsetof(DMUMPS_STRUC_C, sym_perm));
  printf("uns_perm %zu\n", offsetof(DMUMPS_STRUC_C, uns_perm));
  printf("colsca %zu\n", offsetof(DMUMPS_STRUC_C, colsca));
  printf("rowsca %zu\n", offsetof(DMUMPS_STRUC_C, rowsca));
  printf("colsca_from_mumps %zu\n", offsetof(DMUMPS_STRUC_C, colsca_from_mumps));
  printf("rowsca_from_mumps %zu\n", offsetof(DMUMPS_STRUC_C, rowsca_from_mumps));
  printf("colsca_loc %zu\n", offsetof(DMUMPS_STRUC_C, colsca_loc));
  printf("rowsca_loc %zu\n", offsetof(DMUMPS_STRUC_C, rowsca_loc));
  printf("rowind %zu\n", offsetof(DMUMPS_STRUC_C, rowind));
  printf("colind %zu\n", offsetof(DMUMPS_STRUC_C, colind));
  printf("pivots %zu\n", offsetof(DMUMPS_STRUC_C, pivots));
  printf("rhs %zu\n", offsetof(DMUMPS_STRUC_C, rhs));
  printf("redrhs %zu\n", offsetof(DMUMPS_STRUC_C, redrhs));
  printf("rhs_sparse %zu\n", offsetof(DMUMPS_STRUC_C, rhs_sparse));
  printf("sol_loc %zu\n", offsetof(DMUMPS_STRUC_C, sol_loc));
  printf("rhs_loc %zu\n", offsetof(DMUMPS_STRUC_C, rhs_loc));
  printf("rhsintr %zu\n", offsetof(DMUMPS_STRUC_C, rhsintr));
  printf("irhs_sparse %zu\n", offsetof(DMUMPS_STRUC_C, irhs_sparse));
  printf("irhs_ptr %zu\n", offsetof(DMUMPS_STRUC_C, irhs_ptr));
  printf("isol_loc %zu\n", offsetof(DMUMPS_STRUC_C, isol_loc));
  printf("irhs_loc %zu\n", offsetof(DMUMPS_STRUC_C, irhs_loc));
  printf("glob2loc_rhs %zu\n", offsetof(DMUMPS_STRUC_C, glob2loc_rhs));
  printf("glob2loc_sol %zu\n", offsetof(DMUMPS_STRUC_C, glob2loc_sol));
  printf("nrhs %zu\n", offsetof(DMUMPS_STRUC_C, nrhs));
  printf("lrhs %zu\n", offsetof(DMUMPS_STRUC_C, lrhs));
  printf("lredrhs %zu\n", offsetof(DMUMPS_STRUC_C, lredrhs));
  printf("nz_rhs %zu\n", offsetof(DMUMPS_STRUC_C, nz_rhs));
  printf("lsol_loc %zu\n", offsetof(DMUMPS_STRUC_C, lsol_loc));
  printf("nloc_rhs %zu\n", offsetof(DMUMPS_STRUC_C, nloc_rhs));
  printf("lrhs_loc %zu\n", offsetof(DMUMPS_STRUC_C, lrhs_loc));
  printf("nsol_loc %zu\n", offsetof(DMUMPS_STRUC_C, nsol_loc));
  printf("schur_mloc %zu\n", offsetof(DMUMPS_STRUC_C, schur_mloc));
  printf("schur_nloc %zu\n", offsetof(DMUMPS_STRUC_C, schur_nloc));
  printf("schur_lld %zu\n", offsetof(DMUMPS_STRUC_C, schur_lld));
  printf("mblock %zu\n", offsetof(DMUMPS_STRUC_C, mblock));
  printf("nblock %zu\n", offsetof(DMUMPS_STRUC_C, nblock));
  printf("nprow %zu\n", offsetof(DMUMPS_STRUC_C, nprow));
  printf("npcol %zu\n", offsetof(DMUMPS_STRUC_C, npcol));
  printf("ld_rhsintr %zu\n", offsetof(DMUMPS_STRUC_C, ld_rhsintr));
  printf("info %zu\n", offsetof(DMUMPS_STRUC_C, info));
  printf("infog %zu\n", offsetof(DMUMPS_STRUC_C, infog));
  printf("rinfo %zu\n", offsetof(DMUMPS_STRUC_C, rinfo));
  printf("rinfog %zu\n", offsetof(DMUMPS_STRUC_C, rinfog));
  printf("pivnul_list %zu\n", offsetof(DMUMPS_STRUC_C, pivnul_list));
  printf("mapping %zu\n", offsetof(DMUMPS_STRUC_C, mapping));
  printf("singular_values %zu\n", offsetof(DMUMPS_STRUC_C, singular_values));
  printf("nb_singular_values %zu\n", offsetof(DMUMPS_STRUC_C, nb_singular_values));
  printf("size_schur %zu\n", offsetof(DMUMPS_STRUC_C, size_schur));
  printf("listvar_schur %zu\n", offsetof(DMUMPS_STRUC_C, listvar_schur));
  printf("schur %zu\n", offsetof(DMUMPS_STRUC_C, schur));
  printf("wk_user %zu\n", offsetof(DMUMPS_STRUC_C, wk_user));
  printf("version_number %zu\n", offsetof(DMUMPS_STRUC_C, version_number));
  printf("ooc_tmpdir %zu\n", offsetof(DMUMPS_STRUC_C, ooc_tmpdir));
  printf("ooc_prefix %zu\n", offsetof(DMUMPS_STRUC_C, ooc_prefix));
  printf("write_problem %zu\n", offsetof(DMUMPS_STRUC_C, write_problem));
  printf("lwk_user %zu\n", offsetof(DMUMPS_STRUC_C, lwk_user));
  printf("save_dir %zu\n", offsetof(DMUMPS_STRUC_C, save_dir));
  printf("save_prefix %zu\n", offsetof(DMUMPS_STRUC_C, save_prefix));
  printf("metis_options %zu\n", offsetof(DMUMPS_STRUC_C, metis_options));
  printf("instance_number %zu\n", offsetof(DMUMPS_STRUC_C, instance_number));
  // sequential orderings (ICNTL(7); 1 is the user's), parallel (ICNTL(29))
  const char *seq[7] = {"AMD", 0, "AMF", "SCOTCH", "PORD", "METIS", "QAMD"};
  const char *par[3] = {0, "PT-SCOTCH", "ParMETIS"};
  char version[32] = "";
  int used;
  printf("orderings");
  for (int o = 0; o < 7; o++) {
    if (seq[o] && analyse(o, 1, 0, &used, version) == 0 && used == o) printf(" %s", seq[o]);
  }
  for (int t = 1; t < 3; t++) {
    if (analyse(7, 2, t, &used, version) == 0) printf(" %s", par[t]);
  }
  printf("\nversion %s\n", version);
  MPI_Finalize();
  return 0;
}
