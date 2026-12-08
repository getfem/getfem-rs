// Loads the check library as Python loads a module (RTLD_LOCAL) and runs
// mpi_in_place_check: exit 0 if MPI_IN_PLACE works there.
#include <dlfcn.h>
#include <stdio.h>
int main(int argc, char **argv) {
  void *h = argc > 1 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : NULL;
  if (!h) { fprintf(stderr, "%s\n", dlerror()); return 2; }
  void (*check)(int *) = (void (*)(int *))dlsym(h, "mpi_in_place_check_");
  if (!check) { fprintf(stderr, "%s\n", dlerror()); return 2; }
  int ok = 0;
  check(&ok);
  return ok == 1 ? 0 : 1;
}
