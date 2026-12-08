! Built into a shared library with hidden symbols (as rustc builds one) and
! loaded by mpi_in_place_loader.c: ok = 1 if MPI recognizes MPI_IN_PLACE
! from Fortran code there. Its object's COMMON symbols: mpif.h's sentinels.
      subroutine mpi_in_place_check(ok)
      include 'mpif.h'
      integer ok, x, ierr
      logical init
      call MPI_INITIALIZED(init, ierr)
      if (.not. init) call MPI_INIT(ierr)
      x = 1
! not recognized: the (zero) sentinel is summed instead, x = 0
      call MPI_ALLREDUCE(MPI_IN_PLACE, x, 1, MPI_INTEGER, MPI_SUM,
     &                   MPI_COMM_WORLD, ierr)
      ok = x
      call MPI_FINALIZE(ierr)
      end
