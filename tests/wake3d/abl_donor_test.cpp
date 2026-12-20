// Runs one exchange window of libnekrs-wake3d-offbody.so on an ABL case (input.nekrs with receive: 0 and
// abl_*) and checks what it donates. Usage: abl_donor_test <lib>   (in the case directory)
#include <mpi.h>
#include <dlfcn.h>
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  void *lib = dlopen(argv[1], RTLD_NOW);
  if (!lib) {
    fprintf(stderr, "%s\n", dlerror());
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
#define SYM(name, type) auto name = reinterpret_cast<type>(dlsym(lib, "driver_interface_" #name))
  SYM(initialize_group_mpi, void (*)(MPI_Fint *));
  SYM(initialize, void (*)());
  SYM(unsteady_update, void (*)(int *));
  SYM(get_mesh, void (*)(int *, int *, int *, int *, int *, int *));
  SYM(get_cells, void (*)(int *, int *, int *, int **));
  SYM(get_pointers, void (*)(double **, double **, int **, int **, int **, int **, void **, void **, void **, void **,
                             void **));
  SYM(shutdown, void (*)());
  MPI_Fint comm = MPI_Comm_c2f(MPI_COMM_WORLD);
  initialize_group_mpi(&comm);
  initialize();
  int step = 1;
  unsteady_update(&step);
  unsteady_update(&step);

  int tag, dim, nnode, nwbc, nobc, ntypes, k = 1, nv, ncell, *conn;
  get_mesh(&tag, &dim, &nnode, &nwbc, &nobc, &ntypes);
  get_cells(&k, &nv, &ncell, &conn);
  double *soln, *xgeom;
  int *iblank, *wall, *outer, *iblankCell;
  void *count, *create, *inclusion, *frac, *convert;
  get_pointers(&soln, &xgeom, &iblank, &wall, &outer, &iblankCell, &count, &create, &inclusion, &frac, &convert);

  int cell = 1, n = 0, np = 0;
  reinterpret_cast<void (*)(int *, int *)>(count)(&n, &np);
  std::vector<double> xyz(3 * np);

  // signed volume of the vertex hexes (negative: wrong node order)
  long bad = 0;
  for (int e = 0; e < ncell; e++) {
    double v[3][3];
    const int corner[3] = {1, 3, 4};
    for (int i = 0; i < 3; i++) {
      for (int d = 0; d < 3; d++) {
        v[i][d] = xgeom[3 * (conn[8 * e + corner[i]] - 1) + d] - xgeom[3 * (conn[8 * e] - 1) + d];
      }
    }
    const double det = v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1]) -
                       v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0]) +
                       v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0]);
    bad += det <= 0;
  }

  // GABLS1 in dg4est's units (abl_reference_temperature_K 265), by height
  const double gamma = 1.4, p00 = 1 / gamma, kappa = 0.4 / 1.4, R = 287.05;
  const double V = std::sqrt(gamma * R * 265), U = 8 / V;
  const double g = (9.80665 - 0.026 * std::cos(146 * std::acos(-1.0) / 180)) * 100 / (V * V);
  auto base = [&](double z, double &th, double &pi) {
    th = z <= 1 ? 265 : 265 + (z - 1);
    const double I = z <= 1 ? z / 265 : 1.0 / 265 + std::log(th / 265);
    pi = 1 - kappa * g * V * V / R * I;
  };
  struct Sum { double theta = 0, u = 0, v = 0, w = 0, dp = 0; long n = 0; };
  std::map<long, Sum> planes;
  double zmin = 1e30, zmax = -1e30, dpMax = 0, thetaErrAloft = 0;
  for (int e = 0; e < ncell; e++) {
    cell = e + 1;
    reinterpret_cast<void (*)(int *, int *, double *)>(create)(&cell, &n, xyz.data());
    for (int i = 0; i < np; i++) {
      const double *q = &soln[5 * (static_cast<size_t>(e) * np + i)], z = xyz[3 * i + 2];
      const double u = q[1] / q[0], v = q[2] / q[0], w = q[3] / q[0];
      const double p = 0.4 * (q[4] - 0.5 * q[0] * (u * u + v * v + w * w));
      const double theta = p / (q[0] * std::pow(p / p00, kappa)) * V * V / R;
      double th, pi;
      base(z, th, pi);
      const double dp = (p - p00 * std::pow(pi, 3.5)) / (q[0] * U * U);
      zmin = std::min(zmin, z);
      zmax = std::max(zmax, z);
      dpMax = std::max(dpMax, std::fabs(dp));
      if (z > 1.2) {
        thetaErrAloft = std::max(thetaErrAloft, std::fabs(theta - th));
      }
      auto &s = planes[std::lround(z * 1e6)];
      s.theta += theta;
      s.u += u / U;
      s.v += v / U;
      s.w += w / U;
      s.dp += dp;
      s.n++;
    }
  }
  printf("# z[100 m]  theta[K]  u/U  v/U  w/U  (p - p_base)/(rho U^2)\n");
  int row = 0;
  for (const auto &[key, s] : planes) {
    if (row++ % 8 == 0) {
      printf("%8.4f %10.4f %8.4f %8.4f %8.4f %11.3e\n", key * 1e-6, s.theta / s.n, s.u / s.n, s.v / s.n, s.w / s.n,
             s.dp / s.n);
    }
  }
  const Sum &top = planes.rbegin()->second;
  int failed = 0;
  auto check = [&](bool ok, const char *what, double val) {
    printf("%s %-52s %.3e\n", ok ? "PASS" : "FAIL", what, val);
    failed += !ok;
  };
  check(std::fabs(zmin) < 1e-9 && std::fabs(zmax - 4) < 1e-9, "z is up: heights from 0 to 4", zmax);
  check(bad == 0 && nwbc == 0 && nobc == 0, "hexes right-handed, no wall or outer nodes", bad);
  check(std::fabs(top.u / top.n - 1) < 0.02 && std::fabs(top.v / top.n) < 0.02, "wind aloft is the geostrophic (8, 0) m/s",
        top.u / top.n);
  check(thetaErrAloft < 0.05, "theta above the inversion base is the initial profile [K]", thetaErrAloft);
  // the hydrostatic part of nekRS' pressure left in would be about 0.6
  check(dpMax < 0.05, "pressure is the base state's: max |p - p_base|/(rho U^2)", dpMax);
  shutdown();
  MPI_Finalize();
  return failed;
}
