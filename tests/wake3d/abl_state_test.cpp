// g++ -std=c++17 -I ../../src/wake3d abl_state_test.cpp -o abl_state_test && ./abl_state_test
#include "ablState.hpp"
#include <cstdio>

int main()
{
  wake3d::AblState a;
  a.p00 = 1 / 1.4;
  a.uref = 8;
  a.U = 8 / std::sqrt(1.4 * 287.05 * 265);
  a.lref = a.gridUnit = 100;
  a.thetaRef = 263.5;
  a.latitude = 73;
  a.z = {0, 1, 4};
  a.theta = {265, 265, 268};

  int failed = 0;
  auto check = [&](double err, double tol, const char *what) {
    printf("%s %-44s %.2e\n", err <= tol ? "PASS" : "FAIL", what, err);
    failed += !(err <= tol);
  };
  const double g = a.gravity() * a.gridUnit / (a.V() * a.V()), h = 1e-4;
  double eHydro = 0, eB = 0, eState = 0, eTheta = 0;
  for (double z = 0.05; z < 4.5; z += 0.1) {
    const double u[3] = {1, 0.2, 0};
    double q[5];
    a.toConservative(z, u, a.baseTheta(z) / a.thetaRef - 1, 0, q);
    const double ke = 0.5 * (q[1] * q[1] + q[2] * q[2]) / q[0], p = 0.4 * (q[4] - ke);
    eState = std::max(eState, std::fabs(p / a.basePressure(z) - 1));
    // dp/dz = -rho g
    const double dp = (a.basePressure(z + h) - a.basePressure(z - h)) / (2 * h);
    eHydro = std::max(eHydro, std::fabs(dp / (-q[0] * g) - 1));
    const double dB = (a.boussinesq(z + h) - a.boussinesq(z - h)) / (2 * h);
    const double want = a.lref * a.gravityNek / (a.uref * a.uref) * (a.baseTheta(z) / a.thetaRef - 1);
    eB = std::max(eB, std::fabs(dB - want));
    // theta of a perturbed state comes back
    a.toConservative(z, u, 270 / a.thetaRef - 1, 0.3, q);
    const double k2 = 0.5 * (q[1] * q[1] + q[2] * q[2]) / q[0], p2 = 0.4 * (q[4] - k2);
    const double theta = p2 / (q[0] * std::pow(p2 / a.p00, 0.4 / 1.4)) * a.V() * a.V() / a.gasConstant;
    eTheta = std::max(eTheta, std::fabs(theta - 270));
  }
  check(eState, 1e-13, "base theta, pd = 0: base pressure");
  check(eHydro, 1e-7, "base state is hydrostatic (dp/dz = -rho g)");
  check(eB, 1e-7, "dB/dz = buoyancy of the base profile");
  check(eTheta, 1e-9, "theta of the state is nekRS' theta");
  check(std::fabs(a.basePressure(0) - a.p00), 1e-15, "p = p00 at the first height");
  check(std::fabs(a.boussinesq(0)), 1e-15, "B = 0 at the ground");
  return failed ? 1 : 0;
}
