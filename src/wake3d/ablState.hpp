#if !defined(nekrs_wake3d_ablstate_hpp_)
#define nekrs_wake3d_ablstate_hpp_

#include <cmath>
#include <vector>

namespace wake3d
{

/** An incompressible (Boussinesq) atmospheric boundary layer of nekRS as the conservative variables of a
 *  compressible solver with a stratified hydrostatic base state: dg4est's initial_condition 9.
 *
 *  Axes: nekRS has y up, the receiver z up, and (x, y, z) here is (x, z, y) there.
 *  nekRS: lengths in lref, velocities in uref, temp = theta/thetaRef - 1, pressure over rho uref^2.
 *  Receiver: lengths in gridUnit metres; velocities in V = uref/U metres per second, U its value of uref.
 *
 *  Base state: theta(z) piecewise linear (the receiver's abl_theta_heights / abl_theta_values), Exner
 *  d(pi)/dz = -kappa g/(R theta), pi = 1 (p = p00) at the first height.
 *  nekRS' pressure holds the hydrostatic part of its buoyancy against thetaRef, B(y) = int_0 gacc (theta_base/thetaRef - 1) dy,
 *  which the base state holds too: only pd = p - B - (its mean) is added to the base pressure. */
struct AblState {
  double gamma = 1.4, p00 = 1 / 1.4; // receiver
  double U = 1;                      // uref in the receiver's velocity unit
  double lref = 1, uref = 1, thetaRef = 300, gravityNek = 9.81; // nekRS: m, m/s, K, m/s^2
  double gridUnit = 1;                                          // m
  double latitude = 45;                                         // of the receiver's gravity
  std::vector<double> z, theta;                                 // base profile: grid units, K

  static constexpr double gasConstant = 287.05;

  double gravity() const // as dg4est's, m/s^2
  {
    return 9.80665 - 0.5 * (9.832 - 9.780) * std::cos(2 * latitude * std::acos(-1.0) / 180);
  }

  double V() const
  {
    return uref / U;
  }

  /// segment of the profile that holds zz (the end segments reach beyond the end points)
  size_t segment(double zz) const
  {
    size_t s = 0;
    while (s + 2 < z.size() && zz > z[s + 1]) {
      s++;
    }
    return s;
  }

  double slope(size_t s) const
  {
    return z.size() > 1 ? (theta[s + 1] - theta[s]) / (z[s + 1] - z[s]) : 0.0;
  }

  double baseTheta(double zz) const
  {
    const size_t s = segment(zz);
    return theta[s] + slope(s) * (zz - z[s]);
  }

  /// Exner function of the base state
  double exner(double zz) const
  {
    double integral = 0; // of dz/theta, from z[0]
    const size_t last = segment(zz);
    for (size_t s = 0; s <= last; s++) {
      const double dz = (s < last ? z[s + 1] : zz) - z[s];
      const double r = slope(s) * dz / theta[s];
      integral += std::fabs(r) < 1e-8 ? dz / theta[s] * (1 - 0.5 * r) : std::log1p(r) / slope(s);
    }
    const double kappa = (gamma - 1) / gamma;
    return 1 - kappa * gravity() * gridUnit / gasConstant * integral;
  }

  double basePressure(double zz) const
  {
    return p00 * std::pow(exner(zz), gamma / (gamma - 1));
  }

  /// B(zz) in nekRS' pressure unit, from z = 0 (nekRS' ground)
  double boussinesq(double zz) const
  {
    const auto integral = [&](double to) { // of (theta_base/thetaRef - 1) dz from z[0]
      double sum = 0;
      const size_t last = segment(to);
      for (size_t s = 0; s <= last; s++) {
        const double dz = (s < last ? z[s + 1] : to) - z[s];
        sum += (theta[s] / thetaRef - 1) * dz + 0.5 * slope(s) / thetaRef * dz * dz;
      }
      return sum;
    };
    const double gacc = lref * gravityNek / (uref * uref);
    return gacc * (integral(zz) - integral(0)) * gridUnit / lref;
  }

  /** q = (rho, rho u, rho v, rho w, E) at height zz. u is in the receiver's axes and nekRS' units, temp is
   *  nekRS', pd = p - boussinesq(zz) - mean in nekRS' units. */
  void toConservative(double zz, const double *u, double temp, double pd, double *q) const
  {
    const double pBase = basePressure(zz), pi = exner(zz);
    const double rhoBase = pBase / (gasConstant * baseTheta(zz) / (V() * V()) * pi);
    const double p = pBase + rhoBase * U * U * pd;
    const double kappa = (gamma - 1) / gamma;
    const double Rtheta = gasConstant * thetaRef * (1 + temp) / (V() * V());
    const double rho = p / (Rtheta * std::pow(p / p00, kappa));
    double ke = 0;
    for (int d = 0; d < 3; d++) {
      const double v = U * u[d];
      q[1 + d] = rho * v;
      ke += 0.5 * rho * v * v;
    }
    q[0] = rho;
    q[4] = p / (gamma - 1) + ke;
  }
};

} // namespace wake3d

#endif
