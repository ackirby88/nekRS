#include "elementMap.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace wake3d
{

namespace
{
constexpr int maxNq = 16;
}

ElementMap::ElementMap(int Nq, const double *gll) : Nq_(Nq), Np_(Nq * Nq * Nq), gll_(gll, gll + Nq), bary_(Nq, 1.0)
{
  for (int i = 0; i < Nq; i++) {
    for (int j = 0; j < Nq; j++) {
      if (j != i) {
        bary_[i] /= gll_[i] - gll_[j];
      }
    }
  }
}

void ElementMap::lagrange(double r, double *l, double *d) const
{
  // products, not the barycentric quotient: also valid at (and next to) the nodes
  for (int i = 0; i < Nq_; i++) {
    double value = bary_[i], slope = 0;
    for (int j = 0; j < Nq_; j++) {
      if (j == i) {
        continue;
      }
      slope = slope * (r - gll_[j]) + value;
      value *= r - gll_[j];
    }
    l[i] = value;
    if (d) {
      d[i] = slope;
    }
  }
}

void ElementMap::weights(const double *rst, double *w) const
{
  double l[3][maxNq];
  for (int d = 0; d < 3; d++) {
    lagrange(std::clamp(rst[d], -1.0, 1.0), l[d]);
  }
  for (int k = 0, n = 0; k < Nq_; k++) {
    for (int j = 0; j < Nq_; j++) {
      for (int i = 0; i < Nq_; i++, n++) {
        w[n] = l[0][i] * l[1][j] * l[2][k];
      }
    }
  }
}

void ElementMap::setGeometry(int Nelements, const double *x, const double *y, const double *z)
{
  Nelements_ = Nelements;
  x_[0] = x;
  x_[1] = y;
  x_[2] = z;

  constexpr double big = std::numeric_limits<double>::max();
  all_.lo.fill(big);
  all_.hi.fill(-big);
  boxes_.resize(Nelements);
  for (int e = 0; e < Nelements; e++) {
    Box &b = boxes_[e];
    for (int d = 0; d < 3; d++) {
      const double *p = x_[d] + static_cast<size_t>(e) * Np_;
      const auto [lo, hi] = std::minmax_element(p, p + Np_);
      // (a curved side can bulge out between its nodes)
      const double margin = 0.05 * (*hi - *lo);
      b.lo[d] = *lo - margin;
      b.hi[d] = *hi + margin;
      all_.lo[d] = std::min(all_.lo[d], b.lo[d]);
      all_.hi[d] = std::max(all_.hi[d], b.hi[d]);
    }
  }

  // uniform bins for locate()
  const int n = std::clamp(static_cast<int>(std::cbrt(static_cast<double>(Nelements))), 1, 128);
  nbin_ = {n, n, n};
  binStart_.assign(static_cast<size_t>(n) * n * n + 1, 0);
  binElements_.clear();
  for (int pass = 0; pass < 2; pass++) {
    std::vector<int> next;
    if (pass == 1) {
      for (size_t i = 1; i < binStart_.size(); i++) {
        binStart_[i] += binStart_[i - 1];
      }
      binElements_.resize(binStart_.back());
      next.assign(binStart_.begin(), binStart_.end() - 1);
    }
    for (int e = 0; e < Nelements; e++) {
      const auto a = bin(boxes_[e].lo.data()), b = bin(boxes_[e].hi.data());
      for (int k = a[2]; k <= b[2]; k++) {
        for (int j = a[1]; j <= b[1]; j++) {
          for (int i = a[0]; i <= b[0]; i++) {
            const size_t id = i + static_cast<size_t>(n) * (j + static_cast<size_t>(n) * k);
            if (pass == 0) {
              binStart_[id + 1]++;
            } else {
              binElements_[next[id]++] = e;
            }
          }
        }
      }
    }
  }
}

std::array<int, 3> ElementMap::bin(const double *x) const
{
  std::array<int, 3> b;
  for (int d = 0; d < 3; d++) {
    const double s = (x[d] - all_.lo[d]) / std::max(all_.hi[d] - all_.lo[d], 1e-300);
    b[d] = std::clamp(static_cast<int>(s * nbin_[d]), 0, nbin_[d] - 1);
  }
  return b;
}

void ElementMap::evaluate(int e, const double *rst, double *x, double J[3][3]) const
{
  double l[3][maxNq], dl[3][maxNq];
  for (int d = 0; d < 3; d++) {
    lagrange(rst[d], l[d], dl[d]);
  }
  for (int c = 0; c < 3; c++) {
    const double *p = x_[c] + static_cast<size_t>(e) * Np_;
    double v = 0, vr = 0, vs = 0, vt = 0;
    for (int k = 0; k < Nq_; k++) {
      double a = 0, ar = 0, as = 0;
      for (int j = 0; j < Nq_; j++) {
        double b = 0, br = 0;
        for (int i = 0; i < Nq_; i++) {
          b += l[0][i] * p[i];
          br += dl[0][i] * p[i];
        }
        p += Nq_;
        a += l[1][j] * b;
        ar += l[1][j] * br;
        as += dl[1][j] * b;
      }
      v += l[2][k] * a;
      vr += l[2][k] * ar;
      vs += l[2][k] * as;
      vt += dl[2][k] * a;
    }
    x[c] = v;
    J[c][0] = vr;
    J[c][1] = vs;
    J[c][2] = vt;
  }
}

bool ElementMap::find(int e, const double *xyz, double *rst, double tol) const
{
  rst[0] = rst[1] = rst[2] = 0;
  const Box &b = boxes_[e];
  for (int d = 0; d < 3; d++) {
    if (xyz[d] < b.lo[d] || xyz[d] > b.hi[d]) {
      return false;
    }
  }

  // Newton's method from the nearest node (not farther out than +-1.2: the polynomials grow quickly outside)
  int best = 0;
  double dist = std::numeric_limits<double>::max();
  const size_t first = static_cast<size_t>(e) * Np_;
  for (int n = 0; n < Np_; n++) {
    double r2 = 0;
    for (int d = 0; d < 3; d++) {
      const double dx = x_[d][first + n] - xyz[d];
      r2 += dx * dx;
    }
    if (r2 < dist) {
      dist = r2;
      best = n;
    }
  }
  rst[0] = gll_[best % Nq_];
  rst[1] = gll_[(best / Nq_) % Nq_];
  rst[2] = gll_[best / (Nq_ * Nq_)];

  bool converged = false;
  for (int it = 0; it < 50 && !converged; it++) {
    double x[3], J[3][3];
    evaluate(e, rst, x, J);
    const double f[3] = {xyz[0] - x[0], xyz[1] - x[1], xyz[2] - x[2]};
    const double c00 = J[1][1] * J[2][2] - J[1][2] * J[2][1];
    const double c01 = J[0][2] * J[2][1] - J[0][1] * J[2][2];
    const double c02 = J[0][1] * J[1][2] - J[0][2] * J[1][1];
    const double det = J[0][0] * c00 + J[1][0] * c01 + J[2][0] * c02;
    if (!(std::fabs(det) > 0)) {
      return false;
    }
    const double dr[3] = {(c00 * f[0] + c01 * f[1] + c02 * f[2]) / det,
                          ((J[1][2] * J[2][0] - J[1][0] * J[2][2]) * f[0] +
                           (J[0][0] * J[2][2] - J[0][2] * J[2][0]) * f[1] +
                           (J[0][2] * J[1][0] - J[0][0] * J[1][2]) * f[2]) /
                              det,
                          ((J[1][0] * J[2][1] - J[1][1] * J[2][0]) * f[0] +
                           (J[0][1] * J[2][0] - J[0][0] * J[2][1]) * f[1] +
                           (J[0][0] * J[1][1] - J[0][1] * J[1][0]) * f[2]) /
                              det};
    double change = 0;
    for (int d = 0; d < 3; d++) {
      const double r = std::clamp(rst[d] + std::clamp(dr[d], -0.5, 0.5), -1.2, 1.2);
      change = std::max(change, std::fabs(r - rst[d]));
      rst[d] = r;
    }
    converged = change < 1e-12;
    if (!converged && change < 1e-9 && it > 10) {
      converged = true; // at round-off of large coordinates
    }
  }
  if (!converged) {
    return false;
  }
  // stuck at the limit +-1.2 also counts as converged: it is outside
  return std::fabs(rst[0]) <= 1 + tol && std::fabs(rst[1]) <= 1 + tol && std::fabs(rst[2]) <= 1 + tol;
}

int ElementMap::locate(const double *xyz) const
{
  for (int d = 0; d < 3; d++) {
    if (Nelements_ == 0 || xyz[d] < all_.lo[d] || xyz[d] > all_.hi[d]) {
      return -1;
    }
  }
  const auto b = bin(xyz);
  const size_t id = b[0] + static_cast<size_t>(nbin_[0]) * (b[1] + static_cast<size_t>(nbin_[1]) * b[2]);
  double rst[3];
  for (int i = binStart_[id]; i < binStart_[id + 1]; i++) {
    if (find(binElements_[i], xyz, rst)) {
      return binElements_[i];
    }
  }
  return -1;
}

bool ElementMap::intersects(const double *lo, const double *hi) const
{
  auto hit = [&](const Box &b) {
    for (int d = 0; d < 3; d++) {
      if (hi[d] < b.lo[d] || lo[d] > b.hi[d]) {
        return false;
      }
    }
    return true;
  };
  if (Nelements_ == 0 || !hit(all_)) {
    return false;
  }
  return std::any_of(boxes_.begin(), boxes_.end(), hit);
}

} // namespace wake3d
