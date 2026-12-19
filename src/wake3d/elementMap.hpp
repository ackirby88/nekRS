#if !defined(nekrs_wake3d_elementmap_hpp_)
#define nekrs_wake3d_elementmap_hpp_

#include <array>
#include <vector>

namespace wake3d
{

/** Geometry of high-order hexahedra given by their GLL nodes: shape functions
 *  and the inverse of the isoparametric map (used as donor search and weights
 *  by TIOGA). Node (i,j,k) of an element is i + Nq*(j + Nq*k). */
class ElementMap
{
public:
  ElementMap() = default;
  ElementMap(int Nq, const double *gll);

  /// coordinates of all nodes, Np per element; kept by pointer
  void setGeometry(int Nelements, const double *x, const double *y, const double *z);

  /// 1D Lagrange polynomials (and derivatives, if d is not null) at r
  void lagrange(double r, double *l, double *d = nullptr) const;

  /// Np weights of the nodes at the natural coordinates rst (clamped to the element)
  void weights(const double *rst, double *w) const;

  /// Natural coordinates of a point. True if it is inside of the element, up to tol.
  bool find(int e, const double *xyz, double *rst, double tol = 1e-6) const;

  /// An element that holds the point, or -1.
  int locate(const double *xyz) const;

  /// Does the box intersect the bounding box of an element?
  bool intersects(const double *lo, const double *hi) const;

private:
  struct Box {
    std::array<double, 3> lo, hi;
  };
  void evaluate(int e, const double *rst, double *x, double J[3][3]) const;
  std::array<int, 3> bin(const double *x) const;

  int Nq_ = 0, Np_ = 0, Nelements_ = 0;
  std::vector<double> gll_, bary_;
  const double *x_[3] = {nullptr, nullptr, nullptr};
  std::vector<Box> boxes_;

  Box all_{};
  std::array<int, 3> nbin_{1, 1, 1};
  std::vector<int> binStart_, binElements_;
};

} // namespace wake3d

#endif
