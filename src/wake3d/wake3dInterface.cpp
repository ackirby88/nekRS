/*
   nekRS as a flow solver of the WAKE3D overset driver (driver_interface_*).

   - The elements are TIOGA's high-order cells: their GLL nodes are the receptor
     and the donor points.
   - WAKE3D exchanges the conservative variables (rho, rho u, rho v, rho w, E) of
     compressible solvers in their units. nekRS solves for u, p in units of the
     free stream (U = 1, rho = 1); see toConservative/fromConservative.
   - Received values enter as the velocity on "interpolation" boundaries (NekNek's
     type "int"), and by a forcing at all nodes of receptor elements, anywhere in
     the mesh. The flow in hole elements is free (it is enclosed by receptors).
   - Scalars (input.nekrs: scalars), for instance k and tau, follow the five flow variables, in
     nekRS' units: both groups have to be nekRS then.

   - receive: 0 makes nekRS a donor only: it takes nothing back and has no hole or receptor treatment.
   - abl_theta_ref (with receive: 0) sends a Boussinesq atmospheric boundary layer in the variables of a
     compressible solver with z up, see ablState.hpp.

   See doc/wake3d.md.
*/
#include "nrs.hpp"
#include "nekrs.hpp"
#include "nekInterfaceAdapter.hpp"
#include "inipp.hpp"
#include "ablState.hpp"
#include "elementMap.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <type_traits>

static_assert(std::is_same<dfloat, double>::value, "the WAKE3D interface needs the double precision nekRS");

namespace
{

constexpr int nFlow = 5; // WAKE3D's flow variables in 3D
constexpr int base = 1; // TIOGA's indices

struct Settings {
  std::string casename, backend, device, logFile = "log.nekrs";
  double dt = 0; // between exchanges, in WAKE3D's units
  double mach = 0, gamma = 1.4, rho = 1, p = 0;
  double penalty = 100;
  double softness = 0; // > 0: soft forcing at this times (speed of sound / element size), no penalty
  bool isentropic = true;
  std::string pressureLevel = "auto";
  int extrapolation = 0; // of the received values to the end of the time step: 0 (none) or 1 (linear;
                         // more accurate, but can be unstable)
  std::vector<int> wall, overset;
  std::vector<std::string> scalars; // to exchange
  bool receive = true;              // take WAKE3D's values
  bool abl = false;                 // send an ABL, see ablState.hpp
  wake3d::AblState ablState;
  std::string temperature = "temperature";
};

struct State {
  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0, size = 1;
  int logFd = -1;

  Settings in;
  double U = 1; // nekRS' unit of velocity in WAKE3D's units
  int nvar = nFlow; // WAKE3D's number_fields: the flow variables and the scalars
  std::vector<int> scalarId; // nekRS' index of each exchanged scalar
  std::vector<char> scalarPositive; // k and tau: interpolation may undershoot

  nrs_t *nrs = nullptr;
  mesh_t *mesh = nullptr;
  bool movingMesh = false;
  bool matchPressure = false;
  double pressureShift = 0;
  int temperatureId = -1; // abl: nekRS' index of temp

  double time = 0, dt = 0;
  int tstep = 0, substeps = 1;

  wake3d::ElementMap map;
  std::vector<double> x, y, z, Jw; // of all nodes
  std::array<std::vector<double>, 3> xNext; // node positions after the next step, see predictReceptorNodes
  std::vector<double> u, p, s;     // nekRS' solution on the host
  std::vector<double> soln;        // what WAKE3D sees, nvar per node

  // vertex mesh for TIOGA
  std::vector<int> vertexNode; // a node of each vertex
  std::vector<double> xgeom;
  std::vector<int> hex, iblank, iblankCell, wallNodes, outerNodes;
  std::vector<int> hasData; // the element has a current solution

  std::vector<dlong> intNode; // volume node of each point of the interpolation boundaries
  std::vector<double> intU, intRate;
  std::vector<double> intS, intSRate; // scalars, in the order of nekRS' boundary field
  std::vector<int> intScalar;         // position in scalarId of each of them

  // received velocity and pressure (4 per node) of the last exchange, and whether a node had them
  std::vector<double> received;
  std::vector<char> hasReceived;
  double theta = 0; // the rates below times this are added to the received values, see extrapolateReceived

  bool forcing = false;
  double chi = 0;
  occa::memory o_weight, o_weightU; // 1 at receptor nodes; weight * received velocity
  // of receptor elements only (0 in other elements, at shared nodes too)
  occa::memory o_softRate; // Jw * rate of the soft forcing
  occa::memory o_receptor, o_keep, o_pReceived; // 1; 1 - that; received pressure
  // changes until the next exchange: by the motion of the node, or extrapolated from the last two exchanges
  occa::memory o_weightRate, o_pRate;
  // scalars: weight * received value and its change
  double chiS = 0;
  occa::memory o_weightS, o_weightSRate;
} S;

[[noreturn]] void fail(const std::string &msg)
{
  fprintf(stderr, "nekRS wake3d interface, rank %d: ERROR: %s\n", S.rank, msg.c_str());
  fflush(stderr);
  MPI_Abort(S.comm == MPI_COMM_NULL ? MPI_COMM_WORLD : S.comm, EXIT_FAILURE);
  abort();
}

/** nekRS prints to stdout: send it to the log file while nekRS runs. */
class LogScope
{
public:
  LogScope()
  {
    if (S.logFd < 0) {
      return;
    }
    flush();
    out_ = dup(STDOUT_FILENO);
    dup2(S.logFd, STDOUT_FILENO);
  }
  ~LogScope()
  {
    if (out_ < 0) {
      return;
    }
    flush();
    dup2(out_, STDOUT_FILENO);
    close(out_);
  }
  LogScope(const LogScope &) = delete;
  LogScope &operator=(const LogScope &) = delete;

private:
  static void flush()
  {
    std::cout << std::flush;
    fflush(stdout);
  }
  int out_ = -1;
};

/** Runs a function of the interface: log redirected, exceptions are fatal. */
template <typename F> void guarded(F f)
{
  try {
    LogScope log;
    f();
  } catch (const std::exception &e) {
    fail(e.what());
  }
}

std::string readFile(const std::string &name)
{
  std::string text;
  int n = -1;
  if (S.rank == 0) {
    std::ifstream f(name, std::ios::binary);
    if (f) {
      text.assign(std::istreambuf_iterator<char>(f), {});
      n = static_cast<int>(text.size());
    }
  }
  MPI_Bcast(&n, 1, MPI_INT, 0, S.comm);
  if (n < 0) {
    if (S.rank == 0) {
      fail("cannot read " + name);
    }
    MPI_Barrier(S.comm); // rank 0 aborts
  }
  text.resize(n);
  MPI_Bcast(text.data(), n, MPI_CHAR, 0, S.comm);
  return text;
}

/** input.nekrs: one "key: value" per line, text after # is a comment. */
Settings readSettings()
{
  std::map<std::string, std::string> kv;
  std::istringstream text(readFile("input.nekrs"));
  auto trim = [](const std::string &s) {
    const auto a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
  };
  for (std::string line; std::getline(text, line);) {
    line = line.substr(0, line.find('#'));
    const auto colon = line.find(':');
    if (colon == std::string::npos) {
      if (!trim(line).empty()) {
        fail("input.nekrs: not a 'key: value' line: " + line);
      }
      continue;
    }
    const auto key = trim(line.substr(0, colon));
    if (!kv.emplace(key, trim(line.substr(colon + 1))).second) {
      fail("input.nekrs: repeated key " + key);
    }
  }

  auto take = [&](const std::string &key, const char *fallback) {
    const auto it = kv.find(key);
    if (it == kv.end() || it->second.empty()) {
      if (!fallback) {
        fail("input.nekrs: " + key + " is required");
      }
      kv.erase(key);
      return std::string(fallback);
    }
    const auto v = it->second;
    kv.erase(it);
    return v;
  };
  auto number = [&](const std::string &key, const char *fallback) {
    const auto v = take(key, fallback);
    char *end = nullptr;
    const double d = strtod(v.c_str(), &end);
    if (end == v.c_str() || *end) {
      fail("input.nekrs: " + key + ": not a number: " + v);
    }
    return d;
  };
  auto list = [&](const std::string &key) {
    std::istringstream is(take(key, ""));
    std::vector<int> ids;
    for (int id; is >> id;) {
      ids.push_back(id);
    }
    if (!is.eof()) {
      fail("input.nekrs: " + key + ": expected boundary ids");
    }
    return ids;
  };

  Settings in;
  in.casename = take("casename", nullptr);
  in.backend = take("backend", "");
  in.device = take("device_id", "");
  in.logFile = take("log_file", "log.nekrs");
  in.dt = number("wake3d_dt", nullptr);
  in.mach = number("mach", nullptr);
  in.gamma = number("gamma", "1.4");
  in.rho = number("density", nullptr);
  in.p = number("pressure", nullptr);
  in.penalty = number("receptor_penalty", "100");
  in.softness = number("receptor_soft", "0");
  in.pressureLevel = take("pressure_level", "auto");
  in.extrapolation = static_cast<int>(number("receptor_extrapolation", "0"));
  const auto model = take("density_model", "isentropic");
  in.isentropic = model == "isentropic";
  in.wall = list("wall_boundaries");
  in.overset = list("overset_boundaries");
  {
    std::istringstream is(take("scalars", ""));
    for (std::string name; is >> name;) {
      in.scalars.push_back(lowerCase(name));
    }
  }

  const auto receive = take("receive", "1");
  if (receive != "0" && receive != "1") {
    fail("input.nekrs: receive is 0 or 1");
  }
  in.receive = receive == "1";
  if (kv.count("abl_theta_ref")) {
    in.abl = true;
    auto &a = in.ablState;
    auto values = [&](const std::string &key) {
      std::istringstream is(take(key, nullptr));
      std::vector<double> v;
      for (double d; is >> d;) {
        v.push_back(d);
      }
      if (!is.eof()) {
        fail("input.nekrs: " + key + ": expected numbers");
      }
      return v;
    };
    a.thetaRef = number("abl_theta_ref", nullptr);
    a.uref = number("abl_uref", nullptr);
    a.lref = number("abl_lref", nullptr);
    a.gridUnit = kv.count("abl_grid_unit") ? number("abl_grid_unit", nullptr) : a.lref;
    a.latitude = number("abl_latitude", nullptr);
    a.gravityNek = number("abl_gravity", "9.81");
    a.z = values("abl_theta_heights");
    a.theta = values("abl_theta_values");
    in.temperature = lowerCase(take("abl_temperature", "temperature"));
    if (in.receive || !in.scalars.empty()) {
      fail("input.nekrs: an ABL is sent only (receive: 0), without scalars");
    }
    bool ok = a.thetaRef > 0 && a.uref > 0 && a.lref > 0 && a.gridUnit > 0 && a.z.size() == a.theta.size() &&
              !a.z.empty();
    for (size_t i = 0; ok && i < a.z.size(); i++) {
      ok = a.theta[i] > 0 && (i == 0 || a.z[i] > a.z[i - 1]);
    }
    if (!ok) {
      fail("input.nekrs: abl_theta_ref, abl_uref, abl_lref, abl_grid_unit and theta must be positive, "
           "abl_theta_heights increasing and as long as abl_theta_values");
    }
  }

  if (!kv.empty()) {
    fail("input.nekrs: unknown key " + kv.begin()->first);
  }
  if (!in.isentropic && model != "constant") {
    fail("input.nekrs: density_model is isentropic or constant");
  }
  if (in.pressureLevel != "auto" && in.pressureLevel != "match" && in.pressureLevel != "fixed") {
    fail("input.nekrs: pressure_level is auto, match or fixed");
  }
  if (in.extrapolation != 0 && in.extrapolation != 1) {
    fail("input.nekrs: receptor_extrapolation is 0 or 1");
  }
  if (!(in.dt > 0 && in.mach > 0 && in.gamma > 1 && in.rho > 0 && in.p > 0 && in.penalty >= 0 && in.softness >= 0)) {
    fail("input.nekrs: wake3d_dt, mach, density, pressure must be positive, gamma > 1, receptor_penalty >= 0");
  }
  return in;
}

// ---------------------------------------------------------------------------
// variables
// ---------------------------------------------------------------------------

/** nekRS' pressure is the difference from the reference pressure over rho U^2,
 *  up to a constant (pressureShift). */
void toConservative(const double *u, double p, double *q, size_t node)
{
  const double pc = S.in.p + S.in.rho * S.U * S.U * (p + S.pressureShift);
  if (!(pc > 0)) {
    fail("the pressure sent to WAKE3D is not positive (p = " + std::to_string(p) +
         " in nekRS' units) at " + std::to_string(S.x[node]) + " " + std::to_string(S.y[node]) + " " +
         std::to_string(S.z[node]) + ", cell blanking " + std::to_string(S.iblankCell[node / S.mesh->Np]) +
         ". Has the solution become unstable? Is the Mach number in input.nekrs right? An initial velocity that does not "
         "satisfy the wall condition gives a pressure of order 1/dt in the first step");
  }
  const double rho = S.in.isentropic ? S.in.rho * std::pow(pc / S.in.p, 1 / S.in.gamma) : S.in.rho;
  double ke = 0;
  for (int d = 0; d < 3; d++) {
    const double v = S.U * u[d];
    q[1 + d] = rho * v;
    ke += 0.5 * rho * v * v;
  }
  q[0] = rho;
  q[4] = pc / (S.in.gamma - 1) + ke;
}

/** (p without the shift) */
void fromConservative(const double *q, double *u, double &p)
{
  if (!(q[0] > 0)) {
    fail("received a density that is not positive: " + std::to_string(q[0]) +
         " (number_fields in input.wake3d must be " + std::to_string(S.nvar) + ")");
  }
  double ke = 0;
  for (int d = 0; d < 3; d++) {
    u[d] = q[1 + d] / q[0] / S.U;
    ke += 0.5 * q[1 + d] * q[1 + d] / q[0];
  }
  p = ((S.in.gamma - 1) * (q[4] - ke) - S.in.p) / (S.in.rho * S.U * S.U);
}

// ---------------------------------------------------------------------------
// mesh
// ---------------------------------------------------------------------------

/** node of an element's corner (0..7, TIOGA's order: counterclockwise, t = -1 first) */
int cornerNode(int c)
{
  const int n = S.mesh->N, Nq = S.mesh->Nq;
  const int i = (c % 4 == 1 || c % 4 == 2) ? n : 0, j = (c % 4 >= 2) ? n : 0, k = ((c >= 4) != S.in.abl) ? n : 0; // (abl: fetchGeometry mirrors)
  return i + Nq * (j + Nq * k);
}

void fetchGeometry()
{
  std::tie(S.x, S.y, S.z) = S.mesh->xyzHost();
  if (S.in.abl) { // y up to z up, lref to the receiver's grid unit
    const double scale = S.in.ablState.lref / S.in.ablState.gridUnit;
    S.y.swap(S.z);
    for (auto *c : {&S.x, &S.y, &S.z}) {
      for (auto &v : *c) {
        v *= scale;
      }
    }
  }
  S.Jw.resize(S.mesh->Nlocal);
  S.mesh->o_Jw.copyTo(S.Jw.data(), S.mesh->Nlocal);
  S.map.setGeometry(S.mesh->Nelements, S.x.data(), S.y.data(), S.z.data());
  S.xgeom.resize(3 * S.vertexNode.size());
  for (size_t v = 0; v < S.vertexNode.size(); v++) {
    const int n = S.vertexNode[v];
    S.xgeom[3 * v + 0] = S.x[n];
    S.xgeom[3 * v + 1] = S.y[n];
    S.xgeom[3 * v + 2] = S.z[n];
  }
}

/** Where WAKE3D interpolates for the receptor nodes: on a moving mesh the nodes' positions after the next
 *  step, by nekRS' own time integration of the mesh. To take the values at the present positions, and to
 *  move them with their gradient, is not good enough: the gradient of interpolated data is wrong where the
 *  donor elements meet, and the pressure has this error multiplied with the mesh velocity, for any dt.
 *  To be called after the udf has set the mesh velocity. */
void predictReceptorNodes()
{
  S.xNext = {S.x, S.y, S.z};
  if (!S.movingMesh || S.in.extrapolation) { // (the extrapolation follows the node)
    return;
  }
  const auto &geom = S.nrs->geom;
  const int order = std::min(S.tstep + 1, static_cast<int>(geom->o_coeffAB.size()));
  std::vector<dfloat> dt(std::max<size_t>(geom->o_coeffAB.size(), 3), S.dt), coeff(dt.size(), 0.0);
  nek::coeffAB(coeff.data(), dt.data(), order);
  std::vector<dfloat> w(S.mesh->Nlocal);
  for (int s = 0; s < order; s++) {
    for (int d = 0; d < 3; d++) {
      geom->o_U.slice(s * geom->fieldOffsetSum + d * geom->fieldOffset, w.size()).copyTo(w.data(), w.size());
      for (size_t n = 0; n < w.size(); n++) {
        S.xNext[d][n] += S.substeps * S.dt * coeff[s] * w[n];
      }
    }
  }
}

/** The nodes must be where the received values were taken */
void checkReceptorNodes()
{
  if (!S.movingMesh || S.in.extrapolation || S.substeps > 1) {
    return;
  }
  double error[1] = {0};
  const std::vector<dfloat> *x[3] = {&S.x, &S.y, &S.z};
  for (size_t n = 0; n < S.x.size(); n++) {
    for (int d = 0; d < 3; d++) {
      error[0] = std::max(error[0], std::fabs((*x[d])[n] - S.xNext[d][n]));
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, error, 1, MPI_DOUBLE, MPI_MAX, S.comm);
  if (S.rank == 0 && (S.tstep <= 5 || error[0] > 1e-8)) {
    printf("wake3d: %smesh positions differ from the predicted ones by up to %.2e\n",
           error[0] > 1e-8 ? "WARNING: " : "", error[0]);
  }
}

bool contains(const std::vector<int> &v, int i) { return std::find(v.begin(), v.end(), i) != v.end(); }

void buildMesh()
{
  mesh_t *mesh = S.mesh;
  const auto xyz = mesh->xyzHost();
  const auto &x = std::get<0>(xyz), &y = std::get<1>(xyz), &z = std::get<2>(xyz);

  // elements share their vertices, but not those that only periodicity joins
  std::unordered_map<hlong, std::vector<int>> seen;
  S.hex.resize(8 * static_cast<size_t>(mesh->Nelements));
  for (dlong e = 0; e < mesh->Nelements; e++) {
    const int n0 = e * mesh->Np;
    double h = 0;
    for (int c = 1; c < 8; c++) {
      const int a = n0 + cornerNode(c);
      h = std::max(h, std::fabs(x[a] - x[n0]) + std::fabs(y[a] - y[n0]) + std::fabs(z[a] - z[n0]));
    }
    for (int c = 0; c < 8; c++) {
      const int n = n0 + cornerNode(c);
      int vertex = -1;
      auto &copies = seen[mesh->globalIds[n]];
      for (const int v : copies) {
        const int m = S.vertexNode[v];
        if (std::fabs(x[m] - x[n]) + std::fabs(y[m] - y[n]) + std::fabs(z[m] - z[n]) < 1e-4 * h) {
          vertex = v;
        }
      }
      if (vertex < 0) {
        vertex = static_cast<int>(S.vertexNode.size());
        S.vertexNode.push_back(n);
        copies.push_back(vertex);
      }
      S.hex[8 * static_cast<size_t>(e) + c] = vertex + base;
    }
  }
  S.iblank.assign(S.vertexNode.size(), 1);
  S.iblankCell.assign(mesh->Nelements, 1);
  S.hasData.assign(mesh->Nelements, 1);

  // boundaries
  const std::string field = "fluid velocity";
  auto isOverset = [&](int id) {
    return S.in.overset.empty() ? platform->app->bc->typeId(id, field) == bdryBase::bcType_interpolation
                                : contains(S.in.overset, id);
  };
  auto isWall = [&](int id) {
    return S.in.wall.empty() ? platform->app->bc->typeId(id, field) == bdryBase::bcType_zeroDirichlet
                             : contains(S.in.wall, id);
  };
  std::vector<char> wall(S.vertexNode.size(), 0), outer(S.vertexNode.size(), 0);
  long long faces[2] = {0, 0};
  for (dlong e = 0; e < mesh->Nelements; e++) {
    for (int f = 0; f < mesh->Nfaces; f++) {
      const int id = mesh->EToB[f + mesh->Nfaces * e];
      if (id < 1) {
        continue;
      }
      const bool o = isOverset(id), w = isWall(id);
      faces[0] += w;
      faces[1] += o;
      for (const int m : {0, mesh->Nq - 1, mesh->Nfp - mesh->Nq, mesh->Nfp - 1}) {
        const int node = mesh->faceNodes[f * mesh->Nfp + m];
        for (int c = 0; c < 8; c++) {
          if (cornerNode(c) == node) {
            const int v = S.hex[8 * static_cast<size_t>(e) + c] - base;
            wall[v] |= w;
            outer[v] |= o;
          }
        }
      }
    }
  }
  for (size_t v = 0; v < wall.size(); v++) {
    if (wall[v]) {
      S.wallNodes.push_back(static_cast<int>(v) + base);
    }
    if (outer[v]) {
      S.outerNodes.push_back(static_cast<int>(v) + base);
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, faces, 2, MPI_LONG_LONG, MPI_SUM, S.comm);
  if (S.rank == 0) {
    printf("wake3d: %lld wall faces, %lld overset faces\n", faces[0], faces[1]);
  }

  if (!S.in.receive) { // no wall or outer nodes: a donor cuts no holes and asks for nothing
    S.wallNodes.clear();
    S.outerNodes.clear();
  }

  S.map = wake3d::ElementMap(mesh->Nq, mesh->gllz);
  fetchGeometry();
}

// ---------------------------------------------------------------------------
// solution
// ---------------------------------------------------------------------------

/** The ABL's part of send(): S.u and S.p are on the host */
void sendAbl()
{
  const auto &a = S.in.ablState;
  const size_t N = S.mesh->Nlocal;
  std::vector<double> temp(N), B(N);
  auto &scalar = S.nrs->scalar;
  scalar->o_S.copyTo(temp.data(), N, scalar->fieldOffsetScan[S.temperatureId]);

  // mean of p - B over the domain; before the first step of a fresh start nekRS has no pressure: pd = 0
  double sum[2] = {0, 0}, pMax = 0;
  for (size_t n = 0; n < N; n++) {
    B[n] = a.boussinesq(S.z[n]);
    sum[0] += S.Jw[n] * (S.p[n] - B[n]);
    sum[1] += S.Jw[n];
    pMax = std::max(pMax, std::fabs(S.p[n]));
  }
  MPI_Allreduce(MPI_IN_PLACE, sum, 2, MPI_DOUBLE, MPI_SUM, S.comm);
  MPI_Allreduce(MPI_IN_PLACE, &pMax, 1, MPI_DOUBLE, MPI_MAX, S.comm);
  const double mean = sum[0] / sum[1];

  for (size_t n = 0; n < N; n++) {
    const double u[3] = {S.u[n], S.u[n + 2 * N], S.u[n + N]};
    const double pd = pMax > 0 ? S.p[n] - B[n] - mean : 0.0;
    a.toConservative(S.z[n], u, temp[n], pd, &S.soln[S.nvar * n]);
  }
}

/** nekRS' solution to the host and to WAKE3D's array */
void send()
{
  const auto &fluid = S.nrs->fluid;
  const dlong N = S.mesh->Nlocal, offset = fluid->fieldOffset;
  S.u.resize(3 * static_cast<size_t>(N));
  S.p.resize(N);
  S.soln.resize(S.nvar * static_cast<size_t>(N));
  const size_t ns = S.scalarId.size();
  S.s.resize(ns * N);
  for (size_t k = 0; k < ns; k++) {
    const auto &scalar = S.nrs->scalar;
    scalar->o_S.copyTo(S.s.data() + k * N, N, scalar->fieldOffsetScan[S.scalarId[k]]);
  }
  for (int d = 0; d < 3; d++) {
    fluid->o_U.copyTo(S.u.data() + d * static_cast<size_t>(N), N, d * offset);
  }
  fluid->o_P.copyTo(S.p.data(), N);
  if (S.in.abl) {
    sendAbl();
    return;
  }
  for (dlong n = 0; n < N; n++) {
    const double u[3] = {S.u[n], S.u[n + static_cast<size_t>(N)], S.u[n + 2 * static_cast<size_t>(N)]};
    double *q = &S.soln[S.nvar * static_cast<size_t>(n)];
    toConservative(u, S.p[n], q, n);
    for (size_t k = 0; k < ns; k++) {
      q[nFlow + k] = S.s[n + k * N];
    }
  }
}

/** Change of received values (nComponents, offset apart) from a node's position at the exchange to its
 *  position at the next one: time between exchanges * (mesh velocity . grad) u, in receptor elements */
std::vector<double> changeByMotion(const std::vector<double> &uReceived, size_t offset, int nComponents)
{
  const auto &geom = S.nrs->geom;
  const size_t N = S.mesh->Nlocal;
  std::vector<double> change(nComponents * offset, 0.0), grad(3 * offset), W(3 * geom->fieldOffset), Jw(N);
  geom->o_U.copyTo(W.data(), W.size());
  S.mesh->o_Jw.copyTo(Jw.data(), N);
  auto o_u = platform->deviceMemoryPool.reserve<dfloat>(offset);
  auto o_grad = platform->deviceMemoryPool.reserve<dfloat>(3 * offset);
  for (int c = 0; c < nComponents; c++) {
    o_u.copyFrom(uReceived.data() + c * offset, offset);
    launchKernel("core-gradientVolumeHex3D",
                 S.mesh->Nelements,
                 S.mesh->o_vgeo,
                 S.mesh->o_D,
                 static_cast<dlong>(offset),
                 o_u,
                 o_grad);
    o_grad.copyTo(grad.data(), 3 * offset);
    for (size_t n = 0; n < N; n++) {
      for (int d = 0; d < 3; d++) {
        change[n + c * offset] += S.substeps * S.dt * W[n + d * geom->fieldOffset] * grad[n + d * offset] / Jw[n];
      }
    }
  }
  return change;
}

/** What the last exchange brought: values at all nodes of the receptor elements,
 *  and in elements that had no solution. */
void receive()
{
  if (!S.in.receive) {
    return;
  }
  const auto &fluid = S.nrs->fluid;
  mesh_t *mesh = S.mesh;
  const size_t N = mesh->Nlocal, offset = fluid->fieldOffset;

  long long count[4] = {0, 0, 0, 0}; // receptor, hole, filled elements, points of overset faces without data
  double level[2] = {0, 0};
  bool filled = false;
  std::vector<size_t> filledElements;

  auto o_gather = platform->deviceMemoryPool.reserve<dfloat>(7 * offset);
  std::vector<double> g(7 * offset, 0.0); // count, u, change of u by the motion of the node
  const size_t ns = S.scalarId.size();
  std::vector<double> gs(ns * offset, 0.0), gsRate; // scalars, change by the motion of the node
  std::vector<double> receptor(N, 0.0), keep(N, 1.0), pReceived(offset, 0.0);
  for (dlong e = 0; e < mesh->Nelements; e++) {
    const int blank = S.iblankCell[e];
    const bool fill = blank == 1 && !S.hasData[e];
    count[0] += blank == -1;
    count[1] += blank == 0;
    count[2] += fill;
    if (fill) {
      filledElements.push_back(e);
    }
    if (blank == -1 || fill) {
      for (size_t n = e * static_cast<size_t>(mesh->Np); n < (e + 1) * static_cast<size_t>(mesh->Np); n++) {
        double u[3], p;
        const double *q = &S.soln[S.nvar * n];
        fromConservative(q, u, p);
        for (size_t k = 0; k < ns; k++) {
          const double s = S.scalarPositive[k] ? std::max(q[nFlow + k], 0.0) : q[nFlow + k];
          (fill ? S.s[n + k * N] : gs[n + k * offset]) = s;
        }
        if (fill) {
          filled = true;
          for (int d = 0; d < 3; d++) {
            S.u[n + d * N] = u[d];
          }
          continue;
        }
        g[n] = 1;
        receptor[n] = 1;
        keep[n] = 0;
        pReceived[n] = p;
        for (int d = 0; d < 3; d++) {
          g[n + (d + 1) * offset] = u[d];
        }
        level[0] += S.Jw[n] * (p - S.p[n]);
        level[1] += S.Jw[n];
      }
    }
    S.hasData[e] = blank != 0;
  }

  // one value at nodes that elements share
  if (S.movingMesh && !S.in.extrapolation) { // (the extrapolation follows the node)
    const std::vector<double> uReceived(g.begin() + offset, g.begin() + 4 * offset);
    const auto change = changeByMotion(uReceived, offset, 3);
    std::copy(change.begin(), change.end(), g.begin() + 4 * offset);
  }
  if (ns && S.movingMesh) {
    gsRate = changeByMotion(gs, offset, static_cast<int>(ns));
  }
  for (int first : {0, 1, 4}) { // the gather-scatter takes 1 or 3 fields
    const int nFields = first ? 3 : 1;
    auto o_fields = o_gather.slice(first * offset, nFields * offset);
    o_fields.copyFrom(g.data() + first * offset, nFields * offset);
    oogs::startFinish(o_fields, nFields, offset, ogsDfloat, ogsAdd, mesh->oogs3);
    o_fields.copyTo(g.data() + first * offset, nFields * offset);
  }

  for (auto *values : {&gs, &gsRate}) {
    for (size_t k = 0; k * offset < values->size(); k++) {
      auto o_field = o_gather.slice(0, offset);
      o_field.copyFrom(values->data() + k * offset, offset);
      oogs::startFinish(o_field, 1, offset, ogsDfloat, ogsAdd, mesh->oogs3);
      o_field.copyTo(values->data() + k * offset, offset);
      for (size_t n = 0; n < N; n++) {
        (*values)[n + k * offset] = g[n] > 0 ? (*values)[n + k * offset] / g[n] : 0;
      }
    }
  }
  if (ns) {
    gsRate.resize(ns * offset, 0.0);
    S.o_weightS.copyFrom(gs.data(), ns * offset);
    S.o_weightSRate.copyFrom(gsRate.data(), ns * offset);
  }

  std::vector<double> weight(N), wu(3 * offset, 0.0), rate(3 * offset, 0.0), pRate(offset, 0.0);
  S.received.resize(4 * N);
  S.hasReceived.resize(N, 0);
  for (size_t n = 0; n < N; n++) {
    weight[n] = g[n] > 0 ? 1 : 0;
    for (int d = 0; d < 3; d++) {
      wu[n + d * offset] = g[n] > 0 ? g[n + (d + 1) * offset] / g[n] : 0;
    }
    if (!S.in.extrapolation && g[n] > 0) {
      for (int d = 0; d < 3; d++) {
        rate[n + d * offset] = g[n + (d + 4) * offset] / g[n];
      }
    }
    // bit 0: velocity, bit 1: pressure (in receptor elements only)
    const char now = (g[n] > 0 ? 1 : 0) | (receptor[n] > 0 ? 2 : 0);
    if (S.in.extrapolation && (now & S.hasReceived[n] & 1)) {
      for (int d = 0; d < 3; d++) {
        rate[n + d * offset] = wu[n + d * offset] - S.received[4 * n + d];
      }
    }
    if (S.in.extrapolation && (now & S.hasReceived[n] & 2)) {
      pRate[n] = pReceived[n] - S.received[4 * n + 3];
    }
    for (int d = 0; d < 3; d++) {
      S.received[4 * n + d] = wu[n + d * offset];
    }
    S.received[4 * n + 3] = pReceived[n];
    S.hasReceived[n] = now;
  }
  S.o_weight.copyFrom(weight.data(), N);
  S.o_receptor.copyFrom(receptor.data(), N);
  S.o_keep.copyFrom(keep.data(), N);
  S.o_pReceived.copyFrom(pReceived.data(), offset);
  S.o_weightU.copyFrom(wu.data(), 3 * offset);
  S.o_weightRate.copyFrom(rate.data(), 3 * offset);
  S.o_pRate.copyFrom(pRate.data(), offset);

  // overset boundaries; without data (an orphan) they keep the last velocity
  for (size_t i = 0; i < S.intNode.size(); i++) {
    const size_t n = S.intNode[i];
    count[3] += g[n] == 0;
    for (int d = 0; d < 3; d++) {
      S.intU[i + d * S.intNode.size()] = g[n] > 0 ? wu[n + d * offset] : S.u[n + d * N];
      S.intRate[i + d * S.intNode.size()] = rate[n + d * offset];
    }
    for (size_t c = 0; c < S.intScalar.size(); c++) {
      const size_t k = S.intScalar[c], m = i + c * S.intNode.size();
      S.intS[m] = g[n] > 0 ? gs[n + k * offset] : S.s[n + k * N];
      S.intSRate[m] = gsRate[n + k * offset];
    }
  }
  // elements that had no solution start from the values received (no history)
  int anyFilled = filled;
  MPI_Allreduce(MPI_IN_PLACE, &anyFilled, 1, MPI_INT, MPI_MAX, S.comm);
  if (anyFilled) {
    const auto states = fluid->o_U.size() / fluid->fieldOffsetSum;
    std::vector<double> u(fluid->o_U.size());
    fluid->o_U.copyTo(u.data());
    for (dlong e = 0; e < mesh->Nelements; e++) {
      const auto blankNow = S.iblankCell[e];
      if (blankNow != 1) {
        continue;
      }
      for (size_t n = e * static_cast<size_t>(mesh->Np); n < (e + 1) * static_cast<size_t>(mesh->Np); n++) {
        for (int d = 0; d < 3; d++) {
          if (u[n + d * offset] != S.u[n + d * N]) {
            for (size_t s = 0; s < states; s++) {
              u[n + d * offset + s * fluid->fieldOffsetSum] = S.u[n + d * N];
            }
          }
        }
      }
    }
    fluid->o_U.copyFrom(u.data());

    for (size_t k = 0; k < ns; k++) {
      auto &scalar = S.nrs->scalar;
      const auto scalarStates = scalar->o_S.size() / scalar->fieldOffsetSum;
      std::vector<double> s(N);
      for (size_t state = 0; state < scalarStates; state++) {
        auto o_s = scalar->o_S.slice(state * scalar->fieldOffsetSum + scalar->fieldOffsetScan[S.scalarId[k]], N);
        o_s.copyTo(s.data(), N);
        for (const size_t e : filledElements) {
          std::copy_n(&S.s[e * mesh->Np + k * N], mesh->Np, &s[e * mesh->Np]);
        }
        o_s.copyFrom(s.data(), N);
      }
    }
  }

  MPI_Allreduce(MPI_IN_PLACE, count, 4, MPI_LONG_LONG, MPI_SUM, S.comm);
  MPI_Allreduce(MPI_IN_PLACE, level, 2, MPI_DOUBLE, MPI_SUM, S.comm);
  S.forcing = count[0] > 0;
  if (S.matchPressure && level[1] > 0) {
    S.pressureShift = level[0] / level[1];
  }
  if (S.rank == 0) {
    printf("wake3d: time= %.8e receptor elements= %lld holes= %lld filled= %lld pressure shift= %.4e\n",
           S.time, count[0], count[1], count[2], S.pressureShift);
    if (count[3] > 0) {
      printf("wake3d: WARNING: %lld points of overset boundaries have no donor and keep their velocity\n", count[3]);
    }
  }
}

/** Receptor elements: the right-hand side is the one for which the received velocity and
 *  pressure solve the momentum equation, g0/dt u + grad(p)/rho. The pressure solve takes its
 *  source from it: without grad(p) the pressure would be driven to a constant there, and be
 *  wrong everywhere else too. Elements next to them keep their own right-hand side. The
 *  implicit penalty then holds the velocity at all receptor nodes. */
void installForcing()
{
  auto nrs = S.nrs;
  auto &fluid = nrs->fluid;
  const dlong N = S.mesh->Nlocal, offset = fluid->fieldOffset;
  S.o_weight = platform->device.malloc<dfloat>(N);
  S.o_keep = platform->device.malloc<dfloat>(N);
  S.o_receptor = platform->device.malloc<dfloat>(N);
  S.o_pReceived = platform->device.malloc<dfloat>(offset);
  S.o_weightRate = platform->device.malloc<dfloat>(3 * offset);
  S.o_pRate = platform->device.malloc<dfloat>(offset);
  S.o_weightU = platform->device.malloc<dfloat>(3 * offset);

  if (S.in.softness > 0) {
    S.o_softRate = platform->device.malloc<dfloat>(N);
    std::vector<double> rate(N), Jw(N);
    S.mesh->o_Jw.copyTo(Jw.data(), N);
    for (dlong e = 0; e < S.mesh->Nelements; e++) {
      const size_t first = e * static_cast<size_t>(S.mesh->Np), last = first + S.mesh->Np;
      double volume = 0;
      for (size_t n = first; n < last; n++) {
        volume += Jw[n];
      }
      for (size_t n = first; n < last; n++) {
        const double a = S.in.softness / (S.in.mach * std::cbrt(volume));
        rate[n] = a / (1 + a * S.dt);
      }
    }
    S.o_softRate.copyFrom(rate.data(), N);
  }

  // scale * Jw * weight * u
  auto weightedTarget = [N, offset](double scale) {
    auto o_f = platform->deviceMemoryPool.reserve<dfloat>(3 * offset);
    o_f.copyFrom(S.o_weightU, 3 * offset);
    platform->linAlg->axpbyMany(N, 3, offset, S.theta, S.o_weightRate, 1.0, o_f);
    platform->linAlg->axmyVector(N, offset, 0, scale, S.mesh->o_Jw, o_f);
    return o_f;
  };

  const auto userPreFluid = nrs->preFluid;
  nrs->preFluid = [=](double time, int tstep) {
    if (userPreFluid) {
      userPreFluid(time, tstep);
    }
    if (!S.forcing) {
      return;
    }
    const double g0idt = S.nrs->g0 / S.nrs->dt[0];
    S.chi = S.in.penalty * g0idt;
    auto &o_JwF = S.nrs->fluid->o_JwF;
    if (S.in.softness > 0) {
      // Jw weight rate (u_received - u). The velocity is the one of the last step, and the rate is limited
      // as by an implicit step. nekRS' equations hold in the receptor elements, with its own pressure:
      // a disturbance of the received velocity gives a pressure as in a sound wave, not one of order 1/dt.
      S.chi = 0;
      auto o_d = platform->deviceMemoryPool.reserve<dfloat>(3 * offset);
      o_d.copyFrom(S.o_weightU, 3 * offset);
      platform->linAlg->axpbyMany(N, 3, offset, S.theta, S.o_weightRate, 1.0, o_d);
      platform->linAlg->axpbyMany(N, 3, offset, -1.0, S.nrs->fluid->o_U, 1.0, o_d);
      platform->linAlg->axmyVector(N, offset, 0, 1.0, S.o_weight, o_d);
      platform->linAlg->axmyVector(N, offset, 0, 1.0, S.o_softRate, o_d);
      platform->linAlg->axmyVector(N, offset, 0, 1.0, S.mesh->o_Jw, o_d);
      platform->linAlg->axpbyMany(N, 3, offset, 1.0, o_d, 1.0, o_JwF);
      return;
    }
    platform->linAlg->axmyVector(N, offset, 0, 1.0, S.o_keep, o_JwF);
    auto o_f = weightedTarget(g0idt);
    platform->linAlg->axmyVector(N, offset, 0, 1.0, S.o_receptor, o_f);
    platform->linAlg->axpbyMany(N, 3, offset, 1.0, o_f, 1.0, o_JwF);

    auto o_p = platform->deviceMemoryPool.reserve<dfloat>(offset);
    o_p.copyFrom(S.o_pReceived, offset);
    platform->linAlg->axpby(N, S.theta, S.o_pRate, 1.0, o_p);

    // the kernel's gradient includes Jw, as o_JwF does
    launchKernel("core-gradientVolumeHex3D",
                 S.mesh->Nelements,
                 S.mesh->o_vgeo,
                 S.mesh->o_D,
                 offset,
                 o_p,
                 o_f);
    auto o_rhoInv = platform->deviceMemoryPool.reserve<dfloat>(N);
    platform->linAlg->adyz(N, 1.0, S.nrs->fluid->o_rho, o_rhoInv);
    platform->linAlg->axmyVector(N, offset, 0, 1.0, o_rhoInv, o_f);
    platform->linAlg->axpbyMany(N, 3, offset, 1.0, o_f, 1.0, o_JwF);
  };

  const auto userLT = fluid->userImplicitLinearTerm;
  fluid->userImplicitLinearTerm = [=](double time) {
    auto o_lt = platform->deviceMemoryPool.reserve<dfloat>(N);
    if (S.forcing) {
      platform->linAlg->axmyz(N, S.chi, S.nrs->fluid->o_rho, S.o_weight, o_lt);
    } else {
      platform->linAlg->fill(N, 0.0, o_lt);
    }
    if (userLT) {
      auto o_user = userLT(time);
      platform->linAlg->axpby(N, 1.0, o_user, 1.0, o_lt);
    }
    return occa::memory(o_lt);
  };

  fluid->userVelocityRhs = [=](double, occa::memory &o_rhs) {
    if (!S.forcing) {
      return;
    }
    auto o_f = weightedTarget(S.chi);
    platform->linAlg->axmyVector(N, offset, 0, 1.0, S.nrs->fluid->o_rho, o_f);
    platform->linAlg->axpbyMany(N, 3, offset, 1.0, o_f, 1.0, o_rhs);
  };
}

/** Scalars in receptor elements: an implicit penalty as for the velocity, c (s_received - s) with
 *  c = chiS rho, next to the scalar's own equation. */
void installScalarForcing()
{
  if (S.scalarId.empty()) {
    return;
  }
  auto &scalar = S.nrs->scalar;
  const dlong N = S.mesh->Nlocal, offset = S.nrs->fluid->fieldOffset;
  S.o_weightS = platform->device.malloc<dfloat>(S.scalarId.size() * offset);
  S.o_weightSRate = platform->device.malloc<dfloat>(S.scalarId.size() * offset);

  const auto userLT = scalar->userImplicitLinearTerm; // of the k-tau models
  scalar->userImplicitLinearTerm = [=](double time, int is) {
    occa::memory o_user;
    if (userLT) {
      o_user = userLT(time, is);
    }
    if (!S.forcing || !contains(S.scalarId, is)) {
      return o_user;
    }
    const auto &scalar = S.nrs->scalar;
    auto o_lt = platform->deviceMemoryPool.reserve<dfloat>(N);
    platform->linAlg->axmyz(N, S.chiS, scalar->o_rho.slice(scalar->fieldOffsetScan[is], N), S.o_weight, o_lt);
    if (o_user.isInitialized()) {
      platform->linAlg->axpby(N, 1.0, o_user, 1.0, o_lt);
    }
    return occa::memory(o_lt);
  };
}

/** The explicit part of it. After nekrs::initStep, which makes the scalars' right-hand side. */
void forceScalars()
{
  if (!S.forcing || S.scalarId.empty()) {
    return;
  }
  auto &scalar = S.nrs->scalar;
  const dlong N = S.mesh->Nlocal, offset = S.nrs->fluid->fieldOffset;
  S.chiS = S.in.penalty * S.nrs->g0 / S.nrs->dt[0];
  auto o_f = platform->deviceMemoryPool.reserve<dfloat>(N);
  for (size_t k = 0; k < S.scalarId.size(); k++) {
    const auto first = scalar->fieldOffsetScan[S.scalarId[k]];
    o_f.copyFrom(S.o_weightS.slice(k * offset, N), N);
    platform->linAlg->axpby(N, S.theta, S.o_weightSRate.slice(k * offset, N), 1.0, o_f);
    platform->linAlg->axmy(N, S.chiS, scalar->o_rho.slice(first, N), o_f);
    platform->linAlg->axmy(N, 1.0, S.mesh->o_Jw, o_f);
    auto o_rhs = scalar->o_JwF.slice(first, N);
    platform->linAlg->axpby(N, 1.0, o_f, 1.0, o_rhs);
  }
}

/** WAKE3D does not tell a solver its number_fields. If it is not nvar, every index is wrong. */
void checkNumberFields()
{
  int n = 0;
  if (S.rank == 0) {
    std::ifstream f("../input.wake3d"); // the usual name; another one is not checked
    n = f ? nFlow : 0;
    for (std::string line; std::getline(f, line);) {
      const std::string key = "number_fields:";
      const auto at = line.find_first_not_of(" \t");
      if (at != std::string::npos && line.compare(at, key.size(), key) == 0) {
        n = atoi(line.c_str() + at + key.size());
      }
    }
    if (n && n != S.nvar) {
      fail("number_fields in input.wake3d is " + std::to_string(n) + " and must be " + std::to_string(S.nvar) +
           ": 5 and one for each of the scalars in input.nekrs");
    }
  }
}

void setup()
{
  S.in = readSettings();
  S.nvar = nFlow + static_cast<int>(S.in.scalars.size());
  checkNumberFields();
  {
    const int flags = O_WRONLY | O_CREAT | O_APPEND;
    if (S.rank == 0) {
      S.logFd = open(S.in.logFile.c_str(), flags | O_TRUNC, 0644);
    }
    MPI_Barrier(S.comm);
    if (S.rank != 0) {
      S.logFd = open(S.in.logFile.c_str(), flags, 0644);
    }
    if (S.logFd < 0) {
      fail("cannot open " + S.in.logFile);
    }
  }
  LogScope log;

  // libnekrs must be visible to the case's libudf; wake3d loads solvers with RTLD_LOCAL
  Dl_info info;
  if (dladdr(reinterpret_cast<void *>(&nekrs::startTime), &info) && info.dli_fname) {
    dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_GLOBAL);
    if (!getenv("NEKRS_HOME")) {
      char *lib = realpath(info.dli_fname, nullptr);
      const std::string home = fs::path(lib ? lib : info.dli_fname).parent_path().parent_path();
      free(lib);
      setenv("NEKRS_HOME", home.c_str(), 1);
    }
  }

  inipp::Ini par;
  {
    std::stringstream is(readFile(S.in.casename + ".par"));
    par.parse(is);
    par.interpolate();
  }

  // an integer number of time steps between exchanges
  S.U = S.in.mach * std::sqrt(S.in.gamma * S.in.p / S.in.rho);
  const double window = S.in.dt * S.U;
  {
    std::string key;
    auto &general = par.sections["general"];
    for (const auto &[k, v] : general) {
      if (lowerCase(k) == "dt") {
        key = k;
      }
    }
    char *end = nullptr;
    const double dt = key.empty() ? 0 : strtod(general[key].c_str(), &end);
    if (!(dt > 0) || *end) {
      fail(S.in.casename + ".par: the WAKE3D interface needs a constant dt = <number>");
    }
    S.substeps = std::max(1, static_cast<int>(std::ceil(window / dt - 1e-6)));
    S.dt = window / S.substeps;
    std::ostringstream os;
    os.precision(17);
    os << S.dt;
    general[key] = os.str();
  }

  neknek_t::useExternalValues = true;
  nekrs::setup(S.comm, S.comm, 0, 0, 0, par.sections, S.in.casename, S.in.backend, S.in.device, 1, 0, 0);

  S.nrs = dynamic_cast<nrs_t *>(platform->app);
  if (!S.nrs || !S.nrs->fluid || S.nrs->fluid->ellipticSolver.empty()) {
    fail("the WAKE3D interface needs a case that solves for the flow");
  }
  if (platform->options.compareArgs("LOWMACH", "TRUE")) {
    fail("the WAKE3D interface does not support the low-Mach equations");
  }
  S.mesh = S.nrs->fluid->mesh;
  S.movingMesh = platform->options.compareArgs("MOVING MESH", "TRUE");
  S.time = nekrs::startTime();

  if (S.in.abl) {
    auto &scalar = S.nrs->scalar;
    if (!scalar || !scalar->nameToIndex.count(S.in.temperature) || S.movingMesh) {
      fail("input.nekrs: an ABL needs the scalar " + S.in.temperature + " and a mesh at rest");
    }
    S.temperatureId = scalar->nameToIndex.at(S.in.temperature);
    auto &a = S.in.ablState;
    a.gamma = S.in.gamma;
    a.p00 = S.in.p;
    a.U = S.U;
  }

  buildMesh();

  S.matchPressure = S.in.receive && (S.in.pressureLevel == "match" ||
                    (S.in.pressureLevel == "auto" && S.nrs->fluid->ellipticSolverP->nullSpace()));

  for (const auto &name : S.in.scalars) {
    auto &scalar = S.nrs->scalar;
    if (!scalar || !scalar->nameToIndex.count(name)) {
      fail("input.nekrs: scalars: the case has no scalar " + name);
    }
    const int is = scalar->nameToIndex.at(name);
    if (contains(S.scalarId, is) || scalar->mesh(is) != S.mesh || !scalar->compute[is] || scalar->cvodeSolve[is]) {
      fail("input.nekrs: scalars: cannot exchange " + name +
           " (named twice, not on the fluid's mesh, or not solved by nekRS' own solver)");
    }
    S.scalarId.push_back(is);
    S.scalarPositive.push_back(name == "k" || name == "tau");
  }

  if (!S.in.receive && S.nrs->neknek) {
    fail("receive: 0 is for a case without interpolation boundaries");
  }
  if (S.nrs->neknek) {
    if (S.nrs->neknek->hasField("scalar")) {
      for (const int is : S.nrs->neknek->getField("scalar").filter) {
        const auto it = std::find(S.scalarId.begin(), S.scalarId.end(), is);
        if (it == S.scalarId.end()) {
          fail("scalar " + S.nrs->scalar->name[is] + " has an interpolation boundary, but is not in input.nekrs' scalars");
        }
        S.intScalar.push_back(static_cast<int>(it - S.scalarId.begin()));
      }
    }
    if (S.intScalar.size() != S.scalarId.size()) {
      fail("every exchanged scalar needs the boundary type int at the overset boundaries");
    }
    S.intNode = S.nrs->neknek->boundaryNodes();
    S.intU.resize(3 * S.intNode.size());
    S.intRate.resize(3 * S.intNode.size());
  }
  S.intS.resize(S.intScalar.size() * S.intNode.size());
  S.intSRate.resize(S.intS.size());
  installForcing();
  installScalarForcing();
  send();

  if (S.rank == 0) {
    printf("wake3d: free stream in WAKE3D's units: rho= %g p= %g U= %g (Mach %g, gamma %g)\n",
           S.in.rho, S.in.p, S.U, S.in.mach, S.in.gamma);
    printf("wake3d: %g between exchanges is %g in nekRS' units: %d steps of dt= %g\n",
           S.in.dt, window, S.substeps, S.dt);
    printf("wake3d: pressure level: %s\n", S.matchPressure ? "matched to the received pressure" : "nekRS' own");
    if (!S.in.receive) {
      printf("wake3d: nekRS donates only\n");
    }
    if (S.in.abl) {
      const auto &a = S.in.ablState;
      printf("wake3d: ABL sent with z up: theta_ref %g K, velocity unit %.6g m/s, grid unit %g m, |g| %.6g m/s^2\n",
             a.thetaRef, a.V(), a.gridUnit, a.gravity());
    }
  }
  nekrs::udfExecuteStep(S.time, S.tstep, 0);
  predictReceptorNodes();
}

/** Received values at the end of a time step. They belong to the time of the exchange, and on a moving mesh
 *  to the nodes' positions at the next exchange (see predictReceptorNodes). With several steps between
 *  exchanges the steps before the last one move them back with their gradient. The change in time is
 *  corrected only with receptor_extrapolation: 1. */
void extrapolateReceived(double theta)
{
  // without receptor_extrapolation the values were taken at the positions after the last of the steps
  S.theta = S.in.extrapolation ? theta : theta - 1;
  if (platform->app->neknek) {
    auto U = S.intU;
    for (size_t i = 0; i < U.size(); i++) {
      U[i] += S.theta * S.intRate[i];
    }
    platform->app->neknek->setExternalValues("fluid velocity", U);
    if (!S.intScalar.empty()) {
      auto s = S.intS;
      for (size_t i = 0; i < s.size(); i++) {
        s[i] += S.theta * S.intSRate[i];
      }
      platform->app->neknek->setExternalValues("scalar", s);
    }
  }
}

void advance()
{
  receive();
  nekrs::lastStep(0);
  for (int s = 0; s < S.substeps; s++) {
    S.tstep++;
    extrapolateReceived((s + 1.0) / S.substeps);
    nekrs::checkpointStep(0);
    nekrs::initStep(S.time, S.dt, S.tstep);
    forceScalars();
    for (int corrector = 1; !nekrs::runStep(corrector); corrector++) {
    }
    nekrs::finishStep();
    S.time += S.dt;
    const int freq = nekrs::printStepInfoFreq();
    if (freq && S.tstep % freq == 0) {
      nekrs::printStepInfo(S.time, S.tstep, true, true);
    }
  }
  if (S.movingMesh) {
    fetchGeometry();
    checkReceptorNodes();
    predictReceptorNodes();
  }
  send();
}

// ---------------------------------------------------------------------------
// TIOGA's callbacks (cells and indices from 1)
// ---------------------------------------------------------------------------

void countReceptorNodes(int *, int *n) { *n = S.mesh->Np; }

void createReceptorNodes(int *cell, int *, double *xyz)
{
  const size_t first = (*cell - base) * static_cast<size_t>(S.mesh->Np);
  for (int n = 0; n < S.mesh->Np; n++) {
    for (int d = 0; d < 3; d++) {
      xyz[3 * n + d] = S.xNext[d][first + n];
    }
  }
}

void donorInclusionTest(int *cell, double *xyz, int *pass, double *rst)
{
  *pass = S.map.find(*cell - base, xyz, rst) ? 1 : 0;
}

int solutionIndex(int cell)
{
  const size_t i = (cell - base) * static_cast<size_t>(S.mesh->Np) * S.nvar;
  return static_cast<int>(i) + base;
}

void createDonorFrac(int *cell, double *, int *nfrac, int *index, double *frac, double *rst, int *capacity)
{
  if (*capacity < S.mesh->Np) {
    fail("TIOGA has room for " + std::to_string(*capacity) + " weights: the polynomial order is too high");
  }
  *nfrac = S.mesh->Np;
  *index = solutionIndex(*cell);
  S.map.weights(rst, frac);
}

/** nodal values are the solution's coefficients */
void toReceptorCoefficients(int *cell, int *npts, double *f, int *ncoeff, int *index, double *a)
{
  *ncoeff = *npts;
  *index = solutionIndex(*cell);
  std::copy(f, f + *npts * S.nvar, a);
}

void cellsWithData(int *flag) { std::copy(S.hasData.begin(), S.hasData.end(), flag); }

} // namespace

extern "C" {

// ---- required ----

void driver_interface_initialize_group_mpi(MPI_Fint *groupComm)
{
  MPI_Comm_dup(MPI_Comm_f2c(*groupComm), &S.comm);
  MPI_Comm_rank(S.comm, &S.rank);
  MPI_Comm_size(S.comm, &S.size);
}

void driver_interface_initialize()
{
  try {
    setup();
  } catch (const std::exception &e) {
    fail(e.what());
  }
}

void driver_interface_unsteady_update(int *) { guarded(advance); }

// nekRS is time accurate: a steady update is a time step as well
void driver_interface_steady_update(int *) { guarded(advance); }

void driver_interface_output_solution(int *)
{
  guarded([] { nekrs::writeCheckpoint(S.time); });
}

void driver_interface_get_mesh(int *bodyTag, int *dim, int *nnode, int *nwbc, int *nobc, int *ncellTypes)
{
  *bodyTag = 1;
  *dim = 3;
  *nnode = static_cast<int>(S.vertexNode.size());
  *nwbc = static_cast<int>(S.wallNodes.size());
  *nobc = static_cast<int>(S.outerNodes.size());
  *ncellTypes = 1;
}

void driver_interface_get_cells(int *k, int *nv, int *ncell, int **conn)
{
  *nv = (*k == 1) ? 8 : 0;
  *ncell = (*k == 1) ? S.mesh->Nelements : 0;
  *conn = (*k == 1) ? S.hex.data() : nullptr;
}

void driver_interface_get_pointers(double **soln,
                                   double **xgeom,
                                   int **iblank,
                                   int **wallNodes,
                                   int **outerNodes,
                                   int **iblankCell,
                                   void **count,
                                   void **create,
                                   void **inclusion,
                                   void **frac,
                                   void **convert)
{
  *soln = S.soln.data();
  *xgeom = S.xgeom.data();
  *iblank = S.iblank.data();
  *wallNodes = S.wallNodes.data();
  *outerNodes = S.outerNodes.data();
  *iblankCell = S.iblankCell.data();
  *count = reinterpret_cast<void *>(countReceptorNodes);
  *create = reinterpret_cast<void *>(createReceptorNodes);
  *inclusion = reinterpret_cast<void *>(donorInclusionTest);
  *frac = reinterpret_cast<void *>(createDonorFrac);
  *convert = reinterpret_cast<void *>(toReceptorCoefficients);
}

// ---- optional ----

void driver_interface_get_cells_with_data_callback(void (**f)(int *)) { *f = cellsWithData; }

void driver_interface_point_inclusion(int *npts, double *xyz, int *cell)
{
  for (int i = 0; i < *npts; i++) {
    const int e = S.map.locate(xyz + 3 * i);
    cell[i] = e < 0 ? -1 : e + base;
  }
}

#ifdef WAKE3D_OFF_BODY
// wake3d takes a solver with this function for the off-body solver, whose overlap with the
// other ranks it finds with it (instead of with their bounding boxes)
void driver_interface_bounding_box_intersection(int *nbox, double *lo, double *hi, int *hit)
{
  for (int i = 0; i < *nbox; i++) {
    hit[i] = S.map.intersects(lo + 3 * i, hi + 3 * i) ? 1 : 0;
  }
}
#endif

void driver_interface_shutdown()
{
  guarded([] {
    if (S.nrs) {
      nekrs::finalize();
    }
  });
}

} // extern "C"
