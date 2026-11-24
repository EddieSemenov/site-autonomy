#include "site_planner/grid_planner.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace site_planner
{

Grid::Grid(int width, int height, double resolution, double origin_x, double origin_y)
: width_(width), height_(height), resolution_(resolution), origin_x_(origin_x), origin_y_(origin_y),
  data_(static_cast<std::size_t>(width) * height, 0)
{
}

namespace
{
std::string trim(const std::string & s)
{
  const auto a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) {return "";}
  const auto b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

std::string dir_of(const std::string & path)
{
  const auto p = path.find_last_of("/\\");
  return p == std::string::npos ? std::string(".") : path.substr(0, p);
}

// Read the next whitespace-separated token from a PGM header, skipping # comments.
std::string pgm_token(std::istream & in)
{
  std::string tok;
  while (in >> tok) {
    if (tok[0] == '#') {
      std::string rest;
      std::getline(in, rest);
      continue;
    }
    return tok;
  }
  throw std::runtime_error("unexpected end of PGM header");
}
}  // namespace

Grid Grid::load_map_yaml(const std::string & yaml_path)
{
  std::ifstream yf(yaml_path);
  if (!yf) {throw std::runtime_error("cannot open map yaml: " + yaml_path);}
  std::string image;
  double res = 0.05, ox = 0.0, oy = 0.0, occ_thresh = 0.65;
  int negate = 0;
  std::string line;
  while (std::getline(yf, line)) {
    const auto colon = line.find(':');
    if (colon == std::string::npos) {continue;}
    const std::string key = trim(line.substr(0, colon));
    std::string val = trim(line.substr(colon + 1));
    if (key == "image") {
      image = val;
    } else if (key == "resolution") {
      res = std::stod(val);
    } else if (key == "negate") {
      negate = std::stoi(val);
    } else if (key == "occupied_thresh") {
      occ_thresh = std::stod(val);
    } else if (key == "origin") {
      std::replace(val.begin(), val.end(), '[', ' ');
      std::replace(val.begin(), val.end(), ']', ' ');
      std::replace(val.begin(), val.end(), ',', ' ');
      std::istringstream ss(val);
      ss >> ox >> oy;
    }
  }
  if (image.empty()) {throw std::runtime_error("map yaml has no image: " + yaml_path);}
  const std::string img_path = (image[0] == '/') ? image : dir_of(yaml_path) + "/" + image;

  std::ifstream pf(img_path, std::ios::binary);
  if (!pf) {throw std::runtime_error("cannot open map image: " + img_path);}
  if (pgm_token(pf) != "P5") {throw std::runtime_error("only binary PGM (P5) maps are supported");}
  const int w = std::stoi(pgm_token(pf));
  const int h = std::stoi(pgm_token(pf));
  const int maxval = std::stoi(pgm_token(pf));
  pf.get();  // single whitespace after maxval
  std::vector<unsigned char> pix(static_cast<std::size_t>(w) * h);
  pf.read(reinterpret_cast<char *>(pix.data()), static_cast<std::streamsize>(pix.size()));
  if (pf.gcount() != static_cast<std::streamsize>(pix.size())) {
    throw std::runtime_error("map image truncated: " + img_path);
  }

  Grid g(w, h, res, ox, oy);
  for (int r = 0; r < h; ++r) {
    for (int c = 0; c < w; ++c) {
      // PGM row 0 is the top of the map; grid row 0 is the bottom
      const double v = pix[static_cast<std::size_t>(r) * w + c] / static_cast<double>(maxval);
      const double p_occ = negate ? v : 1.0 - v;
      g.set_occupied({h - 1 - r, c}, p_occ > occ_thresh);
    }
  }
  return g;
}

Cell Grid::to_cell(const Point2 & p) const
{
  return {static_cast<int>(std::lround((p.y - origin_y_) / resolution_)),
    static_cast<int>(std::lround((p.x - origin_x_) / resolution_))};
}

Point2 Grid::to_world(const Cell & c) const
{
  return {origin_x_ + c.col * resolution_, origin_y_ + c.row * resolution_};
}

Grid Grid::inflated(double radius_m) const
{
  Grid out = *this;
  const int k = static_cast<int>(radius_m / resolution_);
  std::vector<std::pair<int, int>> disk;
  for (int a = -k; a <= k; ++a) {
    for (int b = -k; b <= k; ++b) {
      if (a * a + b * b <= k * k) {disk.emplace_back(a, b);}
    }
  }
  for (int r = 0; r < height_; ++r) {
    for (int c = 0; c < width_; ++c) {
      if (!occupied({r, c})) {continue;}
      // interior cells (all 4 neighbours occupied) don't need spreading
      if (r > 0 && c > 0 && r < height_ - 1 && c < width_ - 1 &&
        occupied({r - 1, c}) && occupied({r + 1, c}) && occupied({r, c - 1}) && occupied({r, c + 1}))
      {
        continue;
      }
      for (const auto & [a, b] : disk) {
        const Cell n{r + a, c + b};
        if (in_bounds(n)) {out.set_occupied(n, true);}
      }
    }
  }
  return out;
}

std::optional<Cell> Grid::nearest_free(const Cell & c, int max_radius_cells) const
{
  if (in_bounds(c) && !occupied(c)) {return c;}
  std::optional<Cell> best;
  long best_d = std::numeric_limits<long>::max();
  for (int a = -max_radius_cells; a <= max_radius_cells; ++a) {
    for (int b = -max_radius_cells; b <= max_radius_cells; ++b) {
      const Cell n{c.row + a, c.col + b};
      const long d = static_cast<long>(a) * a + static_cast<long>(b) * b;
      if (d < best_d && in_bounds(n) && !occupied(n)) {
        best = n;
        best_d = d;
      }
    }
  }
  return best;
}

std::vector<Cell> astar(const Grid & grid, const Cell & start, const Cell & goal, PlanStats * stats)
{
  if (!grid.in_bounds(start) || !grid.in_bounds(goal) || grid.occupied(goal)) {return {};}
  const int W = grid.width();
  const int H = grid.height();
  const auto idx = [W](const Cell & c) {return static_cast<std::size_t>(c.row) * W + c.col;};
  const double SQ2 = std::sqrt(2.0);
  const auto heuristic = [&](const Cell & c) {
      const double dr = std::abs(c.row - goal.row), dc = std::abs(c.col - goal.col);
      return (dr + dc) + (SQ2 - 2.0) * std::min(dr, dc);  // octile distance
    };

  std::vector<double> g(static_cast<std::size_t>(W) * H, std::numeric_limits<double>::infinity());
  std::vector<int32_t> parent(static_cast<std::size_t>(W) * H, -1);
  using Item = std::pair<double, int32_t>;  // f, index
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
  g[idx(start)] = 0.0;
  open.emplace(heuristic(start), static_cast<int32_t>(idx(start)));
  static const int DR[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
  static const int DC[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
  std::size_t expanded = 0;
  bool found = false;

  while (!open.empty()) {
    const auto [f, ci] = open.top();
    open.pop();
    const Cell cur{ci / W, ci % W};
    if (f - heuristic(cur) > g[ci] + 1e-9) {continue;}  // stale entry
    if (cur == goal) {
      found = true;
      break;
    }
    ++expanded;
    for (int k = 0; k < 8; ++k) {
      const Cell n{cur.row + DR[k], cur.col + DC[k]};
      if (!grid.in_bounds(n) || grid.occupied(n)) {continue;}
      const double step = (DR[k] != 0 && DC[k] != 0) ? SQ2 : 1.0;
      const double ng = g[ci] + step;
      const std::size_t ni = idx(n);
      if (ng < g[ni]) {
        g[ni] = ng;
        parent[ni] = ci;
        open.emplace(ng + heuristic(n), static_cast<int32_t>(ni));
      }
    }
  }
  if (stats) {stats->expanded = expanded;}
  if (!found) {return {};}

  std::vector<Cell> path;
  for (int32_t i = static_cast<int32_t>(idx(goal)); i != -1; i = parent[i]) {
    path.push_back({i / W, i % W});
  }
  std::reverse(path.begin(), path.end());
  if (stats) {stats->length_m = g[idx(goal)] * grid.resolution();}
  return path;
}

std::vector<Point2> plan_route(
  const Grid & inflated, const std::vector<Point2> & waypoints,
  double * total_length_m, std::vector<int> * skipped_legs)
{
  std::vector<Point2> route;
  double total = 0.0;
  if (waypoints.empty()) {return route;}
  Cell cur = inflated.to_cell(waypoints.front());
  if (auto nf = inflated.nearest_free(cur)) {cur = *nf;}
  for (std::size_t i = 1; i < waypoints.size(); ++i) {
    const auto goal_opt = inflated.nearest_free(inflated.to_cell(waypoints[i]), 4);
    PlanStats st;
    std::vector<Cell> leg;
    if (goal_opt) {leg = astar(inflated, cur, *goal_opt, &st);}
    if (leg.empty()) {
      if (skipped_legs) {skipped_legs->push_back(static_cast<int>(i));}
      continue;
    }
    for (std::size_t k = route.empty() ? 0 : 1; k < leg.size(); ++k) {
      route.push_back(inflated.to_world(leg[k]));
    }
    total += st.length_m;
    cur = leg.back();
  }
  if (total_length_m) {*total_length_m = total;}
  return route;
}

double tour_length(const std::vector<Point2> & pts, const std::vector<int> & order)
{
  double L = 0.0;
  for (std::size_t i = 1; i < order.size(); ++i) {
    L += std::hypot(pts[order[i]].x - pts[order[i - 1]].x, pts[order[i]].y - pts[order[i - 1]].y);
  }
  return L;
}

std::vector<int> order_waypoints(const std::vector<Point2> & pts)
{
  const int n = static_cast<int>(pts.size());
  std::vector<int> order;
  if (n == 0) {return order;}
  const auto d = [&](int a, int b) {return std::hypot(pts[a].x - pts[b].x, pts[a].y - pts[b].y);};
  std::vector<bool> used(n, false);
  order.push_back(0);
  used[0] = true;
  for (int step = 1; step < n; ++step) {  // nearest neighbour
    int best = -1;
    double bd = std::numeric_limits<double>::infinity();
    for (int j = 0; j < n; ++j) {
      if (!used[j] && d(order.back(), j) < bd) {bd = d(order.back(), j); best = j;}
    }
    used[best] = true;
    order.push_back(best);
  }
  bool better = true;  // 2-opt (open tour, first point fixed)
  while (better) {
    better = false;
    for (int a = 1; a < n - 1; ++a) {
      for (int b = a + 1; b < n; ++b) {
        const double before = d(order[a - 1], order[a]) + (b + 1 < n ? d(order[b], order[b + 1]) : 0.0);
        const double after = d(order[a - 1], order[b]) + (b + 1 < n ? d(order[a], order[b + 1]) : 0.0);
        if (after < before - 1e-9) {
          std::reverse(order.begin() + a, order.begin() + b + 1);
          better = true;
        }
      }
    }
  }
  return order;
}

namespace
{
void rdp(const std::vector<Point2> & p, std::size_t i0, std::size_t i1, double tol, std::vector<bool> & keep)
{
  if (i1 <= i0 + 1) {return;}
  const double ax = p[i0].x, ay = p[i0].y, bx = p[i1].x, by = p[i1].y;
  const double len = std::hypot(bx - ax, by - ay);
  double dmax = -1.0;
  std::size_t imax = i0;
  for (std::size_t i = i0 + 1; i < i1; ++i) {
    const double dist = len < 1e-12 ? std::hypot(p[i].x - ax, p[i].y - ay) :
      std::abs((bx - ax) * (ay - p[i].y) - (ax - p[i].x) * (by - ay)) / len;
    if (dist > dmax) {dmax = dist; imax = i;}
  }
  if (dmax > tol) {
    keep[imax] = true;
    rdp(p, i0, imax, tol, keep);
    rdp(p, imax, i1, tol, keep);
  }
}
}  // namespace

std::vector<std::size_t> simplify(const std::vector<Point2> & pts, double tolerance_m)
{
  std::vector<std::size_t> out;
  if (pts.empty()) {return out;}
  std::vector<bool> keep(pts.size(), false);
  keep.front() = keep.back() = true;
  rdp(pts, 0, pts.size() - 1, tolerance_m, keep);
  for (std::size_t i = 0; i < pts.size(); ++i) {
    if (keep[i]) {out.push_back(i);}
  }
  return out;
}

std::vector<Waypoint> load_waypoints_csv(const std::string & path)
{
  std::ifstream f(path);
  if (!f) {throw std::runtime_error("cannot open waypoints csv: " + path);}
  std::vector<Waypoint> out;
  std::string line;
  std::getline(f, line);  // header
  while (std::getline(f, line)) {
    if (trim(line).empty()) {continue;}
    std::istringstream ss(line);
    std::string id, xs, ys, yaws;
    std::getline(ss, id, ',');
    std::getline(ss, xs, ',');
    std::getline(ss, ys, ',');
    std::getline(ss, yaws, ',');
    out.push_back({id, std::stod(xs), std::stod(ys), yaws.empty() ? 0.0 : std::stod(yaws)});
  }
  return out;
}

}  // namespace site_planner
