// Unit tests for the planning core (no ROS needed).
// Built by colcon as a gtest; also builds standalone:  g++ -std=c++17 -O2 -Iinclude src/grid_planner.cpp test/test_grid_planner.cpp
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "site_planner/grid_planner.hpp"

using site_planner::Cell;
using site_planner::Grid;
using site_planner::Point2;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static void test_straight_line()
{
  Grid g(50, 20, 0.1, 0.0, 0.0);
  site_planner::PlanStats st;
  auto p = site_planner::astar(g, {10, 2}, {10, 40}, &st);
  CHECK(!p.empty());
  CHECK(std::abs(st.length_m - 3.8) < 1e-9);
}

static void test_diagonal_octile()
{
  Grid g(50, 50, 1.0, 0.0, 0.0);
  site_planner::PlanStats st;
  site_planner::astar(g, {0, 0}, {30, 30}, &st);
  CHECK(std::abs(st.length_m - 30 * std::sqrt(2.0)) < 1e-6);
}

static void test_wall_detour_and_blocked()
{
  Grid g(40, 40, 0.1, 0.0, 0.0);
  for (int r = 0; r < 35; ++r) {g.set_occupied({r, 20}, true);}  // wall with a gap at the top
  auto p = site_planner::astar(g, {5, 5}, {5, 35});
  CHECK(!p.empty());
  bool through_gap = false;
  for (auto & c : p) {
    CHECK(!g.occupied(c));
    if (c.col == 20) {through_gap = c.row >= 35;}
  }
  CHECK(through_gap);
  for (int r = 35; r < 40; ++r) {g.set_occupied({r, 20}, true);}  // close the gap
  CHECK(site_planner::astar(g, {5, 5}, {5, 35}).empty());
}

static void test_inflation()
{
  Grid g(41, 41, 0.1, 0.0, 0.0);
  g.set_occupied({20, 20}, true);
  Grid inf = g.inflated(0.4);
  CHECK(inf.occupied({20, 24}));
  CHECK(!inf.occupied({20, 25}));
  CHECK(inf.occupied({23, 22}));   // 3^2 + 2^2 = 13 <= 16
  CHECK(!inf.occupied({24, 24}));  // 32 > 16
}

static void test_world_roundtrip()
{
  Grid g(100, 100, 0.05, -0.52, -0.86);
  Point2 p{1.061, 24.226};
  Cell c = g.to_cell(p);
  Point2 q = g.to_world(c);
  CHECK(std::abs(q.x - p.x) <= 0.025 + 1e-9);
  CHECK(std::abs(q.y - p.y) <= 0.025 + 1e-9);
}

static void test_ordering_and_simplify()
{
  // points on a line given out of order: optimal visiting order is along the line
  std::vector<Point2> pts{{0, 0}, {3, 0}, {1, 0}, {4, 0}, {2, 0}};
  auto order = site_planner::order_waypoints(pts);
  CHECK(order.front() == 0);
  CHECK(std::abs(site_planner::tour_length(pts, order) - 4.0) < 1e-9);
  // an L-shaped polyline has exactly three corners (start, bend, end)
  std::vector<Point2> l;
  for (int i = 0; i <= 10; ++i) {l.push_back({i * 0.1, 0.0});}
  for (int i = 1; i <= 10; ++i) {l.push_back({1.0, i * 0.1});}
  auto keep = site_planner::simplify(l, 0.01);
  CHECK(keep.size() == 3);
  CHECK(keep[1] == 10);
}

// Optional: plan the real mission if the exported map is passed on the command line.
static void test_real_mission(const std::string & yaml, const std::string & csv)
{
  Grid g = Grid::load_map_yaml(yaml);
  Grid inf = g.inflated(0.4);
  auto wps = site_planner::load_waypoints_csv(csv);
  std::vector<Point2> pts;
  for (auto & w : wps) {pts.push_back({w.x, w.y});}
  double len = 0.0;
  std::vector<int> skipped;
  auto route = site_planner::plan_route(inf, pts, &len, &skipped);
  std::printf("real mission: %zu viewpoints, route %.1f m, %zu points, %zu legs skipped, %zu corners\n",
    wps.size(), len, route.size(), skipped.size(), site_planner::simplify(route, 0.1).size());
  auto order = site_planner::order_waypoints(pts);
  std::vector<int> csv_order(pts.size());
  for (std::size_t i = 0; i < pts.size(); ++i) {csv_order[i] = static_cast<int>(i);}
  std::printf("ordering (straight-line tour): C++ NN+2-opt %.1f m vs CSV order %.1f m\n",
    site_planner::tour_length(pts, order), site_planner::tour_length(pts, csv_order));
  CHECK(skipped.empty());
  CHECK(len > 80.0 && len < 120.0);
}

int main(int argc, char ** argv)
{
  test_straight_line();
  test_diagonal_octile();
  test_wall_detour_and_blocked();
  test_inflation();
  test_world_roundtrip();
  test_ordering_and_simplify();
  if (argc >= 3) {test_real_mission(argv[1], argv[2]);}
  std::printf(failures ? "%d FAILED\n" : "all tests passed\n", failures);
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
