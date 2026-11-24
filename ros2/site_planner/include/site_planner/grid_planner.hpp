// Grid planning core for the site robot: map loading, inflation and A*.
// Plain C++17 with no ROS dependency, so it can be unit-tested on its own.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace site_planner
{

struct Cell
{
  int row;  // y index, row 0 at origin.y (bottom of the map)
  int col;  // x index, col 0 at origin.x
  bool operator==(const Cell & o) const {return row == o.row && col == o.col;}
};

struct Point2
{
  double x;
  double y;
};

// Occupancy grid in the ROS convention: row 0 is the bottom (y = origin_y).
class Grid
{
public:
  Grid() = default;
  Grid(int width, int height, double resolution, double origin_x, double origin_y);

  // Load a Nav2 map_server map (YAML + binary PGM). Throws std::runtime_error on failure.
  static Grid load_map_yaml(const std::string & yaml_path);

  int width() const {return width_;}
  int height() const {return height_;}
  double resolution() const {return resolution_;}
  double origin_x() const {return origin_x_;}
  double origin_y() const {return origin_y_;}

  bool in_bounds(const Cell & c) const
  {
    return c.row >= 0 && c.col >= 0 && c.row < height_ && c.col < width_;
  }
  bool occupied(const Cell & c) const {return data_[index(c)] != 0;}
  void set_occupied(const Cell & c, bool v) {data_[index(c)] = v ? 1 : 0;}
  const std::vector<uint8_t> & data() const {return data_;}

  Cell to_cell(const Point2 & p) const;
  Point2 to_world(const Cell & c) const;

  // Copy with every obstacle grown by a disk of the given radius (metres).
  Grid inflated(double radius_m) const;

  // Nearest free cell within max_radius_cells (the cell itself if free).
  std::optional<Cell> nearest_free(const Cell & c, int max_radius_cells = 40) const;

private:
  std::size_t index(const Cell & c) const
  {
    return static_cast<std::size_t>(c.row) * width_ + c.col;
  }
  int width_ = 0;
  int height_ = 0;
  double resolution_ = 0.05;
  double origin_x_ = 0.0;
  double origin_y_ = 0.0;
  std::vector<uint8_t> data_;  // 1 = occupied
};

struct PlanStats
{
  std::size_t expanded = 0;
  double length_m = 0.0;
};

// 8-connected A* with an octile heuristic. Returns an empty vector if there is no path.
std::vector<Cell> astar(const Grid & grid, const Cell & start, const Cell & goal, PlanStats * stats = nullptr);

// Plan through waypoints in the given order (each leg with A*), as world points.
// Legs whose goal is blocked or unreachable are skipped and reported in skipped_legs.
std::vector<Point2> plan_route(
  const Grid & inflated, const std::vector<Point2> & waypoints,
  double * total_length_m = nullptr, std::vector<int> * skipped_legs = nullptr);

// Visiting order: nearest neighbour from waypoint 0, then 2-opt (Euclidean distances, start fixed).
std::vector<int> order_waypoints(const std::vector<Point2> & pts);
double tour_length(const std::vector<Point2> & pts, const std::vector<int> & order);

// Ramer-Douglas-Peucker: indices of the points that survive simplification (the route's corners).
std::vector<std::size_t> simplify(const std::vector<Point2> & pts, double tolerance_m);

// Load "id,x,y,yaw" CSV (header line first). Returns (id, x, y, yaw) tuples.
struct Waypoint
{
  std::string id;
  double x;
  double y;
  double yaw;
};
std::vector<Waypoint> load_waypoints_csv(const std::string & path);

}  // namespace site_planner
