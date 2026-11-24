// site_planner_node: plans the inspection route through BIM-derived viewpoints and publishes it.
//
// Publishes
//   /map                 nav_msgs/OccupancyGrid   (transient local, for RViz and other nodes)
//   /plan                nav_msgs/Path            mission route, or a path to the last clicked goal
//   /viewpoints          visualization_msgs/MarkerArray
// Subscribes
//   /goal_pose           geometry_msgs/PoseStamped  (RViz "2D Goal Pose"): plan from the current start to it
//   /initialpose         geometry_msgs/PoseWithCovarianceStamped (RViz "2D Pose Estimate"): set the start
// Parameters
//   map_yaml (string), mission_csv (string, optional), inflation_radius (double, m), frame_id (string)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/pose_with_covariance_stamped.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "site_planner/grid_planner.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

using site_planner::Grid;
using site_planner::Point2;

class SitePlannerNode : public rclcpp::Node
{
public:
  SitePlannerNode()
  : Node("site_planner")
  {
    const auto map_yaml = declare_parameter<std::string>("map_yaml", "");
    const auto mission_csv = declare_parameter<std::string>("mission_csv", "");
    inflation_ = declare_parameter<double>("inflation_radius", 0.4);
    frame_ = declare_parameter<std::string>("frame_id", "map");
    // display-only settings: keep messages small (some DDS setups, e.g. Fast DDS under WSL, drop large messages)
    display_res_ = declare_parameter<double>("map_display_resolution", 0.25);
    path_stride_ = static_cast<std::size_t>(declare_parameter<int>("path_stride", 10));
    optimise_order_ = declare_parameter<bool>("optimise_order", true);
    corner_tolerance_ = declare_parameter<double>("corner_tolerance", 0.1);
    if (map_yaml.empty()) {
      throw std::runtime_error("parameter map_yaml is required");
    }

    const auto t0 = std::chrono::steady_clock::now();
    grid_ = Grid::load_map_yaml(map_yaml);
    inflated_ = grid_.inflated(inflation_);
    RCLCPP_INFO(get_logger(), "map %dx%d @ %.3f m, inflated by %.2f m in %.0f ms",
      grid_.width(), grid_.height(), grid_.resolution(), inflation_, ms_since(t0));

    const auto latched = rclcpp::QoS(1).transient_local().reliable();
    map_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("map", latched);
    path_pub_ = create_publisher<nav_msgs::msg::Path>("plan", latched);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("viewpoints", latched);
    goal_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      "goal_pose", 10, [this](geometry_msgs::msg::PoseStamped::SharedPtr m) {on_goal(*m);});
    start_sub_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "initialpose", 10, [this](geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr m) {
        start_ = {m->pose.pose.position.x, m->pose.pose.position.y};
        chain_.clear();
        chain_len_ = 0.0;
        route_pts_.clear();
        publish_markers();
        RCLCPP_INFO(get_logger(), "start set to (%.2f, %.2f); manual route cleared", start_.x, start_.y);
      });

    publish_map();
    if (!mission_csv.empty()) {
      waypoints_ = site_planner::load_waypoints_csv(mission_csv);
      if (!waypoints_.empty()) {
        start_ = {waypoints_.front().x, waypoints_.front().y};
      }
      plan_mission();
      publish_markers();
    }
    // republish every 2 s so late-joining or volatile subscribers (e.g. RViz with default QoS) still get everything
    timer_ = create_wall_timer(std::chrono::seconds(2), [this]() {
        publish_map();
        if (!last_path_.poses.empty()) {path_pub_->publish(last_path_);}
        if (!waypoints_.empty() || !route_pts_.empty()) {publish_markers();}
      });
  }

private:
  static double ms_since(std::chrono::steady_clock::time_point t0)
  {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

  void publish_map()
  {
    // downsample for display: each output cell = worst of the k x k block (obstacle > inflation margin > free)
    const int k = std::max(1, static_cast<int>(std::lround(display_res_ / grid_.resolution())));
    const int w = (grid_.width() + k - 1) / k;
    const int h = (grid_.height() + k - 1) / k;
    nav_msgs::msg::OccupancyGrid msg;
    msg.header.frame_id = frame_;
    msg.header.stamp = now();
    msg.info.resolution = static_cast<float>(grid_.resolution() * k);
    msg.info.width = static_cast<uint32_t>(w);
    msg.info.height = static_cast<uint32_t>(h);
    // grid cell centres sit on the original origin; shift by half a fine cell so the coarse cells line up
    msg.info.origin.position.x = grid_.origin_x() - 0.5 * grid_.resolution();
    msg.info.origin.position.y = grid_.origin_y() - 0.5 * grid_.resolution();
    msg.info.origin.orientation.w = 1.0;
    msg.data.assign(static_cast<std::size_t>(w) * h, 0);
    for (int r = 0; r < grid_.height(); ++r) {
      for (int c = 0; c < grid_.width(); ++c) {
        const int8_t v = grid_.occupied({r, c}) ? 100 : (inflated_.occupied({r, c}) ? 50 : 0);
        auto & out = msg.data[static_cast<std::size_t>(r / k) * w + c / k];
        if (v > out) {out = v;}
      }
    }
    map_pub_->publish(msg);
  }

  // one pose every `stride` grid cells (default 4 = 20 cm) keeps the message small; always keeps the last point
  static std::vector<Point2> decimate(const std::vector<Point2> & in, std::size_t stride = 4)
  {
    std::vector<Point2> out;
    for (std::size_t i = 0; i < in.size(); i += stride) {out.push_back(in[i]);}
    if (!in.empty() && (in.size() - 1) % stride != 0) {out.push_back(in.back());}
    return out;
  }

  nav_msgs::msg::Path to_path_msg(const std::vector<Point2> & pts_full)
  {
    const auto pts = decimate(pts_full, path_stride_);
    nav_msgs::msg::Path path;
    path.header.frame_id = frame_;
    path.header.stamp = now();
    for (std::size_t i = 0; i < pts.size(); ++i) {
      geometry_msgs::msg::PoseStamped ps;
      ps.header = path.header;
      ps.pose.position.x = pts[i].x;
      ps.pose.position.y = pts[i].y;
      // heading along the path (yaw about z)
      const auto & a = pts[i];
      const auto & b = pts[std::min(i + 1, pts.size() - 1)];
      const auto & c = pts[i > 0 ? i - 1 : 0];
      const double yaw = (i + 1 < pts.size()) ? std::atan2(b.y - a.y, b.x - a.x) : std::atan2(a.y - c.y, a.x - c.x);
      ps.pose.orientation.z = std::sin(yaw / 2.0);
      ps.pose.orientation.w = std::cos(yaw / 2.0);
      path.poses.push_back(ps);
    }
    return path;
  }

  void plan_mission()
  {
    std::vector<Point2> pts;
    for (const auto & w : waypoints_) {pts.push_back({w.x, w.y});}
    const auto t0 = std::chrono::steady_clock::now();
    double len_csv = 0.0;
    std::vector<int> skipped;
    auto route = site_planner::plan_route(inflated_, pts, &len_csv, &skipped);
    RCLCPP_INFO(get_logger(), "mission (CSV order): %zu viewpoints, route %.1f m, %zu legs skipped",
      waypoints_.size(), len_csv, skipped.size());
    if (optimise_order_ && pts.size() > 2) {
      // order the viewpoints in C++ (nearest neighbour + 2-opt), plan it, keep it if the real route is shorter
      const auto order = site_planner::order_waypoints(pts);
      std::vector<Point2> pts_opt;
      std::vector<site_planner::Waypoint> wps_opt;
      for (int i : order) {pts_opt.push_back(pts[i]); wps_opt.push_back(waypoints_[i]);}
      double len_opt = 0.0;
      std::vector<int> skipped_opt;
      auto route_opt = site_planner::plan_route(inflated_, pts_opt, &len_opt, &skipped_opt);
      RCLCPP_INFO(get_logger(), "mission (C++ NN + 2-opt order): route %.1f m, %zu legs skipped",
        len_opt, skipped_opt.size());
      if (skipped_opt.size() <= skipped.size() && len_opt < len_csv) {
        route = route_opt;
        waypoints_ = wps_opt;
        skipped = skipped_opt;
        RCLCPP_INFO(get_logger(), "using the C++ order: %.1f m shorter", len_csv - len_opt);
      } else {
        RCLCPP_INFO(get_logger(), "keeping the CSV order");
      }
    }
    for (int s_ : skipped) {
      RCLCPP_WARN(get_logger(), "no path to viewpoint %d (%s)", s_, waypoints_[s_].id.c_str());
    }
    route_pts_ = route;
    RCLCPP_INFO(get_logger(), "planned in %.0f ms, %zu corners", ms_since(t0),
      site_planner::simplify(route_pts_, corner_tolerance_).size());
    last_path_ = to_path_msg(route);
    path_pub_->publish(last_path_);
  }

  void on_goal(const geometry_msgs::msg::PoseStamped & goal)
  {
    const Point2 g{goal.pose.position.x, goal.pose.position.y};
    const auto s = inflated_.nearest_free(inflated_.to_cell(start_));
    const auto e = inflated_.nearest_free(inflated_.to_cell(g), 4);
    if (!s || !e) {
      RCLCPP_WARN(get_logger(), "start or goal is inside an obstacle");
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    site_planner::PlanStats st;
    const auto cells = site_planner::astar(inflated_, *s, *e, &st);
    if (cells.empty()) {
      RCLCPP_WARN(get_logger(), "no path from (%.2f, %.2f) to (%.2f, %.2f)", start_.x, start_.y, g.x, g.y);
      return;
    }
    // each click adds a leg to one manual route; "2D Pose Estimate" clears it and sets a new start
    for (std::size_t k = chain_.empty() ? 0 : 1; k < cells.size(); ++k) {
      chain_.push_back(inflated_.to_world(cells[k]));
    }
    chain_len_ += st.length_m;
    ++chain_legs_;
    RCLCPP_INFO(get_logger(), "leg to (%.2f, %.2f): %.1f m, %zu cells expanded, %.1f ms | manual route: %.1f m",
      g.x, g.y, st.length_m, st.expanded, ms_since(t0), chain_len_);
    last_path_ = to_path_msg(chain_);
    path_pub_->publish(last_path_);
    route_pts_ = chain_;
    publish_markers();
    start_ = inflated_.to_world(cells.back());  // next click plans on from here
  }

  visualization_msgs::msg::Marker base_marker(const std::string & ns, int id, int type)
  {
    visualization_msgs::msg::Marker m;
    m.header.frame_id = frame_;
    m.header.stamp = now();
    m.ns = ns;
    m.id = id;
    m.type = type;
    m.action = visualization_msgs::msg::Marker::ADD;
    m.pose.orientation.w = 1.0;
    m.color.a = 1.0f;
    return m;
  }

  static void set_yaw(visualization_msgs::msg::Marker & m, double yaw)
  {
    m.pose.orientation.z = std::sin(yaw / 2.0);
    m.pose.orientation.w = std::cos(yaw / 2.0);
  }

  void publish_markers()
  {
    visualization_msgs::msg::MarkerArray arr;
    visualization_msgs::msg::Marker clear;
    clear.header.frame_id = frame_;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    arr.markers.push_back(clear);
    for (std::size_t i = 0; i < waypoints_.size(); ++i) {
      const auto & w = waypoints_[i];
      auto m = base_marker("viewpoints", static_cast<int>(i), visualization_msgs::msg::Marker::SPHERE);
      m.pose.position.x = w.x;
      m.pose.position.y = w.y;
      m.pose.position.z = 0.15;
      m.scale.x = m.scale.y = m.scale.z = 0.3;
      m.color.r = 0.1f; m.color.g = 0.4f; m.color.b = 1.0f;
      arr.markers.push_back(m);
      auto t = base_marker("order", static_cast<int>(i), visualization_msgs::msg::Marker::TEXT_VIEW_FACING);
      t.pose.position.x = w.x;
      t.pose.position.y = w.y;
      t.pose.position.z = 0.6;
      t.scale.z = 0.4;
      t.color.r = t.color.g = t.color.b = 1.0f;
      t.text = std::to_string(i);
      arr.markers.push_back(t);
      // capture direction: which way to face to see the column
      auto a = base_marker("capture_direction", static_cast<int>(i), visualization_msgs::msg::Marker::ARROW);
      a.pose.position.x = w.x;
      a.pose.position.y = w.y;
      a.pose.position.z = 0.05;
      set_yaw(a, w.yaw);
      a.scale.x = 0.7; a.scale.y = 0.08; a.scale.z = 0.08;
      a.color.r = 1.0f; a.color.g = 0.55f; a.color.b = 0.0f;
      arr.markers.push_back(a);
    }
    // route corners (direction changes), each with an arrow along the next straight
    const auto keep = site_planner::simplify(route_pts_, corner_tolerance_);
    for (std::size_t k = 0; k + 1 < keep.size(); ++k) {
      const auto & p = route_pts_[keep[k]];
      const auto & q = route_pts_[keep[k + 1]];
      auto a = base_marker("route_corners", static_cast<int>(k), visualization_msgs::msg::Marker::ARROW);
      a.pose.position.x = p.x;
      a.pose.position.y = p.y;
      a.pose.position.z = 0.1;
      set_yaw(a, std::atan2(q.y - p.y, q.x - p.x));
      a.scale.x = 0.5; a.scale.y = 0.1; a.scale.z = 0.1;
      a.color.r = 0.1f; a.color.g = 0.9f; a.color.b = 0.2f;
      arr.markers.push_back(a);
    }
    marker_pub_->publish(arr);
  }

  Grid grid_;
  Grid inflated_;
  double inflation_ = 0.4;
  double display_res_ = 0.25;
  std::size_t path_stride_ = 10;
  bool optimise_order_ = true;
  double corner_tolerance_ = 0.1;
  std::vector<Point2> route_pts_;  // full-resolution current route (mission or manual)
  std::string frame_ = "map";
  std::vector<site_planner::Waypoint> waypoints_;
  Point2 start_{0.0, 0.0};
  std::vector<Point2> chain_;  // manual route built from goal clicks
  double chain_len_ = 0.0;
  int chain_legs_ = 0;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr map_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr start_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
  nav_msgs::msg::Path last_path_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<SitePlannerNode>());
  } catch (const std::exception & e) {
    RCLCPP_FATAL(rclcpp::get_logger("site_planner"), "%s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
