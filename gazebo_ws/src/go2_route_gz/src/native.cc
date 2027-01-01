#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <thread>
#include <gz/plugin/Register.hh>
#include <gz/sim/Joint.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/ContactSensorData.hh>
#include <gz/sim/components/LinearVelocityCmd.hh>
#include <gz/sim/components/AngularVelocityCmd.hh>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <go2_route_gz/msg/sim_state.hpp>

namespace go2 {
using namespace gz::sim;
using namespace std::chrono_literals;
using State = go2_route_gz::msg::SimState;
using JS = sensor_msgs::msg::JointState;
using Odom = nav_msgs::msg::Odometry;
using Clock = rosgraph_msgs::msg::Clock;

class Native : public System, public ISystemConfigure, public ISystemPreUpdate {
  std::shared_ptr<rclcpp::Node> node;
  rclcpp::Publisher<State>::SharedPtr pub;
  rclcpp::Publisher<Clock>::SharedPtr clockPub;
  rclcpp::Publisher<JS>::SharedPtr jointPub;
  rclcpp::Publisher<Odom>::SharedPtr odomPub;
  rclcpp::Subscription<JS>::SharedPtr commands;
  rclcpp::executors::SingleThreadedExecutor::SharedPtr exec;
  State s;
  bool training = std::getenv("GO2_GZ_TRAIN") != nullptr;
  Entity robot{};
  rclcpp::Subscription<Odom>::SharedPtr resetSub;
  Odom::ConstSharedPtr resetRequest;
  Link base;
  std::vector<Link> calves;
  std::vector<Joint> joints;
  std::vector<Entity> feet, body;
  const double home[3] = {0., .9, -1.8};
  std::vector<double> target;
  bool clearVelocity = false;
  bool received = false;
  int misses = 0;

  void Configure(const Entity &id, const std::shared_ptr<const sdf::Element> &,
                 EntityComponentManager &ecm, EventManager &) override {
    if (!rclcpp::ok()) rclcpp::init(0, nullptr, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
    node = std::make_shared<rclcpp::Node>("gazebo_go2","/go2_sim");
    exec = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
    exec->add_node(node);
    pub = node->create_publisher<State>("state",1);
    jointPub = node->create_publisher<JS>("joint_states",5);
    odomPub = node->create_publisher<Odom>("odom",5);
    clockPub = node->create_publisher<Clock>("/clock",5);
    commands = node->create_subscription<JS>("targets",1,[this](JS::ConstSharedPtr msg){
      if (msg->header.stamp != s.joints.header.stamp || msg->name != s.joints.name ||
          msg->position.size()!=12) return;
      for (int i=0;i<12;++i)
        if (!std::isfinite(msg->position[i]) || std::abs(msg->position[i]-home[i%3])>.25001) return;
      target = msg->position;
      received = true;
    });
    robot=id;
    if (training) {
      resetSub=node->create_subscription<Odom>("training_reset",1,[this](Odom::ConstSharedPtr msg){
        if (msg->header.stamp != s.joints.header.stamp) return;
        resetRequest=msg;
        received=true;
      });
    }
    Model model(id);
    base = Link(model.LinkByName(ecm,"base_link"));
    base.EnableVelocityChecks(ecm);
    for (std::string leg: {"FR","FL","RR","RL"}) {
      for (std::string segment: {"hip","thigh","calf"}) {
        auto name = leg+"_"+segment+"_joint";
        Joint j(model.JointByName(ecm,name));
        if (!j.Valid(ecm)) throw std::runtime_error("Missing "+name);
        j.EnablePositionCheck(ecm);
        j.EnableVelocityCheck(ecm);
        joints.push_back(j);
        s.joints.name.push_back(name);
        target.push_back(home[(joints.size()-1)%3]);
      }
      calves.emplace_back(model.LinkByName(ecm,leg+"_calf"));
      auto foot = calves.back().CollisionByName(ecm,leg+"_foot");
      if (!foot) throw std::runtime_error("Missing foot "+leg);
      feet.push_back(foot);
    }
    for (auto link:model.Links(ecm)) {
      for (auto col:Link(link).Collisions(ecm)) {
        if (!ecm.Component<components::ContactSensorData>(col))
          ecm.CreateComponent(col,components::ContactSensorData());
        if (std::find(feet.begin(),feet.end(),col)==feet.end()) body.push_back(col);
      }
    }
    s.joints.position.resize(12);
    s.joints.velocity.resize(12);
    s.base.header.frame_id="world";
    s.base.child_frame_id="base_link";
    RCLCPP_INFO(node->get_logger(),"Gazebo Go2 ready: 12 joints, 4 feet, ROS 2 only");
  }

  void contacts(const EntityComponentManager &ecm, Entity id, int index) {
    auto c=ecm.Component<components::ContactSensorData>(id);
    if (!c) return;
    for (const auto &hit:c->Data().contact()) {
      for (int k=0;k<hit.normal_size();++k) {
        if (hit.wrench_size()>k) {
          const auto &f=hit.wrench(k).body_1_wrench().force();
          if (f.x()*f.x()+f.y()*f.y()+f.z()*f.z()<=1.) continue;
        }
        if (index<0) s.body_contact=true;
        else if (std::abs(hit.normal(k).z())>=.85) s.support[index]=true;
        else s.riser[index]=true;
      }
    }
  }

  void exchange(EntityComponentManager &ecm, int64_t ns) {
    s.base.header.stamp = s.joints.header.stamp = rclcpp::Time(ns);
    Clock clock;
    clock.clock=s.joints.header.stamp;
    clockPub->publish(clock);
    auto pose=worldPose(base.Entity(),ecm);
    auto rot=pose.Rot();
    auto &p=s.base.pose.pose;
    p.position.x=pose.Pos().X(); p.position.y=pose.Pos().Y(); p.position.z=pose.Pos().Z();
    p.orientation.x=rot.X(); p.orientation.y=rot.Y(); p.orientation.z=rot.Z(); p.orientation.w=rot.W();
    auto angular=rot.RotateVectorReverse(base.WorldAngularVelocity(ecm).value_or(gz::math::Vector3d::Zero));
    auto linear=rot.RotateVectorReverse(base.WorldLinearVelocity(ecm).value_or(gz::math::Vector3d::Zero));
    auto &t=s.base.twist.twist;
    t.angular.x=angular.X(); t.angular.y=angular.Y(); t.angular.z=angular.Z();
    t.linear.x=linear.X(); t.linear.y=linear.Y(); t.linear.z=linear.Z();
    s.support.fill(false); s.riser.fill(false); s.body_contact=false;
    for (int i=0;i<4;++i) {
      auto calf=worldPose(calves[i].Entity(),ecm);
      auto center=calf.Pos()+calf.Rot().RotateVector({-.002,0,-.213});
      s.foot_x[i]=center.X();
      s.foot_z[i]=center.Z()-.022;
      contacts(ecm,feet[i],i);
    }
    for (auto id:body) contacts(ecm,id,-1);
    jointPub->publish(s.joints);
    odomPub->publish(s.base);
    // Hold the physics tick until the matching ROS reply, with a bounded timeout.
    received=false;
    auto wait = ns==0 ? 6000ms : (misses<2 ? 150ms : 2ms);
    if (training) wait=15000ms;
    auto end=std::chrono::steady_clock::now()+wait;
    auto next=std::chrono::steady_clock::now();
    while (rclcpp::ok() && !received && std::chrono::steady_clock::now()<end) {
      if (std::chrono::steady_clock::now()>=next) {
        pub->publish(s);
        next=std::chrono::steady_clock::now()+100ms;
      }
      exec->spin_once(1ms);
      if (training && ns>0 && pub->get_subscription_count()==0) break;
    }
    if (received) misses=0;
    else {
      if (misses++==0) RCLCPP_WARN(node->get_logger(),"No matching ROS reply, holding nominal pose");
      for(int i=0;i<12;++i) target[i]=home[i%3];
    }
  }

  void PreUpdate(const UpdateInfo &info,EntityComponentManager &ecm) override {
    if(info.paused || !node) return;
    if (clearVelocity) {
      ecm.RemoveComponent<components::LinearVelocityCmd>(base.Entity());
      ecm.RemoveComponent<components::AngularVelocityCmd>(base.Entity());
      clearVelocity=false;
    }
    const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(info.simTime-info.dt).count();
    for(int i=0;i<12;++i) {
      auto q=joints[i].Position(ecm), v=joints[i].Velocity(ecm);
      s.joints.position[i]=home[i%3]+(q && !q->empty()?q->front():0.);
      s.joints.velocity[i]=v && !v->empty()?v->front():0.;
    }
    if(ns%20000000==0) exchange(ecm,ns);
    if (resetRequest) {
      auto &p=resetRequest->pose.pose;
      Model(robot).SetWorldPoseCmd(ecm,gz::math::Pose3d(
          {p.position.x,p.position.y,p.position.z},
          {p.orientation.w,p.orientation.x,p.orientation.y,p.orientation.z}));
      clearVelocity=true;
      base.SetLinearVelocity(ecm,gz::math::Vector3d::Zero);
      base.SetAngularVelocity(ecm,gz::math::Vector3d::Zero);
      for(int i=0;i<12;++i) {
        joints[i].ResetPosition(ecm,{0.});
        joints[i].ResetVelocity(ecm,{0.});
        joints[i].SetForce(ecm,{0.});
        target[i]=home[i%3];
      }
      resetRequest.reset();
      return;
    }
    for(int i=0;i<12;++i) {
      double limit=i%3==2?45.43:23.7;
      double torque=50*(target[i]-s.joints.position[i])-3.5*s.joints.velocity[i];
      joints[i].SetForce(ecm,{std::clamp(torque,-limit,limit)});
    }
  }
};
}
GZ_ADD_PLUGIN(go2::Native,gz::sim::System,go2::Native::ISystemConfigure,go2::Native::ISystemPreUpdate)
