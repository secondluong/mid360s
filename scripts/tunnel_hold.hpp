// Held along a tunnel by the wearer's steps: built into Point-LIO (scripts/patch-point-lio.py, patch_tunnel_hold).
//
// In a tunnel every surface the lidar sees faces across it: the walls, the floor, the roof. Nothing says how far
// along it the device is, nor how fast it goes that way, and what the filter has instead is the accelerometer
// summed twice, with the pitch along the tunnel no better known: the map it draws curls, 3° a minute on the walk
// recorded in one (2026-12-21, 690 m in and out again), and gravity then pulls along the tunnel. Point-LIO's pose
// went up and down the first straight at up to 4.8 m/s under a wearer walking steadily, ran off at 5-9 m/s six
// times, and slid 6-12 m at a time under one standing at his work.
//
// What the filter is not told there, the wearer's steps do say: that he stands, or how fast he walks.
// map_frame.py finds the tunnel (scripts/tunnel.py) and what the steps say (scripts/pace.py) and sends both on
// /pointlio/pace; here it is laid on the filter's velocity, once a scan:
//
//   Way     which way he is going, which the steps do not say: the way the filter has him going wherever the
//           lidar holds it, kept through the tunnel and followed round its bends. After he has stood or turned
//           about it is the way he went before, or back that way, as the device heads as it did then or the
//           other way about; and only if it heads neither way, as the accelerometer has him set off.
//           A Point-LIO started in the tunnel is told it.
//   measure the steps' word as a measurement of the velocity: none of it, level, for one standing; the steps'
//           speed along his way for one walking; no more than a wearer on foot can make for anything else.
//   lay     that measurement on a covariance: the gain, the step and the covariance after.
//   loosen  lets the filter find which way is down again in a map that has curled.
//
// Nothing here knows of ROS or of Point-LIO's state but where its velocity and gravity are: test_tunnel_hold.cpp.
#ifndef TUNNEL_HOLD_HPP
#define TUNNEL_HOLD_HPP

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <deque>
#include <utility>

namespace tunnel_hold {

const int VEL = 12;          // the velocity's place in state_output's error state,
const int GRAV = 21;         // and gravity's
const double STALE_S = 1.0;  // the steps' word is of no use older than this
const double SLOW = 0.3;     // m/s: under this, and under a third of the steps' speed, which way he goes is not known
const double ALONG = 0.7;    // of his speed along the way kept: it is then followed,
const double FOLLOW = 0.2;   // by this much a scan (round a bend in half a second)
const double TURN_S = 5.0;   // the device turned TURN within this: he may have turned about
const double TURN = 1.75;    // rad, 100°
const double TURNING_S = 1.5;  // and is still turning if by TURNING within this
const double TURNING = 0.7;  // rad, 40°
const double LAG_S = 3.0;    // the way and the heading are remembered as they were this long before: he may stop and turn at once
const double SAME = 1.05;    // rad, 60°: heading within this of what it was, he goes on as he did; of the other way about, back
const double DOWN_DRIFT = 0.02;  // m/s² a root second: how fast "down" may wander in a curling map (3° a minute is 0.009)

typedef Eigen::Vector3d V3;

// What map_frame.py says: at t (the IMU's clock) whether the scans are a tunnel's; the wearer's speed over the
// ground by his steps, m/s, good to sigma, or under 0 when they do not say; and the most it can be whatever he does.
// And, to a Point-LIO started anew in a tunnel under a wearer walking, which way he was going: hint, rad in its
// frame, or NO_HINT. It has him standing, and nothing it sees says otherwise.
const double NO_HINT = -10.0;

struct Pace {
    double t = -1e18, speed = -1.0, sigma = 0.3, most = 0.0, hint = NO_HINT;
    bool tunnel = false;
};

enum Kind { NONE = 0, STILL = 1, WALK = 2, MOST = 3 };

inline bool standing(const Pace &p) { return p.speed >= 0.0 && p.speed < 0.05; }
inline bool walking(const Pace &p) { return p.speed >= 0.05; }

// The part of v that is level, `down` being gravity as the filter has it.
inline V3 level(const V3 &v, const V3 &down) {
    double g2 = down.squaredNorm();
    return g2 > 1e-12 ? V3(v - down * (v.dot(down) / g2)) : v;
}

// Which way the wearer is going.
class Way {
public:
    bool known = false;
    V3 d = V3::UnitX();   // level, of length 1

    // Once a scan: the steps' word, the velocity as the filter has it (level part), and the device's heading.
    void see(const Pace &p, double now, const V3 &v, const V3 &down, double yaw) {
        bool turning = turned(now, yaw);
        if (std::fabs(now - p.t) > STALE_S) {
            known = had = fresh = false;   // nobody says where we are: nothing is kept
            return;
        }
        if (standing(p)) {
            known = fresh = false;   // he may set off either way: see as_before
            return;
        }
        V3 lv = level(v, down);
        double speed = lv.norm();
        if (!p.tunnel) {
            // The lidar holds the pose all round: he goes the way it has him going.
            if (speed > SLOW) {
                d = lv / speed;
                known = true;
            }
        } else if (walking(p) && p.hint > NO_HINT / 2.0) {
            d = level(V3(std::cos(p.hint), std::sin(p.hint), 0.0), down).normalized();   // as he went before it was started
            taken(yaw);
        } else if (known) {
            d = level(d, down).normalized();
            if (speed > SLOW && lv.dot(d) > ALONG * speed) {
                d = level(d + FOLLOW * (lv / speed - d), down).normalized();   // round the tunnel's bends
            }
        } else if (walking(p) && !turning) {
            // The filter ran free while he stood up and set off, or turned: in a tunnel it is as likely to have
            // him going backwards (2026-12-21: 17 m back up the tunnel after a pause of two steps). The device
            // is carried as it was: heading as it did, he goes on; the other way about, he has turned back.
            int side = as_before(yaw);
            if (side != 0) {
                d = level(side * was, down).normalized();
                taken(yaw);
            } else if (speed >= std::max(SLOW, p.speed / 3.0)) {
                d = lv / speed;   // shifted in the hand meanwhile, or never known: as the accelerometer had him set off
                taken(yaw);
            }
        }
        if (known) keep(now, yaw);
    }

    // +1: the device heads as it did when he was last known to go `was`; -1: the other way about; 0: neither, or
    // nothing is remembered.
    int as_before(double yaw) const {
        if (!had) return 0;
        double by = std::fabs(std::remainder(yaw - was_yaw, 2.0 * M_PI));
        return by < SAME ? 1 : by > M_PI - SAME ? -1 : 0;
    }

private:
    std::deque<std::pair<double, double> > yaws;   // (t, heading unwrapped)
    double dropped = -1e18;                        // when the way was last dropped for a turn
    bool had = false, fresh = false;               // the way he went and the heading then: kept, and the next to keep
    V3 was = V3::UnitX(), next = V3::UnitX();
    double was_yaw = 0.0, next_yaw = 0.0, next_t = 0.0;

    // The way found just now, with the heading it was found under.
    void taken(double yaw) {
        known = had = true;
        fresh = false;
        was = d;
        was_yaw = yaw;
    }

    // While he is on foot and his way known: it and the heading are remembered LAG_S to twice that late, so that
    // what is kept when he stands or turns is from before he did.
    void keep(double now, double yaw) {
        if (fresh && (now < next_t || now - next_t >= LAG_S)) {
            if (now >= next_t) {
                was = next;
                was_yaw = next_yaw;
                had = true;
            }
            fresh = false;
        }
        if (!fresh) {
            next = d;
            next_yaw = yaw;
            next_t = now;
            fresh = true;
        }
    }

    // Whether the device is turning now; and having turned far in a short while, the way kept is dropped.
    bool turned(double now, double yaw) {
        if (!yaws.empty()) {
            double last = yaws.back().second;
            yaw = last + std::remainder(yaw - last, 2.0 * M_PI);
            if (now < yaws.back().first) yaws.clear();
        }
        yaws.push_back(std::make_pair(now, yaw));
        while (now - yaws.front().first > TURN_S) yaws.pop_front();
        double lo = yaw, hi = yaw, lo_now = yaw, hi_now = yaw;
        for (size_t i = 0; i < yaws.size(); ++i) {
            lo = std::min(lo, yaws[i].second);
            hi = std::max(hi, yaws[i].second);
            if (now - yaws[i].first <= TURNING_S) {
                lo_now = std::min(lo_now, yaws[i].second);
                hi_now = std::max(hi_now, yaws[i].second);
            }
        }
        if (hi - lo > TURN) {
            known = fresh = false;
            dropped = now;
            std::pair<double, double> kept = yaws.back();
            yaws.clear();
            yaws.push_back(kept);
        }
        return hi_now - lo_now > TURNING || std::fabs(now - dropped) < TURNING_S;
    }
};

// The steps' word as a measurement of the velocity v as the filter has it: rows of h over its three parts, what
// is left over in z, its noise in sigma. NONE: nothing to lay. Way::see first.
inline int measure(const Pace &p, double now, const V3 &v, const V3 &down, const Way &way,
                   Eigen::Matrix3d &h, V3 &z, int &rows, double &sigma) {
    h.setZero();
    z.setZero();
    rows = 0;
    sigma = p.sigma;
    if (std::fabs(now - p.t) > STALE_S || !p.tunnel) return NONE;
    V3 lv = level(v, down);
    double speed = lv.norm();
    if (standing(p)) {
        // No speed either way, level: up and down is the lidar's to say (a lift, a platform).
        V3 up = down.squaredNorm() > 1e-12 ? V3(-down.normalized()) : V3::UnitZ();
        V3 a = up.cross(std::fabs(up.x()) < 0.9 ? V3::UnitX() : V3::UnitY()).normalized();
        V3 b = up.cross(a);
        h.row(0) = a.transpose();
        h.row(1) = b.transpose();
        z << -a.dot(v), -b.dot(v), 0.0;
        rows = 2;
        return STILL;
    }
    if (walking(p)) {
        if (!way.known) return NONE;   // which way he walks is not known: nothing is better than the wrong way
        h.row(0) = way.d.transpose();
        z(0) = p.speed - way.d.dot(v);
        rows = 1;
        return WALK;
    }
    if (p.most <= 0.0 || speed <= p.most) return NONE;
    h.row(0) = (lv / speed).transpose();
    z(0) = p.most - speed;
    rows = 1;
    return MOST;
}

// That measurement laid on the covariance P of an N-state filter: the step dx to take, and P after.
template <int N>
void lay(Eigen::Matrix<double, N, N> &P, const Eigen::Matrix3d &h, const V3 &z, int rows, double sigma,
         Eigen::Matrix<double, N, 1> &dx) {
    Eigen::Matrix<double, N, Eigen::Dynamic> PHT = P.template block<N, 3>(0, VEL) * h.topRows(rows).transpose();
    Eigen::MatrixXd S = h.topRows(rows) * PHT.template block(VEL, 0, 3, rows);
    for (int i = 0; i < rows; ++i) S(i, i) += sigma * sigma;
    Eigen::Matrix<double, N, Eigen::Dynamic> K = PHT * S.inverse();
    dx = K * z.head(rows);
    Eigen::Matrix<double, Eigen::Dynamic, N> HP = h.topRows(rows) * P.template block<3, N>(VEL, 0);
    P -= K * HP;
    P = (0.5 * (P + P.transpose())).eval();
}

// Which way is down is let wander, level, over dt s: upstream has it fixed from the start, and in a map that
// has curled along a tunnel it no longer is where the map has it. Only while the steps hold the velocity:
// it is they that show it.
template <int N>
void loosen(Eigen::Matrix<double, N, N> &P, const V3 &down, double dt) {
    V3 u = down.squaredNorm() > 1e-12 ? V3(down.normalized()) : V3::UnitZ();
    P.template block<3, 3>(GRAV, GRAV) += DOWN_DRIFT * DOWN_DRIFT * dt * (Eigen::Matrix3d::Identity() - u * u.transpose());
}

}  // namespace tunnel_hold

#endif
