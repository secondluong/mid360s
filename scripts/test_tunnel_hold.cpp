// tunnel_hold.hpp on its own: built and run by test_tunnel_hold.py.
#include "tunnel_hold.hpp"

#include <cstdio>
#include <cstdlib>

using namespace tunnel_hold;

#define CHECK(what)                                                     \
    do {                                                                \
        if (!(what)) {                                                  \
            std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #what); \
            std::exit(1);                                               \
        }                                                               \
    } while (0)

static bool near(double a, double b, double by = 1e-9) { return std::fabs(a - b) <= by; }

static const V3 DOWN(0.0, 0.0, -9.81);

static Pace pace(double t, double speed, double sigma, double most, bool tunnel = true) {
    Pace p;
    p.t = t;
    p.speed = speed;
    p.sigma = sigma;
    p.most = most;
    p.tunnel = tunnel;
    return p;
}

static Way going(const V3 &d) {
    Way w;
    w.known = true;
    w.d = d;
    return w;
}

static Eigen::Matrix3d h;
static V3 z;
static int rows;
static double sigma;

static void nothing_is_laid_on_a_word_that_is_old_or_was_never_said_or_out_of_a_tunnel() {
    Way w = going(V3::UnitX());
    CHECK(measure(Pace(), 100.0, V3(1, 0, 0), DOWN, w, h, z, rows, sigma) == NONE);   // nobody on /pointlio/pace
    CHECK(measure(pace(98.9, 0.0, 0.1, 3.0), 100.0, V3(1, 0, 0), DOWN, w, h, z, rows, sigma) == NONE);
    CHECK(measure(pace(99.5, 0.0, 0.1, 3.0), 100.0, V3(1, 0, 0), DOWN, w, h, z, rows, sigma) == STILL);
    CHECK(measure(pace(100.4, 0.0, 0.1, 3.0), 100.0, V3(1, 0, 0), DOWN, w, h, z, rows, sigma) == STILL);   // the clocks differ a little
    CHECK(measure(pace(100.0, 0.0, 0.1, 3.0, false), 100.0, V3(1, 0, 0), DOWN, w, h, z, rows, sigma) == NONE);
    CHECK(measure(pace(100.0, 1.3, 0.3, 3.0, false), 100.0, V3(4, 0, 0), DOWN, w, h, z, rows, sigma) == NONE);
    CHECK(measure(pace(100.0, -1.0, 0.5, 3.0, false), 100.0, V3(9, 0, 0), DOWN, w, h, z, rows, sigma) == NONE);
    CHECK(rows == 0);
}

static void one_standing_has_no_speed_either_way_level() {
    Way w;
    CHECK(measure(pace(10.0, 0.0, 0.1, 3.0), 10.0, V3(0.8, -2.0, 0.5), DOWN, w, h, z, rows, sigma) == STILL);
    CHECK(rows == 2 && near(sigma, 0.1));
    // Two rows, level and square to each other; what they leave over takes the level speed away and no more.
    V3 a = h.row(0), b = h.row(1);
    CHECK(near(a.norm(), 1.0) && near(b.norm(), 1.0) && near(a.dot(b), 0.0) && near(a.z(), 0.0) && near(b.z(), 0.0));
    V3 took = a * z(0) + b * z(1);
    CHECK((took - V3(-0.8, 2.0, 0.0)).norm() < 1e-9);   // the 0.5 m/s upward is left: a lift, a platform
}

static void level_is_by_the_filters_own_down() {
    // The map has curled 20° along x: "down" leans that way, and so does what is level.
    double a = 20.0 * M_PI / 180.0;
    V3 down(9.81 * std::sin(a), 0.0, -9.81 * std::cos(a));
    V3 along(std::cos(a), 0.0, std::sin(a));   // level, as the filter has down
    CHECK(near(along.dot(down), 0.0, 1e-9));
    CHECK((level(1.3 * along, down) - 1.3 * along).norm() < 1e-9);
    CHECK(level(down, down).norm() < 1e-9);
    Way w;
    CHECK(measure(pace(10.0, 0.0, 0.1, 3.0), 10.0, 1.3 * along, down, w, h, z, rows, sigma) == STILL);
    V3 took = V3(h.row(0)) * z(0) + V3(h.row(1)) * z(1);
    CHECK((took + 1.3 * along).norm() < 1e-9);
}

static void one_walking_goes_at_the_steps_speed_the_way_he_was_going() {
    // The filter has him at 4.8 m/s, as it had on the walk recorded; the steps say 1.3.
    Way w = going(V3(-0.6, 0.8, 0.0));
    CHECK(measure(pace(10.0, 1.3, 0.3, 3.0), 10.0, V3(-2.88, 3.84, 0.1), DOWN, w, h, z, rows, sigma) == WALK);
    CHECK(rows == 1 && near(sigma, 0.3));
    CHECK(near(h(0, 0), -0.6) && near(h(0, 1), 0.8) && near(h(0, 2), 0.0));
    CHECK(near(z(0), 1.3 - 4.8));
    // Too slow, stopped or going backwards by the filter: the same way still, which the filter alone would lose.
    CHECK(measure(pace(10.0, 1.3, 0.3, 3.0), 10.0, V3(-0.3, 0.4, 0.0), DOWN, w, h, z, rows, sigma) == WALK);
    CHECK(near(z(0), 0.8));
    CHECK(measure(pace(10.0, 1.3, 0.3, 3.0), 10.0, V3(0.0, 0.0, 0.0), DOWN, w, h, z, rows, sigma) == WALK);
    CHECK(near(z(0), 1.3));
    CHECK(measure(pace(10.0, 1.3, 0.3, 3.0), 10.0, V3(0.6, -0.8, 0.0), DOWN, w, h, z, rows, sigma) == WALK);
    CHECK(near(z(0), 2.3) && near(h(0, 0), -0.6));
}

static void which_way_is_not_guessed() {
    Way w;
    CHECK(measure(pace(10.0, 1.3, 0.3, 3.0), 10.0, V3(1.2, 0.1, 0.0), DOWN, w, h, z, rows, sigma) == NONE);
    CHECK(rows == 0);
}

static void steps_that_say_nothing_still_say_he_is_on_foot() {
    Way w = going(V3::UnitX());
    CHECK(measure(pace(10.0, -1.0, 0.5, 3.0), 10.0, V3(2.0, 1.0, 0.0), DOWN, w, h, z, rows, sigma) == NONE);
    CHECK(measure(pace(10.0, -1.0, 0.5, 3.0), 10.0, V3(0.0, -6.0, 0.4), DOWN, w, h, z, rows, sigma) == MOST);
    CHECK(rows == 1 && near(h(0, 1), -1.0) && near(h(0, 2), 0.0) && near(z(0), -3.0) && near(sigma, 0.5));
    CHECK(measure(pace(10.0, -1.0, 0.5, 0.75), 10.0, V3(1.0, 0.0, 0.0), DOWN, w, h, z, rows, sigma) == MOST);   // one step in two seconds
    CHECK(near(z(0), -0.25));
    CHECK(measure(pace(10.0, -1.0, 0.5, 0.0), 10.0, V3(0.0, -6.0, 0.0), DOWN, w, h, z, rows, sigma) == NONE);
}

// The way he goes, scan by scan: `secs` of the same.
static double see(Way &w, double t, double secs, const Pace &said, const V3 &v, double yaw) {
    for (int i = 0; i < (int)std::lround(secs * 10.0); ++i) {
        t += 0.1;
        Pace p = said;
        p.t = t;
        w.see(p, t, v, DOWN, yaw);
    }
    return t;
}

static void out_of_a_tunnel_he_goes_the_way_the_lidar_has_him_going() {
    Way w;
    double t = see(w, 0.0, 1.0, pace(0, 1.3, 0.3, 3.0, false), V3(0.1, 0.1, 0.0), 0.0);
    CHECK(!w.known);   // all but standing: no way to speak of
    t = see(w, t, 0.1, pace(0, 1.3, 0.3, 3.0, false), V3(0.0, 1.3, 0.2), 0.0);
    CHECK(w.known && (w.d - V3::UnitY()).norm() < 1e-9);
    t = see(w, t, 0.1, pace(0, -1.0, 0.5, 3.0, false), V3(-1.0, 0.0, 0.0), 0.0);   // round a corner at once
    CHECK(w.known && (w.d + V3::UnitX()).norm() < 1e-9);
}

static void in_the_tunnel_that_way_is_kept_whatever_the_filter_makes_of_it() {
    Way w;
    double t = see(w, 0.0, 1.0, pace(0, 1.3, 0.3, 3.0, false), V3(1.3, 0.0, 0.0), 0.0);
    // Into the tunnel, and the filter's speed falls away, stops and turns back under him: as recorded.
    t = see(w, t, 2.0, pace(0, 1.3, 0.3, 3.0), V3(0.2, 0.0, 0.0), 0.0);
    t = see(w, t, 2.0, pace(0, 1.3, 0.3, 3.0), V3(0.0, 0.0, 0.0), 0.0);
    t = see(w, t, 2.0, pace(0, 1.3, 0.3, 3.0), V3(-2.5, 0.0, 0.0), 0.0);
    CHECK(w.known && (w.d - V3::UnitX()).norm() < 1e-9);
    // Through steps that say nothing for a while, too.
    t = see(w, t, 3.0, pace(0, -1.0, 0.5, 3.0), V3(-2.5, 0.0, 0.0), 0.0);
    CHECK(w.known && (w.d - V3::UnitX()).norm() < 1e-9);
}

static void it_follows_the_tunnel_round_its_bends() {
    Way w = going(V3::UnitX());
    double t = 0.0, a = 0.0;
    for (int i = 0; i < 300; ++i) {   // 100° to the left in 30 s, the device turning with him
        a = (i + 1) * (100.0 / 300.0) * M_PI / 180.0;
        t = see(w, t, 0.1, pace(0, 1.3, 0.3, 3.0), 1.3 * V3(std::cos(a), std::sin(a), 0.0), a);
    }
    CHECK(w.known);
    CHECK(std::acos(w.d.dot(V3(std::cos(a), std::sin(a), 0.0))) < 3.0 * M_PI / 180.0);
    CHECK(near(w.d.norm(), 1.0) && near(w.d.z(), 0.0));
}

// Walked along x for ten seconds in the tunnel, the device heading `yaw`, then stood for `stood` s.
static double walked_and_stood(Way &w, double yaw, double stood = 5.0) {
    double t = see(w, 0.0, 10.0, pace(0, 1.3, 0.3, 3.0), V3(1.3, 0.0, 0.0), yaw);
    CHECK(w.known && (w.d - V3::UnitX()).norm() < 1e-9);
    t = see(w, t, stood, pace(0, 0.0, 0.1, 3.0), V3(0.0, 0.0, 0.0), yaw);
    CHECK(!w.known);
    return t;
}

static void after_standing_he_goes_on_as_he_went_if_the_device_heads_as_it_did() {
    // 2026-12-21: a pause of two steps, and the filter, let run, had him going back up the tunnel: 17 m of it.
    Way w = going(V3::UnitX());
    double t = walked_and_stood(w, 2.2);
    t = see(w, t, 2.4, pace(0, -1.0, 0.5, 1.2), V3(-0.6, 0.1, 0.0), 2.3);    // his first steps say nothing yet
    CHECK(!w.known);
    t = see(w, t, 0.1, pace(0, 1.3, 0.3, 3.0), V3(-0.6, 0.1, 0.0), 2.5);
    CHECK(w.known && (w.d - V3::UnitX()).norm() < 1e-9);
    CHECK(measure(pace(t, 1.3, 0.3, 3.0), t, V3(-0.6, 0.1, 0.0), DOWN, w, h, z, rows, sigma) == WALK && near(z(0), 1.9));
    // He looked about him while he stood, and the device swings as he sets off: as it was in the end.
    Way u = going(V3::UnitX());
    t = walked_and_stood(u, 2.2);
    for (int i = 0; i < 80; ++i) t = see(u, t, 0.1, pace(0, 0.0, 0.1, 3.0), V3(0.0, 0.0, 0.0), 2.2 + 2.5 * std::sin(i * M_PI / 80.0));
    t = see(u, t, 2.5, pace(0, 1.3, 0.3, 3.0), V3(-0.9, 0.0, 0.0), 1.5);
    CHECK(u.known && (u.d - V3::UnitX()).norm() < 1e-9);
}

static void after_standing_he_goes_back_if_the_device_heads_the_other_way_about() {
    Way w = going(V3::UnitX());
    double t = walked_and_stood(w, 2.2);
    t = see(w, t, 3.0, pace(0, 0.0, 0.1, 3.0), V3(0.0, 0.0, 0.0), 2.2 + 2.7);
    t = see(w, t, 0.1, pace(0, 1.3, 0.3, 3.0), V3(0.5, 0.0, 0.0), std::remainder(2.2 + 2.7, 2.0 * M_PI));   // the filter the wrong way again
    CHECK(w.known && (w.d + V3::UnitX()).norm() < 1e-9);
    // He stops and turns at once, before his steps are missed: what is remembered is from before he did.
    Way u = going(V3::UnitX());
    t = see(u, 0.0, 10.0, pace(0, 1.3, 0.3, 3.0), V3(1.3, 0.0, 0.0), -3.0);
    for (int i = 0; i < 12; ++i) t = see(u, t, 0.1, pace(0, 1.3, 0.3, 3.0), V3(0.5, 0.0, 0.0), std::remainder(-3.0 - (i + 1) * 0.14, 2.0 * M_PI));
    t = see(u, t, 0.8, pace(0, 1.3, 0.3, 3.0), V3(0.2, 0.0, 0.0), std::remainder(-3.0 - 1.68, 2.0 * M_PI));   // 96° so far: not dropped
    CHECK(u.known);
    t = see(u, t, 4.0, pace(0, 0.0, 0.1, 3.0), V3(0.0, 0.0, 0.0), std::remainder(-3.0 - 3.0, 2.0 * M_PI));
    t = see(u, t, 2.0, pace(0, 1.3, 0.3, 3.0), V3(0.9, 0.0, 0.0), std::remainder(-3.0 - 3.0, 2.0 * M_PI));
    CHECK(u.known && (u.d + V3::UnitX()).norm() < 1e-9);
}

static void after_standing_it_is_found_by_how_he_sets_off_when_the_heading_does_not_say() {
    // The device shifted a quarter turn in the hand, as it was twice on the walk recorded.
    Way u = going(V3::UnitX());
    double t = walked_and_stood(u, 2.2);
    t = see(u, t, 2.0, pace(0, 1.3, 0.3, 3.0), V3(-0.3, 0.0, 0.0), 2.2 + 1.6);
    CHECK(!u.known && u.as_before(2.2 + 1.6) == 0 && u.as_before(2.2 + 1.0) == 1 && u.as_before(2.2 - 2.2) == -1);
    t = see(u, t, 0.1, pace(0, 1.3, 0.3, 3.0), V3(-0.9, 0.0, 0.0), 2.2 + 1.6);
    CHECK(u.known && (u.d + V3::UnitX()).norm() < 1e-9);
    // Nothing remembered: a way that was never seen to be gone.
    Way w = going(V3::UnitX());
    t = see(w, 0.0, 0.5, pace(0, 0.0, 0.1, 3.0), V3(0.0, 0.0, 0.0), 0.0);
    CHECK(!w.known && w.as_before(0.0) == 0);
    // His first steps say nothing yet; then a walk, the filter still slow: not yet.
    t = see(w, t, 2.0, pace(0, -1.0, 0.5, 1.2), V3(-0.5, 0.0, 0.0), 0.0);
    CHECK(!w.known);
    t = see(w, t, 0.3, pace(0, 1.3, 0.3, 3.0), V3(-0.35, 0.0, 0.0), 0.0);
    CHECK(!w.known);   // under a third of the steps' speed
    t = see(w, t, 0.1, pace(0, 1.3, 0.3, 3.0), V3(-0.9, 0.0, 0.0), 0.0);
    CHECK(w.known && (w.d + V3::UnitX()).norm() < 1e-9);   // back the way he came
}

static void turned_about_while_walking_it_is_dropped_and_found_anew() {
    Way w = going(V3::UnitX());
    double t = see(w, 0.0, 6.0, pace(0, 1.3, 0.3, 3.0), V3(1.3, 0.0, 0.0), 0.3);
    CHECK(w.known);
    // The device swings as he walks, and is shifted in the hand: no turning about.
    for (int i = 0; i < 60; ++i) t = see(w, t, 0.1, pace(0, 1.3, 0.3, 3.0), V3(1.3, 0.0, 0.0), 0.3 + 0.3 * std::sin(i * 0.6));
    t = see(w, t, 6.0, pace(0, 1.3, 0.3, 3.0), V3(1.3, 0.0, 0.0), 1.5);
    CHECK(w.known && (w.d - V3::UnitX()).norm() < 1e-9);
    // He turns about in three seconds, across ±180°, the filter slowing and coming back the other way.
    for (int i = 0; i < 30; ++i) {
        double yaw = std::remainder(1.5 + (i + 1) * M_PI / 30.0, 2.0 * M_PI);
        t = see(w, t, 0.1, pace(0, 1.3, 0.3, 3.0), V3(1.3 - (i + 1) * 2.6 / 30.0, 0.0, 0.0), yaw);
        if (i == 29) CHECK(!w.known);   // dropped on the way round, and not taken up while he still turns
    }
    t = see(w, t, 2.0, pace(0, 1.3, 0.3, 3.0), V3(-1.2, 0.0, 0.0), std::remainder(1.5 + M_PI, 2.0 * M_PI));
    CHECK(w.known && (w.d + V3::UnitX()).norm() < 1e-9);
}

static void one_started_in_the_tunnel_is_told_which_way() {
    // It has him standing, the steps have him walking, and nothing it sees says which way.
    Way w;
    double t = see(w, 0.0, 1.0, pace(0, 1.3, 0.3, 3.0), V3(0.05, -0.02, 0.0), 0.0);
    CHECK(!w.known);
    Pace told = pace(0, 1.3, 0.3, 3.0);
    told.hint = 2.0;
    t = see(w, t, 0.1, told, V3(0.05, -0.02, 0.0), 0.0);
    CHECK(w.known && (w.d - V3(std::cos(2.0), std::sin(2.0), 0.0)).norm() < 1e-9);
    CHECK(measure(told, told.t, V3(0.05, -0.02, 0.0), DOWN, w, h, z, rows, sigma) == WALK);
    CHECK(z(0) > 1.25);
    // Told still while the filter has been pulled the other way; and kept once it is no longer told.
    t = see(w, t, 1.0, told, V3(0.4, -0.9, 0.0), 0.0);
    CHECK((w.d - V3(std::cos(2.0), std::sin(2.0), 0.0)).norm() < 1e-9);
    t = see(w, t, 1.0, pace(0, 1.3, 0.3, 3.0), V3(0.4, -0.9, 0.0), 0.0);
    CHECK(w.known && (w.d - V3(std::cos(2.0), std::sin(2.0), 0.0)).norm() < 1e-9);
    // Not one who stands: he may set off either way.
    told.speed = 0.0;
    t = see(w, t, 0.1, told, V3(0.0, 0.0, 0.0), 0.0);
    CHECK(!w.known);
}

static void nothing_is_kept_when_nobody_speaks() {
    Way w = going(V3::UnitX());
    w.see(pace(1.0, 1.3, 0.3, 3.0), 5.0, V3(1.3, 0.0, 0.0), DOWN, 0.0);
    CHECK(!w.known);
    double t = see(w, 10.0, 10.0, pace(0, 1.3, 0.3, 3.0, false), V3(1.3, 0.0, 0.0), 0.4);
    CHECK(w.known && w.as_before(0.4) == 1);
    w.see(pace(t, 1.3, 0.3, 3.0), t + 3.0, V3(1.3, 0.0, 0.0), DOWN, 0.4);
    CHECK(!w.known && w.as_before(0.4) == 0);
}

// A covariance such as the filter's: every state tied to every other.
static Eigen::Matrix<double, 30, 30> some_covariance() {
    std::srand(7);
    Eigen::Matrix<double, 30, 30> a = Eigen::Matrix<double, 30, 30>::Random();
    return a * a.transpose() + 0.1 * Eigen::Matrix<double, 30, 30>::Identity();
}

static void it_is_a_kalman_update_of_the_velocity() {
    const Eigen::Matrix<double, 30, 30> P0 = some_covariance();
    for (int which = 0; which < 2; ++which) {
        Way w = going(V3(0.6, 0.8, 0.0));
        if (which == 0) CHECK(measure(pace(1.0, 0.0, 0.1, 3.0), 1.0, V3(0.7, -0.4, 0.2), DOWN, w, h, z, rows, sigma) == STILL);
        else CHECK(measure(pace(1.0, 1.3, 0.3, 3.0), 1.0, V3(1.5, 2.0, 0.1), DOWN, w, h, z, rows, sigma) == WALK);
        // Written out in full: H over all 30 states.
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(rows, 30);
        H.block(0, VEL, rows, 3) = h.topRows(rows);
        Eigen::MatrixXd S = H * P0 * H.transpose() + sigma * sigma * Eigen::MatrixXd::Identity(rows, rows);
        Eigen::MatrixXd K = P0 * H.transpose() * S.inverse();
        Eigen::MatrixXd want_dx = K * z.head(rows);
        Eigen::MatrixXd want_P = P0 - K * H * P0;

        Eigen::Matrix<double, 30, 30> P = P0;
        Eigen::Matrix<double, 30, 1> dx;
        lay<30>(P, h, z, rows, sigma, dx);
        CHECK((dx - want_dx).norm() < 1e-9);
        CHECK((P - want_P).norm() < 1e-9);
        CHECK((P - P.transpose()).norm() < 1e-12);
        // Nothing is known less after, and the velocity better.
        for (int i = 0; i < 30; ++i) CHECK(P(i, i) <= P0(i, i) + 1e-12 && P(i, i) > 0.0);
        CHECK(P(VEL, VEL) < P0(VEL, VEL) && P(VEL + 1, VEL + 1) < P0(VEL + 1, VEL + 1));
    }
}

static void a_slide_is_taken_back_out_of_the_position_too() {
    // One way along the tunnel: the position (0) and the velocity (VEL) have run off together, as they do
    // where nothing holds them; the rest is well known.
    Eigen::Matrix<double, 30, 30> P = 1e-4 * Eigen::Matrix<double, 30, 30>::Identity();
    P(0, 0) = 25.0;
    P(VEL, VEL) = 4.0;
    P(0, VEL) = P(VEL, 0) = 9.0;   // 0.9 of one is the other
    Way w;
    CHECK(measure(pace(1.0, 0.0, 0.1, 3.0), 1.0, V3(2.0, 0.0, 0.0), DOWN, w, h, z, rows, sigma) == STILL);   // he stands; it has 2 m/s
    Eigen::Matrix<double, 30, 1> dx;
    lay<30>(P, h, z, rows, sigma, dx);
    CHECK(dx(VEL) < -1.99 && dx(VEL) > -2.0);   // the speed all but gone,
    CHECK(near(dx(0), 2.25 * dx(VEL), 1e-9));    // and 9/4 m of position with each m/s of it
    CHECK(P(VEL, VEL) < 0.011);
    CHECK(P(0, 0) < 25.0 - 0.99 * 81.0 / 4.0);   // the position known better by what the speed told
    CHECK(std::fabs(dx(1)) < 1e-9 && std::fabs(dx(VEL + 1)) < 1e-6);   // across the tunnel nothing moved
}

static void down_is_let_wander_level_and_no_other_way() {
    Eigen::Matrix<double, 30, 30> P = 1e-4 * Eigen::Matrix<double, 30, 30>::Identity();
    loosen<30>(P, DOWN, 0.1);
    double more = DOWN_DRIFT * DOWN_DRIFT * 0.1;
    CHECK(near(P(GRAV, GRAV), 1e-4 + more, 1e-15) && near(P(GRAV + 1, GRAV + 1), 1e-4 + more, 1e-15));
    CHECK(near(P(GRAV + 2, GRAV + 2), 1e-4, 1e-15));   // its length is known
    Eigen::Matrix<double, 30, 30> rest = P;
    rest.block<3, 3>(GRAV, GRAV).setZero();
    CHECK(near(rest.sum(), 27e-4, 1e-12));
    // Three degrees a minute, as the map curled on the walk recorded, is within what a minute of it allows.
    CHECK(std::sqrt(DOWN_DRIFT * DOWN_DRIFT * 60.0) > 9.81 * std::sin(3.0 * M_PI / 180.0) / 4.0);
}

int main() {
    nothing_is_laid_on_a_word_that_is_old_or_was_never_said_or_out_of_a_tunnel();
    one_standing_has_no_speed_either_way_level();
    level_is_by_the_filters_own_down();
    one_walking_goes_at_the_steps_speed_the_way_he_was_going();
    which_way_is_not_guessed();
    steps_that_say_nothing_still_say_he_is_on_foot();
    out_of_a_tunnel_he_goes_the_way_the_lidar_has_him_going();
    in_the_tunnel_that_way_is_kept_whatever_the_filter_makes_of_it();
    it_follows_the_tunnel_round_its_bends();
    after_standing_he_goes_on_as_he_went_if_the_device_heads_as_it_did();
    after_standing_he_goes_back_if_the_device_heads_the_other_way_about();
    after_standing_it_is_found_by_how_he_sets_off_when_the_heading_does_not_say();
    turned_about_while_walking_it_is_dropped_and_found_anew();
    one_started_in_the_tunnel_is_told_which_way();
    nothing_is_kept_when_nobody_speaks();
    it_is_a_kalman_update_of_the_velocity();
    a_slide_is_taken_back_out_of_the_position_too();
    down_is_let_wander_level_and_no_other_way();
    std::printf("ok\n");
    return 0;
}
