// pca9685_reach_test.cpp
//
// Small safety-first test: press SPACE and the arm slowly reaches down a little,
// pauses, then slowly returns to its starting pose. Only ONE arm is driven at a
// time: press 1 or 2 (while idle) to choose which. The other arm's channels are
// never written until you select it.
//
// Build:  g++ -O2 -std=c++17 pca9685_reach_test.cpp -o pca9685_reach_test
// Run:    ./pca9685_reach_test
//
// Controls:
//   1 / 2          : select Arm 1 / Arm 2 (only when idle; an arm moves to its
//                    start pose the first time it is selected)
//   SPACE or Enter : start one reach-down-and-return cycle
//   any key DURING the motion : stop reaching and slowly return to the start
//   x / Ctrl+C (when idle) : quit (servos keep holding the start pose)
//
// Safety features:
//   * very slow, smoothly eased motion (SPEED_DEG_PER_S)
//   * small total travel, and deltas above MAX_DELTA_DEG are refused at startup
//   * every target is clamped to the joint's usable range
//   * any key press aborts the reach and returns to start
//   * only the selected arm's channels are written
//   * both arms' motions are checked against their limits before any hardware moves
//
// Starting pose: like arm_teleop, the program commands every joint of the arm
// to 0 rad at startup (one at a time, 100 ms apart), so the arm moves there
// immediately. Make sure the arm is supported and clear before running.

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <linux/i2c-dev.h>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>

// ----------------------------- Configuration -------------------------------

// I2C
static const char*   I2C_DEVICE   = "/dev/i2c-1";
static const uint8_t PCA9685_ADDR = 0x40;

// PCA9685
static const double PWM_FREQ_HZ = 50.0;
static const double OSC_HZ      = 25000000.0;

// Which arm is selected when the program starts: 0 = Arm 1 (channels 0-5),
// 1 = Arm 2 (channels 8-13). Press 1 or 2 at any idle moment to switch.
static const size_t ACTIVE_ARM = 0;

// ---- The reach motion ------------------------------------------------------
// How far each joint moves on the way DOWN, in degrees, in the same order as
// the arm's joint list: Joint_1, Joint_2, Joint_3, Joint_4, Joint_6, Gripper.
// Positive means the same direction as the teleop's "up" key for that joint
// (w for Joint_2, e for Joint_3, r for Joint_4, ...). All joints start and
// finish together; the one with the largest move sets the duration.
//
// IMPORTANT: I could not check which direction is "down" on your arm. Before
// the first run, use the teleop to see which key lowers each joint. If that is
// the negative key (s, d or f), make that joint's number NEGATIVE.
static const std::vector<double> DEFAULT_REACH_DEG = {
    0.0,    // Joint_1
   20.0,    // Joint_2  (shoulder)
   15.0,    // Joint_3  (elbow)
   15.0,    // Joint_4
    0.0,    // Joint_6
    0.0,    // Gripper
};

// Scales every move at once. Use 0.5 for a half-size first test, 1.0 for full.
static const double MOTION_SCALE = 1.0;

static const double SPEED_DEG_PER_S = 5.0;    // average speed of the largest-moving joint
static const double HOLD_SECONDS    = 1.0;    // pause at the bottom
static const double MAX_DELTA_DEG   = 20.0;   // refuse to run if any joint moves more than this
static const int    TICK_US         = 20000;  // 20 ms = one PWM frame

// Pulse width change per radian of joint motion (same scale as the teleop).
static const double US_PER_RAD = 900.0 / 1.57;

struct JointConfig {
    const char* name;
    const char* label;
    int    channel;           // channel within the arm; the arm adds its base
    double min_rad;
    double max_rad;
    double sign;
    double center_us;
    double pulse_min_us;
    double pulse_max_us;
};

struct ArmConfig {
    const char* name;
    const char* label;
    int channel_base;
    std::vector<JointConfig> joints;
    std::vector<double> reach_deg;   // this arm's reach motion (see DEFAULT_REACH_DEG)
};

// Calibration copied from pca9685_dual_arm_teleop.cpp. Each arm has its own
// reach_deg, so if one arm needs different amounts or directions, change it here.
static const std::vector<ArmConfig> ARMS = {
    {"Arm 1", "A1", 0, {
        // name       label  ch   min     max    sign  center  pmin    pmax
        {"Joint_1",   "J1",   0, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Joint_2",   "J2",   1, -1.57,  1.57,   1.0, 1260.0, 600.0, 2400.0},
        {"Joint_3",   "J3",   2, -2.20,  2.27,   1.0, 1500.0, 600.0, 2400.0},
        {"Joint_4",   "J4",   3, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Joint_6",   "J6",   4, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Gripper",   "G",    5,  0.00,  1.57,   1.0, 1500.0, 1500.0, 2400.0},
    }, DEFAULT_REACH_DEG},
    {"Arm 2", "A2", 8, {
        {"Joint_1",   "J1",   0, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Joint_2",   "J2",   1, -1.57,  1.57,   -1.0, 1408.0, 600.0, 2400.0},
        {"Joint_3",   "J3",   2, -1.57,  1.57,   1.0, 1488.0, 600.0, 2400.0},
        {"Joint_4",   "J4",   3, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Joint_6",   "J6",   4, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Gripper",   "G",    5,  0.00,  1.57,   1.0, 1500.0, 1500.0, 2400.0},
    }, DEFAULT_REACH_DEG},
};

// ----------------------------- PCA9685 driver ------------------------------

namespace reg {
constexpr uint8_t MODE1     = 0x00;
constexpr uint8_t MODE2     = 0x01;
constexpr uint8_t LED0_ON_L = 0x06;
constexpr uint8_t PRESCALE  = 0xFE;
}  // namespace reg

class PCA9685 {
public:
    ~PCA9685() { if (fd_ >= 0) close(fd_); }

    bool open_bus(const char* dev, uint8_t addr) {
        fd_ = open(dev, O_RDWR);
        if (fd_ < 0) {
            std::fprintf(stderr, "Cannot open %s: %s\n", dev, std::strerror(errno));
            return false;
        }
        if (ioctl(fd_, I2C_SLAVE, addr) < 0) {
            std::fprintf(stderr, "Cannot select I2C address 0x%02X: %s\n",
                         addr, std::strerror(errno));
            return false;
        }
        return true;
    }

    bool init(double freq_hz) {
        if (!write_reg(reg::MODE2, 0x04)) return false;   // totem-pole outputs
        if (!write_reg(reg::MODE1, 0x00)) return false;
        usleep(5000);
        if (!set_frequency(freq_hz)) return false;
        for (int ch = 0; ch < 16; ++ch)
            if (!set_raw(ch, 0, 0)) return false;
        return true;
    }

    bool set_frequency(double freq_hz) {
        double prescale_f = OSC_HZ / (4096.0 * freq_hz) - 1.0;
        uint8_t prescale = static_cast<uint8_t>(std::floor(prescale_f + 0.5));

        uint8_t old_mode;
        if (!read_reg(reg::MODE1, old_mode)) return false;
        uint8_t sleep_mode = (old_mode & 0x7F) | 0x10;    // clear RESTART, set SLEEP
        if (!write_reg(reg::MODE1, sleep_mode)) return false;
        if (!write_reg(reg::PRESCALE, prescale)) return false;
        if (!write_reg(reg::MODE1, old_mode & ~0x10)) return false;
        usleep(5000);
        return write_reg(reg::MODE1, (old_mode & ~0x10) | 0xA0);  // RESTART + auto-increment
    }

    bool set_raw(int channel, uint16_t on, uint16_t off) {
        uint8_t base = reg::LED0_ON_L + 4 * channel;
        return write_reg(base,     on & 0xFF) &&
               write_reg(base + 1, on >> 8) &&
               write_reg(base + 2, off & 0xFF) &&
               write_reg(base + 3, off >> 8);
    }

    bool set_pulse_us(int channel, double pulse_us, double freq_hz) {
        double period_us = 1e6 / freq_hz;
        int ticks = static_cast<int>(std::floor(pulse_us / period_us * 4096.0 + 0.5));
        ticks = std::min(std::max(ticks, 0), 4095);
        return set_raw(channel, 0, static_cast<uint16_t>(ticks));
    }

private:
    bool write_reg(uint8_t r, uint8_t value) {
        uint8_t buf[2] = {r, value};
        if (write(fd_, buf, 2) != 2) {
            std::fprintf(stderr, "\nI2C write failed (reg 0x%02X): %s\n", r, std::strerror(errno));
            return false;
        }
        return true;
    }

    bool read_reg(uint8_t r, uint8_t& value) {
        if (write(fd_, &r, 1) != 1 || read(fd_, &value, 1) != 1) {
            std::fprintf(stderr, "\nI2C read failed (reg 0x%02X): %s\n", r, std::strerror(errno));
            return false;
        }
        return true;
    }

    int fd_ = -1;
};

// ------------------------------ Joint mapping ------------------------------

static double angle_to_pulse_us(const JointConfig& j, double rad) {
    return j.center_us + j.sign * rad * US_PER_RAD;
}

struct Range { double lo, hi; };

// Usable angle range: URDF limits narrowed by the allowed pulse range.
static Range effective_range(const JointConfig& j) {
    double a = (j.pulse_min_us - j.center_us) / (j.sign * US_PER_RAD);
    double b = (j.pulse_max_us - j.center_us) / (j.sign * US_PER_RAD);
    return {std::max(j.min_rad, std::min(a, b)), std::min(j.max_rad, std::max(a, b))};
}

static bool command_joint(PCA9685& pca, const ArmConfig& arm, size_t i, double rad) {
    const JointConfig& j = arm.joints[i];
    return pca.set_pulse_us(arm.channel_base + j.channel,
                            angle_to_pulse_us(j, rad), PWM_FREQ_HZ);
}

// --------------------------------- Terminal --------------------------------

static termios g_saved_term;
static bool    g_term_saved = false;

static void restore_terminal() {
    if (g_term_saved) tcsetattr(STDIN_FILENO, TCSADRAIN, &g_saved_term);
}

static bool enter_raw_mode() {
    if (tcgetattr(STDIN_FILENO, &g_saved_term) != 0) return false;
    g_term_saved = true;
    termios raw = g_saved_term;
    raw.c_lflag &= ~(ICANON | ECHO | ISIG);   // ISIG off: Ctrl+C arrives as '\x03'
    raw.c_cc[VMIN]  = 1;
    raw.c_cc[VTIME] = 0;
    return tcsetattr(STDIN_FILENO, TCSADRAIN, &raw) == 0;
}

// True if any key was pressed. Consumes everything waiting on stdin.
static bool key_pressed() {
    bool any = false;
    while (true) {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(STDIN_FILENO, &fds);
        timeval tv{0, 0};
        if (select(STDIN_FILENO + 1, &fds, nullptr, nullptr, &tv) <= 0) break;
        char c;
        if (read(STDIN_FILENO, &c, 1) != 1) break;
        any = true;
    }
    return any;
}

// ---------------------------------- Motion ---------------------------------

// Smooth start and stop: 0 -> 1 with zero speed at both ends.
static double ease(double t) {
    t = std::min(std::max(t, 0.0), 1.0);
    return 0.5 * (1.0 - std::cos(M_PI * t));
}

struct Plan {
    std::vector<double> start_rad;    // angle of each joint at the start pose
    std::vector<double> delta_rad;    // movement of each joint at the bottom
    double duration_s;                // time for one leg (down or up)
};

// Set every moving joint to the pose at progress t (0 = start, 1 = bottom).
static bool apply_pose(PCA9685& pca, const ArmConfig& arm, const std::vector<Range>& ranges,
                       const Plan& plan, double t, std::vector<double>& angles) {
    double e = ease(t);
    for (size_t i = 0; i < arm.joints.size(); ++i) {
        if (plan.delta_rad[i] == 0.0) continue;
        double a = plan.start_rad[i] + plan.delta_rad[i] * e;
        a = std::min(std::max(a, ranges[i].lo), ranges[i].hi);
        angles[i] = a;
        if (!command_joint(pca, arm, i, a)) return false;
    }
    return true;
}

static void print_progress(const ArmConfig& arm, const Plan& plan,
                           const std::vector<double>& angles, const char* phase, double t) {
    std::printf("\r%-18s", phase);
    for (size_t i = 0; i < arm.joints.size(); ++i)
        if (plan.delta_rad[i] != 0.0)
            std::printf("%s:%+6.1f deg  ", arm.joints[i].label, angles[i] * 180.0 / M_PI);
    std::printf("(%3.0f%% down)   ", t * 100.0);
    std::fflush(stdout);
}

// One full cycle: slowly down, hold, slowly back. Any key press aborts the
// reach and starts the return immediately from wherever the arm is.
static bool run_cycle(PCA9685& pca, const ArmConfig& arm, const std::vector<Range>& ranges,
                      const Plan& plan, std::vector<double>& angles) {
    using clock = std::chrono::steady_clock;

    double t = 0.0;              // progress: 0 = start pose, 1 = bottom
    bool going_down = true;
    bool aborted = false;
    double hold_left = 0.0;
    auto last = clock::now();

    while (true) {
        usleep(TICK_US);
        auto now = clock::now();
        double dt = std::chrono::duration<double>(now - last).count();
        last = now;

        if (!aborted && key_pressed()) {
            aborted = true;
            going_down = false;
            hold_left = 0.0;
        }

        const char* phase;
        if (going_down) {
            phase = "Reaching down...";
            t += dt / plan.duration_s;
            if (t >= 1.0) {
                t = 1.0;
                going_down = false;
                hold_left = HOLD_SECONDS;
            }
        } else if (hold_left > 0.0) {
            phase = "Holding...";
            hold_left -= dt;
        } else {
            phase = aborted ? "ABORT: returning..." : "Returning...";
            t -= dt / plan.duration_s;
            if (t <= 0.0) t = 0.0;
        }

        if (!apply_pose(pca, arm, ranges, plan, t, angles)) return false;
        print_progress(arm, plan, angles, phase, t);

        if (!going_down && hold_left <= 0.0 && t <= 0.0) break;
    }
    print_progress(arm, plan, angles, aborted ? "Aborted, home." : "Done, home.", 0.0);
    return true;
}

// ----------------------------------- Main ----------------------------------

// Check one arm's motion against its limits and fill in its plan. Prints the
// reason and returns false if the motion is not allowed.
static bool build_plan(const ArmConfig& arm, const std::vector<Range>& ranges, Plan& plan) {
    const size_t n = arm.joints.size();
    if (arm.reach_deg.size() != n) {
        std::fprintf(stderr, "%s: reach_deg must have %zu entries (one per joint).\n", arm.name, n);
        return false;
    }
    plan.start_rad.assign(n, 0.0);   // start pose = 0 rad on every joint
    plan.delta_rad.assign(n, 0.0);
    double max_delta_deg = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = arm.reach_deg[i] * MOTION_SCALE;
        if (std::fabs(d) > MAX_DELTA_DEG + 1e-9) {
            std::fprintf(stderr, "%s: refusing to run: %s moves %.1f deg (limit is %.1f deg).\n",
                         arm.name, arm.joints[i].name, std::fabs(d), MAX_DELTA_DEG);
            return false;
        }
        double target = plan.start_rad[i] + d * M_PI / 180.0;
        if (target < ranges[i].lo - 1e-9 || target > ranges[i].hi + 1e-9) {
            std::fprintf(stderr,
                "%s: refusing to run: %s target %+.1f deg is outside its usable range "
                "(%+.1f to %+.1f deg).\n", arm.name, arm.joints[i].name, d,
                ranges[i].lo * 180.0 / M_PI, ranges[i].hi * 180.0 / M_PI);
            return false;
        }
        plan.delta_rad[i] = d * M_PI / 180.0;
        max_delta_deg = std::max(max_delta_deg, std::fabs(d));
    }
    if (max_delta_deg <= 0.0) {
        std::fprintf(stderr, "%s: reach_deg is all zeros: nothing to do.\n", arm.name);
        return false;
    }
    plan.duration_s = max_delta_deg / SPEED_DEG_PER_S;
    return true;
}

static void print_arm_info(const ArmConfig& arm, const Plan& plan) {
    std::printf("%s selected (channels %d-%d)\n", arm.name, arm.channel_base,
                arm.channel_base + 5);
    std::printf("  Motion:");
    for (size_t i = 0; i < arm.joints.size(); ++i)
        if (plan.delta_rad[i] != 0.0)
            std::printf("  %s %+.1f deg", arm.joints[i].name, plan.delta_rad[i] * 180.0 / M_PI);
    std::printf("\n  Speed: largest joint about %.1f deg/s: %.1f s down, %.1f s hold, %.1f s back.\n",
                SPEED_DEG_PER_S, plan.duration_s, HOLD_SECONDS, plan.duration_s);
}

// Move every joint of an arm to 0 rad, one at a time, 100 ms apart.
static bool zero_arm(PCA9685& pca, const ArmConfig& arm, std::vector<double>& angles) {
    for (size_t i = 0; i < arm.joints.size(); ++i) {
        angles[i] = 0.0;
        if (!command_joint(pca, arm, i, 0.0)) return false;
        usleep(100000);
    }
    return true;
}

int main() {
    if (!isatty(STDIN_FILENO)) {
        std::fprintf(stderr, "pca9685_reach_test requires an interactive terminal.\n");
        return 1;
    }
    if (ACTIVE_ARM >= ARMS.size()) {
        std::fprintf(stderr, "ACTIVE_ARM is out of range.\n");
        return 1;
    }

    // Validate every arm's motion before touching any hardware.
    std::vector<std::vector<Range>> ranges(ARMS.size());
    std::vector<Plan> plans(ARMS.size());
    std::vector<std::vector<double>> angles(ARMS.size());
    std::vector<bool> started(ARMS.size(), false);
    for (size_t a = 0; a < ARMS.size(); ++a) {
        for (const JointConfig& j : ARMS[a].joints) ranges[a].push_back(effective_range(j));
        if (!build_plan(ARMS[a], ranges[a], plans[a])) return 1;
        angles[a].assign(ARMS[a].joints.size(), 0.0);
    }

    PCA9685 pca;
    if (!pca.open_bus(I2C_DEVICE, PCA9685_ADDR)) return 1;
    if (!pca.init(PWM_FREQ_HZ)) {
        std::fprintf(stderr, "Failed to initialise PCA9685 (check wiring / address).\n");
        return 1;
    }

    size_t active = ACTIVE_ARM;
    print_arm_info(ARMS[active], plans[active]);
    std::printf("Moving it to its start pose (0 rad on every joint)...\n");
    if (!zero_arm(pca, ARMS[active], angles[active])) return 1;
    started[active] = true;

    std::printf("\nSPACE / Enter: start the reach.   Any key during motion: stop and return.\n");
    std::printf("1 / 2: select arm (when idle; an arm moves to its start pose the first time).\n");
    std::printf("x or Ctrl+C: quit.\n\n");

    if (!enter_raw_mode()) {
        std::fprintf(stderr, "Failed to set terminal to raw mode.\n");
        return 1;
    }

    int exit_code = 0;
    std::printf("[%s] Ready.\r", ARMS[active].label);
    std::fflush(stdout);
    while (true) {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(STDIN_FILENO, &fds);
        timeval tv{0, 100000};
        int r = select(STDIN_FILENO + 1, &fds, nullptr, nullptr, &tv);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (r == 0) continue;

        char key;
        if (read(STDIN_FILENO, &key, 1) != 1) break;
        if (key == 'x' || key == '\x03') break;

        // Arm selection: '1' -> ARMS[0], '2' -> ARMS[1]
        if (key >= '1' && key < static_cast<char>('1' + ARMS.size())) {
            size_t chosen = static_cast<size_t>(key - '1');
            if (chosen != active) {
                active = chosen;
                std::printf("\r%-70s\n", "");
                print_arm_info(ARMS[active], plans[active]);
                if (!started[active]) {
                    std::printf("  Moving it to its start pose...\n");
                    if (!zero_arm(pca, ARMS[active], angles[active])) { exit_code = 1; break; }
                    started[active] = true;
                }
                std::printf("[%s] Ready.\r", ARMS[active].label);
                std::fflush(stdout);
            }
            continue;
        }

        if (key == ' ' || key == '\r' || key == '\n') {
            if (!run_cycle(pca, ARMS[active], ranges[active], plans[active], angles[active])) {
                exit_code = 1;
                break;
            }
            std::printf("\r%-70s\r[%s] Ready.", "", ARMS[active].label);
            std::fflush(stdout);
        }
    }

    restore_terminal();
    std::printf("\n");
    return exit_code;
}
