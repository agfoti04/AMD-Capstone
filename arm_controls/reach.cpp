// pca9685_reach_test.cpp
//
// Small safety-first test: press SPACE and the arm slowly reaches down a little,
// pauses, then slowly returns to its starting pose. Only ONE arm is ever driven
// (set ACTIVE_ARM below); the other arm's channels are never written.
//
// Build:  g++ -O2 -std=c++17 pca9685_reach_test.cpp -o pca9685_reach_test
// Run:    ./pca9685_reach_test
//
// Controls:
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

// Which arm to drive: 0 = Arm 1 (channels 0-5), 1 = Arm 2 (channels 8-13).
static const size_t ACTIVE_ARM = 0;

// ---- The reach motion ------------------------------------------------------
// How far each joint moves on the way DOWN, in degrees, in the same order as
// the arm's joint list: Joint_1, Joint_2, Joint_3, Joint_4, Joint_6, Gripper.
// Positive means the same direction as the teleop's "up" key for that joint
// (w for Joint_2, e for Joint_3, ...).
//
// IMPORTANT: I could not check which direction is "down" on your arm. Before
// the first run, use the teleop to see which key lowers the arm. If that is
// the negative key (s for Joint_2), make the Joint_2 number NEGATIVE.
static const std::vector<double> REACH_DEG = {
    0.0,    // Joint_1
   10.0,    // Joint_2  (shoulder)
    0.0,    // Joint_3  (elbow) - add a small value here if you want the elbow involved
    0.0,    // Joint_4
    0.0,    // Joint_6
    0.0,    // Gripper
};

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
};

// Calibration copied from pca9685_dual_arm_teleop.cpp.
static const std::vector<ArmConfig> ARMS = {
    {"Arm 1", "A1", 0, {
        // name       label  ch   min     max    sign  center  pmin    pmax
        {"Joint_1",   "J1",   0, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Joint_2",   "J2",   1, -1.57,  1.57,   1.0, 1260.0, 600.0, 2400.0},
        {"Joint_3",   "J3",   2, -2.20,  2.27,   1.0, 1500.0, 600.0, 2400.0},
        {"Joint_4",   "J4",   3, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Joint_6",   "J6",   4, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Gripper",   "G",    5,  0.00,  1.57,   1.0, 1500.0, 1500.0, 2400.0},
    }},
    {"Arm 2", "A2", 8, {
        {"Joint_1",   "J1",   0, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Joint_2",   "J2",   1, -1.57,  1.57,   1.0, 1408.0, 600.0, 2400.0},
        {"Joint_3",   "J3",   2, -1.57,  1.57,   1.0, 1488.0, 600.0, 2400.0},
        {"Joint_4",   "J4",   3, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Joint_6",   "J6",   4, -1.57,  1.57,   1.0, 1500.0, 600.0, 2400.0},
        {"Gripper",   "G",    5,  0.00,  1.57,   1.0, 1500.0, 1500.0, 2400.0},
    }},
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

int main() {
    if (!isatty(STDIN_FILENO)) {
        std::fprintf(stderr, "pca9685_reach_test requires an interactive terminal.\n");
        return 1;
    }
    if (ACTIVE_ARM >= ARMS.size()) {
        std::fprintf(stderr, "ACTIVE_ARM is out of range.\n");
        return 1;
    }

    const ArmConfig& arm = ARMS[ACTIVE_ARM];
    if (REACH_DEG.size() != arm.joints.size()) {
        std::fprintf(stderr, "REACH_DEG must have %zu entries (one per joint).\n", arm.joints.size());
        return 1;
    }

    // Validate the motion before touching any hardware.
    std::vector<Range> ranges;
    for (const JointConfig& j : arm.joints) ranges.push_back(effective_range(j));

    Plan plan;
    plan.start_rad.assign(arm.joints.size(), 0.0);   // start pose = 0 rad on every joint
    plan.delta_rad.assign(arm.joints.size(), 0.0);
    double max_delta_deg = 0.0;
    for (size_t i = 0; i < arm.joints.size(); ++i) {
        double d = REACH_DEG[i];
        if (std::fabs(d) > MAX_DELTA_DEG) {
            std::fprintf(stderr, "Refusing to run: %s moves %.1f deg (limit is %.1f deg).\n",
                         arm.joints[i].name, std::fabs(d), MAX_DELTA_DEG);
            return 1;
        }
        double target = plan.start_rad[i] + d * M_PI / 180.0;
        if (target < ranges[i].lo - 1e-9 || target > ranges[i].hi + 1e-9) {
            std::fprintf(stderr,
                "Refusing to run: %s target %+.1f deg is outside its usable range "
                "(%+.1f to %+.1f deg).\n", arm.joints[i].name, d,
                ranges[i].lo * 180.0 / M_PI, ranges[i].hi * 180.0 / M_PI);
            return 1;
        }
        plan.delta_rad[i] = d * M_PI / 180.0;
        max_delta_deg = std::max(max_delta_deg, std::fabs(d));
    }
    if (max_delta_deg <= 0.0) {
        std::fprintf(stderr, "REACH_DEG is all zeros: nothing to do.\n");
        return 1;
    }
    plan.duration_s = max_delta_deg / SPEED_DEG_PER_S;

    PCA9685 pca;
    if (!pca.open_bus(I2C_DEVICE, PCA9685_ADDR)) return 1;
    if (!pca.init(PWM_FREQ_HZ)) {
        std::fprintf(stderr, "Failed to initialise PCA9685 (check wiring / address).\n");
        return 1;
    }

    std::vector<double> angles(arm.joints.size(), 0.0);

    std::printf("Reach test for %s (channels %d-%d)\n", arm.name, arm.channel_base,
                arm.channel_base + 5);
    std::printf("Motion:");
    for (size_t i = 0; i < arm.joints.size(); ++i)
        if (REACH_DEG[i] != 0.0) std::printf("  %s %+.1f deg", arm.joints[i].name, REACH_DEG[i]);
    std::printf("\nSpeed: about %.1f deg/s, %.1f s down, %.1f s hold, %.1f s back.\n",
                SPEED_DEG_PER_S, plan.duration_s, HOLD_SECONDS, plan.duration_s);
    std::printf("Moving the arm to its start pose (0 rad on every joint)...\n");

    for (size_t i = 0; i < arm.joints.size(); ++i) {
        if (!command_joint(pca, arm, i, 0.0)) return 1;
        usleep(100000);
    }

    std::printf("\nSPACE / Enter: start the reach.   Any key during motion: stop and return.\n");
    std::printf("x or Ctrl+C: quit.\n\n");

    if (!enter_raw_mode()) {
        std::fprintf(stderr, "Failed to set terminal to raw mode.\n");
        return 1;
    }

    int exit_code = 0;
    std::printf("Ready.\r");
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
        if (key == ' ' || key == '\r' || key == '\n') {
            if (!run_cycle(pca, arm, ranges, plan, angles)) { exit_code = 1; break; }
            std::printf("\r%-70s\rReady.", "");
            std::fflush(stdout);
        }
    }

    restore_terminal();
    std::printf("\n");
    return exit_code;
}
