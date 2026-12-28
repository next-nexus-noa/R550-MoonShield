#include <Arduino.h>
#include <esp_arduino_version.h>
#include <soc/soc_caps.h>
#include <cJSON.h>
#include <cmath>
#include <cstring>

// Position servo calibration. Continuous-rotation servos need feedback instead.
namespace Config {
constexpr uint8_t panPin = 4;
constexpr uint32_t baud = 115200;
constexpr uint32_t pwmHz = 50;
constexpr uint8_t pwmBits = 14;  // ESP32-S3 LEDC timers support at most 14 bits.
static_assert(pwmBits <= SOC_LEDC_TIMER_BIT_WIDTH, "PWM resolution exceeds chip capability");
constexpr uint8_t pwmChannel = 0;  // Arduino core 2.x only
constexpr int centerUs = 1500;
constexpr float usPerDegree = 10.0f;
constexpr int direction = -1;  // positive pan (left) -> shorter pulse
// No separate angle clamp. These are configurable electrical pulse boundaries;
// calibrate them to the actual position servo and mechanical travel.
constexpr int minPulseUs = 500;
constexpr int maxPulseUs = 2500;
constexpr size_t maxLine = 255;
}  // namespace Config

char lineBuffer[Config::maxLine + 1];
size_t lineLength = 0;
bool discardingLine = false;
bool servoReady = false;
float panCommand = 0;
int pulseUs = Config::centerUs;

bool writePulse(int microseconds) {
    const uint32_t duty = static_cast<uint32_t>(
        (static_cast<uint64_t>(microseconds) * Config::pwmHz *
         ((1UL << Config::pwmBits) - 1) + 500000ULL) / 1000000ULL);
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    return ledcWrite(Config::panPin, duty);
#else
    ledcWrite(Config::pwmChannel, duty);
    return true;
#endif
}

void replyError(double seq, const char *reason) {
    Serial.printf("{\"seq\":%.0f,\"ok\":false,\"error\":\"%s\",\"laser\":false}\n", seq, reason);
}

void handleLine(const char *line) {
    // Require a complete JSON value; do not silently accept trailing garbage.
    cJSON *root = cJSON_ParseWithOpts(line, nullptr, true);
    if (!cJSON_IsObject(root)) {
        cJSON_Delete(root);
        replyError(0, "invalid_json_object");
        return;
    }
    const auto item = [root](const char *key) { return cJSON_GetObjectItemCaseSensitive(root, key); };
    double seq = 0;
    const cJSON *sequence = item("seq");
    if (sequence && (!cJSON_IsNumber(sequence) || !std::isfinite(sequence->valuedouble) ||
                     sequence->valuedouble < 0 || sequence->valuedouble > 4294967295.0 ||
                     std::floor(sequence->valuedouble) != sequence->valuedouble)) {
        cJSON_Delete(root);
        replyError(0, "invalid_seq");
        return;
    }
    if (sequence) seq = sequence->valuedouble;
    const cJSON *pan = item("pan");
    const cJSON *tilt = item("tilt");
    const cJSON *laser = item("laser");
    const char *error = nullptr;
    if (laser && (!cJSON_IsBool(laser) || cJSON_IsTrue(laser))) error = "laser_not_supported";
    else if (item("led")) error = "led_not_supported";
    else if (tilt && (!cJSON_IsNumber(tilt) || !std::isfinite(tilt->valuedouble) ||
                      tilt->valuedouble != 0)) error = "tilt_axis_not_configured";
    else if (!cJSON_IsNumber(pan) || !std::isfinite(pan->valuedouble)) error = "invalid_pan";
    else if (!servoReady) error = "pwm_not_ready";
    if (error) {
        cJSON_Delete(root);
        replyError(seq, error);
        return;
    }

    const double requested = pan->valuedouble;
    const double requestedPulse = Config::centerUs + Config::direction * requested * Config::usPerDegree;
    // Clamp before integer conversion, including extremely large JSON numbers.
    const int targetPulse = static_cast<int>(lround(fmax(Config::minPulseUs,
        fmin(Config::maxPulseUs, requestedPulse))));
    if (!writePulse(targetPulse)) {
        cJSON_Delete(root);
        replyError(seq, "pwm_write_failed");
        return;
    }
    panCommand = (targetPulse-Config::centerUs) / (Config::direction * Config::usPerDegree);
    pulseUs = targetPulse;
    // This is the commanded position, not a measured servo angle.
    Serial.printf("{\"seq\":%.0f,\"ok\":true,\"pan_requested\":%.6g,"
                  "\"pan_command\":%.2f,\"pulse_us\":%d,\"clamped\":%s,"
                  "\"tilt\":0,\"laser\":false}\n",
                  seq, requested, panCommand, pulseUs,
                  requestedPulse < Config::minPulseUs || requestedPulse > Config::maxPulseUs ? "true" : "false");
    cJSON_Delete(root);
}

void setup() {
    Serial.begin(Config::baud);
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    servoReady = ledcAttach(Config::panPin, Config::pwmHz, Config::pwmBits);
#else
    servoReady = ledcSetup(Config::pwmChannel, Config::pwmHz, Config::pwmBits) > 0;
    if (servoReady) ledcAttachPin(Config::panPin, Config::pwmChannel);
#endif
    if (servoReady) servoReady = writePulse(Config::centerUs);
    Serial.printf("{\"event\":\"ready\",\"ok\":%s,\"pin\":%u,\"baud\":%lu,"
                  "\"pulse_min_us\":%d,\"pulse_max_us\":%d,\"laser\":false}\n",
                  servoReady ? "true" : "false", Config::panPin,
                  static_cast<unsigned long>(Config::baud), Config::minPulseUs, Config::maxPulseUs);
}

void loop() {
    // Bounded, non-blocking line reader. LEDC keeps emitting PWM independently.
    for (unsigned budget = 0; budget < 128 && Serial.available(); ++budget) {
        const char ch = static_cast<char>(Serial.read());
        if (ch == '\n') {
            if (discardingLine) replyError(0, "invalid_or_too_long_line");
            else if (lineLength) {
                lineBuffer[lineLength] = '\0';
                handleLine(lineBuffer);
            }
            lineLength = 0;
            discardingLine = false;
        } else if (ch == '\0') {
            discardingLine = true;
        } else if (ch != '\r' && !discardingLine) {
            if (lineLength < Config::maxLine) lineBuffer[lineLength++] = ch;
            else discardingLine = true;
        }
    }
    // No-command behavior: hold the last bounded angle; no automatic sweeping.
    delay(1);
}
