#include <Arduino.h>
#include <math.h>
#include "replay_samples.h"

const size_t sample_count = sizeof(replay_samples) / sizeof(replay_samples[0]);
const int repeats = 30;

float centered_rms(const volatile float *samples, size_t count) {
    double sum = 0.0;
    double sum_squares = 0.0;
    for (size_t i = 0; i < count; ++i) {
        float sample = samples[i];
        sum += sample;
        sum_squares += sample * sample;
    }
    double mean = sum / count;
    double variance = sum_squares / count - mean * mean;
    return sqrt(variance > 0.0 ? variance : 0.0);
}

void setup() {
    Serial.begin(115200);
    delay(1000);

    volatile float rms = 0.0;
    unsigned long start = micros();
    for (int run = 0; run < repeats; ++run) {
        rms = centered_rms(replay_samples, sample_count);
    }
    unsigned long elapsed = micros() - start;

    Serial.print("Centered RMS: ");
    Serial.println(rms, 6);
    Serial.print("Mean RMS processing time in microseconds: ");
    Serial.println((float)elapsed / repeats, 2);
}

void loop() {}
