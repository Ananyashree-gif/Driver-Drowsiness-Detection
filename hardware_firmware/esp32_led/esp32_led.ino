// Example ESP32 firmware for the OPTIONAL LED demo. Adjust the pins to your wiring.
// Receives lines like "LEVEL:2\n" at 115200 baud from the Python app.
const int PIN_GREEN = 25, PIN_YELLOW = 26, PIN_ORANGE = 27, PIN_RED = 14;
const int pins[4] = {PIN_GREEN, PIN_YELLOW, PIN_ORANGE, PIN_RED};

void showLevel(int level) {
  for (int i = 0; i < 4; i++) digitalWrite(pins[i], i == level ? HIGH : LOW);
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 4; i++) pinMode(pins[i], OUTPUT);
  showLevel(0);
}

void loop() {
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.startsWith("LEVEL:")) {
      int level = line.substring(6).toInt();
      if (level >= 0 && level <= 3) showLevel(level);
    }
  }
}
