// Traffic light for the testbed recordings.
// Default: cycle red 4 s, yellow 4 s, green 4 s, all off 1 s.
// Serial monitor (9600 baud): r = hold red, y = hold yellow, g = hold green, o = all off, c = cycle again.
// Lamps are switched fully on or off (no PWM), so they do not flicker on camera.

const int PIN_RED = 2;      // CHANGE to your pins
const int PIN_YELLOW = 3;
const int PIN_GREEN = 4;
const int ON = HIGH;        // set to LOW if your lamps or relays are active low

char mode = 'c';
unsigned long start = 0;

void show(char s) {
  digitalWrite(PIN_RED, s == 'r' ? ON : !ON);
  digitalWrite(PIN_YELLOW, s == 'y' ? ON : !ON);
  digitalWrite(PIN_GREEN, s == 'g' ? ON : !ON);
}

void setup() {
  pinMode(PIN_RED, OUTPUT);
  pinMode(PIN_YELLOW, OUTPUT);
  pinMode(PIN_GREEN, OUTPUT);
  Serial.begin(9600);
  start = millis();
}

void loop() {
  if (Serial.available()) {
    char k = Serial.read();
    if (k == 'r' || k == 'y' || k == 'g' || k == 'o' || k == 'c') {
      mode = k;
      start = millis();
      Serial.println(k);
    }
  }
  if (mode != 'c') {
    show(mode);
    return;
  }
  unsigned long t = (millis() - start) % 13000UL;
  show(t < 4000 ? 'r' : t < 8000 ? 'y' : t < 12000 ? 'g' : 'o');
}
