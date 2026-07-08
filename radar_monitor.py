import serial, re, time

ser = serial.Serial('/dev/ttyACM0', 115200, timeout=1)
print('connected, monitoring... (Ctrl+C to stop)')

PERSON_RE = re.compile(r"'Person Information': Sending state (ON|OFF)")
FALL_RE = re.compile(r"'Falling Information': Sending state (ON|OFF)")

person = "unknown"
fall = "unknown"

try:
    while True:
        line = ser.readline().decode('utf-8', errors='ignore').strip()
        if not line:
            continue
        m = PERSON_RE.search(line)
        if m:
            person = m.group(1)
            print("[%s] Person: %s | Fall: %s" % (time.strftime("%H:%M:%S"), person, fall))
        m = FALL_RE.search(line)
        if m:
            fall = m.group(1)
            print("[%s] Person: %s | Fall: %s" % (time.strftime("%H:%M:%S"), person, fall))
except KeyboardInterrupt:
    print("stopped")
finally:
    ser.close()
