import serial
import time

PORT = "COM4"
BAUD = 115200
FILE_NAME = "sensor_log.csv"

try:
    ser = serial.Serial(PORT, BAUD)
    print("Connected to", PORT)

except Exception as e:
    print("Serial connection failed:", e)
    exit()

with open(FILE_NAME, "a", buffering=1) as file:

    print("Logging started...\n")

    while True:

        try:

            if ser.in_waiting > 0:

                line = ser.readline().decode("utf-8", errors="ignore").strip()

                if line:

                    parts = line.split(",")

                    if len(parts) == 8:

                        print(line)
                        file.write(line + "\n")

                    else:
                        print("Bad data:", line)

        except KeyboardInterrupt:
            print("\nLogging stopped")
            break

        except Exception as e:
            print("Error:", e)