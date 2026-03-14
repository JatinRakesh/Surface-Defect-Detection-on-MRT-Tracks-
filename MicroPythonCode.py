from machine import ADC, Pin
import time


# This code was run on a ESP32 _ Expressif, Vroom..
# Sensor connected to GPIO34
sensor = ADC(Pin(34))

# Set 12-bit resolution (0–4095)
sensor.width(ADC.WIDTH_12BIT)

# Set input range to 0–3.3V
sensor.atten(ADC.ATTN_11DB)

while True:
    raw = sensor.read()      # ADC value (0–4095)
    print(raw)               # send to USB serial
    time.sleep_ms(5)         # ~200 readings per second