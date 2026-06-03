# src/sensor_simulator.py

import random
import time

while True:

    temperature = random.randint(20, 50)

    vibration = round(
        random.uniform(0.1, 5.0),
        2
    )

    pressure = random.randint(
        80,
        120
    )

    print(
        f"Temp={temperature}, "
        f"Vibration={vibration}, "
        f"Pressure={pressure}"
    )

    time.sleep(1)