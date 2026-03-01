def mitigate(disturbance):
    if disturbance == 0:
        return "Normal operation - No mitigation required"
    elif disturbance == 1:
        return "Voltage Sag detected - Apply Dynamic Voltage Restorer (DVR)"
    elif disturbance == 2:
        return "Voltage Swell detected - Reduce voltage using control logic"
    elif disturbance == 3:
        return "Harmonics detected - Apply Active Power Filter"
    else:
        return "Unknown disturbance"

# Example test
disturbances = ["Normal", "Sag", "Swell", "Harmonics"]

for i in range(4):
    print(disturbances[i], "→", mitigate(i))
