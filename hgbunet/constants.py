"""CamVid classes (31 + Void), 11-class grouping and occupancy class sets."""
import numpy as np

CLASSES = [
    ("Animal",            ( 64, 128,  64)), ("Archway",           (192,   0, 128)),
    ("Bicyclist",         (  0, 128, 192)), ("Bridge",            (  0, 128,  64)),
    ("Building",          (128,   0,   0)), ("Car",               ( 64,   0, 128)),
    ("CartLuggagePram",   ( 64,   0, 192)), ("Child",             (192, 128,  64)),
    ("Column_Pole",       (192, 192, 128)), ("Fence",             ( 64,  64, 128)),
    ("LaneMkgsDriv",      (128,   0, 192)), ("LaneMkgsNonDriv",   (192,   0,  64)),
    ("Misc_Text",         (128, 128,  64)), ("MotorcycleScooter", (192,   0, 192)),
    ("OtherMoving",       (128,  64,  64)), ("ParkingBlock",      ( 64, 192, 128)),
    ("Pedestrian",        ( 64,  64,   0)), ("Road",              (128,  64, 128)),
    ("RoadShoulder",      (128, 128, 192)), ("Sidewalk",          (  0,   0, 192)),
    ("SignSymbol",        (192, 128, 128)), ("Sky",               (128, 128, 128)),
    ("SUVPickupTruck",    ( 64, 128, 192)), ("TrafficCone",       (  0,   0,  64)),
    ("TrafficLight",      (  0,  64,  64)), ("Train",             (192,  64, 128)),
    ("Tree",              (128, 128,   0)), ("Truck_Bus",         (192, 128, 192)),
    ("Tunnel",            ( 64,   0,  64)), ("VegetationMisc",    (192, 192,   0)),
    ("Wall",              ( 64, 192,   0)),
]

CAMVID11 = {
    "Sky":        ["Sky"],
    "Building":   ["Building", "Wall", "Bridge", "Tunnel", "Archway"],
    "Pole":       ["Column_Pole"],
    "Road":       ["Road", "LaneMkgsDriv", "LaneMkgsNonDriv"],
    "Sidewalk":   ["Sidewalk", "ParkingBlock", "RoadShoulder"],
    "Tree":       ["Tree", "VegetationMisc"],
    "SignSymbol": ["SignSymbol", "Misc_Text", "TrafficLight"],
    "Fence":      ["Fence"],
    "Car":        ["Car", "SUVPickupTruck", "Truck_Bus", "Train", "OtherMoving"],
    "Pedestrian": ["Pedestrian", "Child", "CartLuggagePram", "Animal"],
    "Bicyclist":  ["Bicyclist", "MotorcycleScooter"],
}

NUM_CLASSES = len(CLASSES)          # 31 (Void is ignored)
IGNORE_INDEX = 255
CLASS_NAMES = [n for n, _ in CLASSES]
NAME2ID = {n: i for i, n in enumerate(CLASS_NAMES)}
ID2COLOR = {i: c for i, (_, c) in enumerate(CLASSES)}

# Occupancy
ROAD_IDS = [NAME2ID[n] for n in ("Road", "LaneMkgsDriv")]
OCC_IDS = [NAME2ID[n] for n in ("Car", "Bicyclist", "SUVPickupTruck", "Truck_Bus", "Train",
                                "MotorcycleScooter", "OtherMoving", "Pedestrian", "Child")]   # road users
VEHICLE_ONLY_IDS = [NAME2ID[n] for n in ("Car", "SUVPickupTruck", "Truck_Bus", "Train",
                                         "MotorcycleScooter", "OtherMoving")]
PAVEMENT_IDS = [NAME2ID[n] for n in ("Sidewalk", "ParkingBlock")]

# 11-class grouping (evaluation only; TrafficCone has no counterpart and is ignored in GT)
CLASSES11 = list(CAMVID11)
LUT11_GT = np.full(256, 255, np.uint8)
LUT11_PRED = np.full(256, 11, np.uint8)      # unmapped predicted class -> "other" (counted as error)
for _k, _group in enumerate(CLASSES11):
    for _n in CAMVID11[_group]:
        LUT11_GT[NAME2ID[_n]] = _k
        LUT11_PRED[NAME2ID[_n]] = _k

PALETTE = np.zeros((256, 3), np.uint8)
for _i, _c in ID2COLOR.items():
    PALETTE[_i] = _c
