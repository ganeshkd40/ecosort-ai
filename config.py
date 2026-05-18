"""
EcoSort AI — TerraCycle Vision
Configuration: Waste Categories, Mappings, Disposal Guidelines
"""

# ── Waste Category Definitions ──────────────────────────────────────────────

WASTE_CATEGORIES = {
    "Plastic": {
        "bin_color": "#3B82F6",
        "icon": "🔵",
        "recyclable": True,
        "disposal": "Rinse containers, remove caps. Place in blue recycling bin.",
        "subcategories": ["PET Bottle", "HDPE Container", "Plastic Bag", "Polystyrene"],
        "co2_saved_kg": 1.5,
        "examples": ["Water bottles", "Shampoo bottles", "Food containers", "Plastic bags"],
    },
    "Paper": {
        "bin_color": "#F59E0B",
        "icon": "📄",
        "recyclable": True,
        "disposal": "Keep dry and clean. Flatten boxes. Place in yellow recycling bin.",
        "subcategories": ["Newspaper", "Cardboard", "Office Paper", "Magazine"],
        "co2_saved_kg": 0.9,
        "examples": ["Newspapers", "Cardboard boxes", "Office paper", "Magazines"],
    },
    "Glass": {
        "bin_color": "#10B981",
        "icon": "🟢",
        "recyclable": True,
        "disposal": "Rinse jars and bottles. Do not include broken glass. Green bin.",
        "subcategories": ["Glass Bottle", "Glass Jar", "Window Glass"],
        "co2_saved_kg": 0.3,
        "examples": ["Wine bottles", "Jam jars", "Pickle bottles", "Beer bottles"],
    },
    "Metal": {
        "bin_color": "#6B7280",
        "icon": "⚙️",
        "recyclable": True,
        "disposal": "Crush cans to save space. Remove food residue. Metal recycling bin.",
        "subcategories": ["Aluminum Can", "Steel Can", "Scrap Metal", "Tin Foil"],
        "co2_saved_kg": 2.1,
        "examples": ["Soda cans", "Food tins", "Aluminium foil", "Spray cans"],
    },
    "Organic": {
        "bin_color": "#84CC16",
        "icon": "🌿",
        "recyclable": False,
        "disposal": "Compost or place in green organics bin. No meat or dairy.",
        "subcategories": ["Food Scraps", "Garden Waste", "Fruit Peels", "Coffee Grounds"],
        "co2_saved_kg": 0.5,
        "examples": ["Vegetable scraps", "Fruit peels", "Grass clippings", "Coffee grounds"],
    },
    "E-Waste": {
        "bin_color": "#8B5CF6",
        "icon": "🔌",
        "recyclable": True,
        "disposal": "Take to certified e-waste recycling center. Never in general waste.",
        "subcategories": ["Battery", "Mobile Phone", "Circuit Board", "Charger"],
        "co2_saved_kg": 3.8,
        "examples": ["Old phones", "Batteries", "Cables", "Laptops", "TVs"],
    },
    "Hazardous": {
        "bin_color": "#EF4444",
        "icon": "⚠️",
        "recyclable": False,
        "disposal": "Take to hazardous waste collection facility. Never mix with other waste.",
        "subcategories": ["Chemical Container", "Paint", "Motor Oil", "Medical Waste"],
        "co2_saved_kg": 0.0,
        "examples": ["Paint cans", "Motor oil", "Pesticides", "Bleach bottles"],
    },
    "General Waste": {
        "bin_color": "#374151",
        "icon": "🗑️",
        "recyclable": False,
        "disposal": "Place in general waste bin. Minimize by choosing recyclable alternatives.",
        "subcategories": ["Mixed Waste", "Non-Recyclable Plastic", "Contaminated Material"],
        "co2_saved_kg": 0.0,
        "examples": ["Dirty tissues", "Chip packets", "Broken ceramics", "Nappies"],
    },
}

# ── ImageNet → Waste Category Mapping ────────────────────────────────────────
# Maps EfficientNet/MobileNet class labels to our waste categories

IMAGENET_TO_WASTE = {
    # Plastic
    "plastic_bag": "Plastic",
    "water_bottle": "Plastic",
    "pop_bottle": "Plastic",
    "syringe": "Hazardous",
    # Paper
    "envelope": "Paper",
    "newspaper": "Paper",
    "book_jacket": "Paper",
    "paper_towel": "Paper",
    # Glass
    "wine_bottle": "Glass",
    "beer_bottle": "Glass",
    "whiskey_jug": "Glass",
    "jug": "Glass",
    "pitcher": "Glass",
    # Metal
    "can_opener": "Metal",
    "tin_can": "Metal",
    "steel_drum": "Metal",
    "mailbox": "Metal",
    "bucket": "Metal",
    # Organic
    "lemon": "Organic",
    "orange": "Organic",
    "banana": "Organic",
    "apple": "Organic",
    "mushroom": "Organic",
    "head_cabbage": "Organic",
    "broccoli": "Organic",
    "cauliflower": "Organic",
    "zucchini": "Organic",
    "spaghetti_squash": "Organic",
    "acorn_squash": "Organic",
    # E-Waste
    "cellular_telephone": "E-Waste",
    "laptop": "E-Waste",
    "computer_keyboard": "E-Waste",
    "monitor": "E-Waste",
    "television": "E-Waste",
    "remote_control": "E-Waste",
    "ipod": "E-Waste",
    "hard_disc": "E-Waste",
    "electric_fan": "E-Waste",
    "printer": "E-Waste",
    # Hazardous
    "fire_extinguisher": "Hazardous",
    "gas_pump": "Hazardous",
}

# ── City Analytics Mock Config ────────────────────────────────────────────────

CITY_ZONES = [
    "Downtown Core", "North Suburbs", "Industrial Belt",
    "University District", "East Residential", "West Commercial",
    "Harbor Area", "Tech Park"
]

WASTE_STREAM_WEIGHTS = {
    "Plastic": 0.22,
    "Paper": 0.18,
    "Glass": 0.08,
    "Metal": 0.06,
    "Organic": 0.30,
    "E-Waste": 0.04,
    "Hazardous": 0.02,
    "General Waste": 0.10,
}

# ── Model Config ──────────────────────────────────────────────────────────────

MODEL_CONFIG = {
    "architecture": "EfficientNetV2B0",
    "input_size": (224, 224),
    "top_k": 5,
    "confidence_threshold": 0.35,
    "weights": "imagenet",
}

# ── App Config ────────────────────────────────────────────────────────────────

APP_CONFIG = {
    "title": "EcoSort AI — TerraCycle Vision",
    "subtitle": "Intelligent Waste Stream Classification & Urban Resource Optimization",
    "version": "2.1.0",
    "city": "Smart City Alpha",
}
