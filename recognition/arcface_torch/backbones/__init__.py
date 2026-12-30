from .mobilefacenet import MobileFaceNetAblation

AVAILABLE_MODELS = [
    "b1_mbf",
    "b1_mbf_relu",
    "b2_fused",
    "b3_dsconv",
    "b4_convnext",
    "b4_convnext_ln",
    "b5a_repvgg",
    "b5b_mobileone",
    "b6_ghost",
    "b7_se",
    "b7_eca",
    "b7_ca",
    "b8_gap",
]


def get_model(name: str, num_features: int = 512, fp16: bool = False):
    if name not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {AVAILABLE_MODELS}")
    return MobileFaceNetAblation(variant=name, num_features=num_features, fp16=fp16)
