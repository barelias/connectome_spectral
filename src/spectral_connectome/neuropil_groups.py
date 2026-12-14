"""FlyWire neuropils mapped to coarse anatomical supergroups (after Ito et al., 2014).

Used as a validation label at a granularity between single neuropils (~78)
and super classes (~10).
"""

NEUROPIL_GROUPS = {
    # === LEFT HEMISPHERE ===
    "AME_L": "Optic_Lobe_L", "LA_L": "Optic_Lobe_L", "LO_L": "Optic_Lobe_L",
    "LOP_L": "Optic_Lobe_L", "ME_L": "Optic_Lobe_L",
    "BU_L": "Lateral_Complex_L", "LAL_L": "Lateral_Complex_L", "GA_L": "Lateral_Complex_L",
    "LH_L": "Lateral_Horn_L",
    "CAN_L": "Periesophageal_L", "AMMC_L": "Periesophageal_L", "FLA_L": "Periesophageal_L",
    "ICL_L": "Inferior_L", "IB_L": "Inferior_L", "ATL_L": "Inferior_L",
    "CRE_L": "Inferior_L", "SCL_L": "Inferior_L",
    "VES_L": "Ventromedial_L", "GOR_L": "Ventromedial_L", "SPS_L": "Ventromedial_L",
    "IPS_L": "Ventromedial_L", "EPA_L": "Ventromedial_L",
    "MB_PED_L": "Mushroom_Body_L", "MB_VL_L": "Mushroom_Body_L",
    "MB_ML_L": "Mushroom_Body_L", "MB_CA_L": "Mushroom_Body_L",
    "AL_L": "Antennal_Lobe_L",
    "SLP_L": "Superior_L", "SIP_L": "Superior_L", "SMP_L": "Superior_L",
    "AVLP_L": "Ventrolateral_L", "PVLP_L": "Ventrolateral_L", "WED_L": "Ventrolateral_L",
    "PLP_L": "Ventrolateral_L", "AOTU_L": "Ventrolateral_L",

    # === CENTER (midline) ===
    "NO": "Central_Complex", "PB": "Central_Complex",
    "EB": "Central_Complex", "FB": "Central_Complex",
    "SAD": "Periesophageal_C", "PRW": "Periesophageal_C",
    "GNG": "Gnathal_Ganglia",
    "OCG": "Ocelli",
    "UNASGD": "Other",

    # === RIGHT HEMISPHERE ===
    "AME_R": "Optic_Lobe_R", "LA_R": "Optic_Lobe_R", "LO_R": "Optic_Lobe_R",
    "LOP_R": "Optic_Lobe_R", "ME_R": "Optic_Lobe_R",
    "BU_R": "Lateral_Complex_R", "LAL_R": "Lateral_Complex_R", "GA_R": "Lateral_Complex_R",
    "LH_R": "Lateral_Horn_R",
    "CAN_R": "Periesophageal_R", "AMMC_R": "Periesophageal_R", "FLA_R": "Periesophageal_R",
    "ICL_R": "Inferior_R", "IB_R": "Inferior_R", "ATL_R": "Inferior_R",
    "CRE_R": "Inferior_R", "SCL_R": "Inferior_R",
    "VES_R": "Ventromedial_R", "GOR_R": "Ventromedial_R", "SPS_R": "Ventromedial_R",
    "IPS_R": "Ventromedial_R", "EPA_R": "Ventromedial_R",
    "MB_PED_R": "Mushroom_Body_R", "MB_VL_R": "Mushroom_Body_R",
    "MB_ML_R": "Mushroom_Body_R", "MB_CA_R": "Mushroom_Body_R",
    "AL_R": "Antennal_Lobe_R",
    "SLP_R": "Superior_R", "SIP_R": "Superior_R", "SMP_R": "Superior_R",
    "AVLP_R": "Ventrolateral_R", "PVLP_R": "Ventrolateral_R", "WED_R": "Ventrolateral_R",
    "PLP_R": "Ventrolateral_R", "AOTU_R": "Ventrolateral_R",
}


def map_to_group(neuropil_series):
    """Map a Series of neuropil names to their supergroup; unknown -> NaN."""
    return neuropil_series.map(NEUROPIL_GROUPS)
