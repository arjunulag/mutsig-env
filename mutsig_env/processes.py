"""The mutational processes the task asks about, and how they map to COSMIC signatures.

A "process" here is a group of COSMIC SBS signatures with the same cause. A process is
called active in a tumor when its signatures account for at least THRESHOLD of the
tumor's single-base substitutions in the published PCAWG assignment.
"""

THRESHOLD = 0.10

# POLE (SBS10a/b) is left out: only 9 of the 2,780 PCAWG tumors have it, and none
# land in the test split, so no reward could score it.

# name -> (COSMIC signatures, short plain description, what it tends to look like)
PROCESSES: dict[str, tuple[list[str], str, str]] = {
    "CLOCK": (
        ["SBS1", "SBS5", "SBS40"],
        "clock-like background that builds up with age (plus the flat SBS40)",
        "C>T at CpG sites (ACG, CCG, GCG, TCG) and a flat spread over all 96 channels",
    ),
    "APOBEC": (
        ["SBS2", "SBS13"],
        "APOBEC enzymes editing DNA",
        "C>T and C>G with a T just before the C (TCA, TCT)",
    ),
    "HRD": (
        ["SBS3"],
        "homologous recombination deficiency (for example BRCA1/2 loss)",
        "a flat pattern spread fairly evenly over all six classes",
    ),
    "TOBACCO": (
        ["SBS4"],
        "tobacco smoking",
        "lots of C>A, spread across contexts",
    ),
    "UV": (
        ["SBS7a", "SBS7b", "SBS7c", "SBS7d"],
        "ultraviolet light",
        "C>T at CC and TC (CCC, TCC, CCT, TCT), often very many mutations",
    ),
    "MMR": (
        ["SBS6", "SBS14", "SBS15", "SBS20", "SBS21", "SBS26", "SBS44"],
        "DNA mismatch repair deficiency",
        "C>T at CpG and T>C, usually a very high mutation count",
    ),
    "ROS": (
        ["SBS18"],
        "damage from reactive oxygen species",
        "C>A, especially GCA, ACA and TCA",
    ),
    "SBS17": (
        ["SBS17a", "SBS17b"],
        "unknown cause, common in esophagus and stomach cancer",
        "T>G and T>C at CTT",
    ),
}

NAMES: list[str] = list(PROCESSES)
