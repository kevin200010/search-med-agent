"""
Tier 2 — validated clinical calculators and risk scores.

The source map lists MDCalc for this tier and says to implement the underlying
published formulas directly rather than scraping. That is what this module is:
each calculator is coded from its primary publication, cited in ``reference``,
and is deterministic — no model output is involved in producing a number.

Adding one: write a ``_compute`` function taking a coerced-input dict and
returning a :class:`Result`, then register a :class:`Calculator` in
:data:`CALCULATORS`. The tool layer discovers inputs from the spec, so nothing
else needs editing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional


class CalculatorError(ValueError):
    """Raised when inputs are missing, unparseable, or out of range."""


@dataclass(frozen=True)
class Input:
    key: str
    kind: str                # "number" | "bool" | "choice"
    description: str
    unit: str = ""
    choices: tuple[str, ...] = ()
    lo: Optional[float] = None
    hi: Optional[float] = None

    def describe(self) -> str:
        bits = [f"{self.key} ({self.kind}"]
        if self.unit:
            bits.append(f", {self.unit}")
        if self.choices:
            bits.append(": " + "|".join(self.choices))
        bits.append(")")
        return "".join(bits) + f" — {self.description}"


@dataclass
class Result:
    value: str                              # the headline number or score
    interpretation: str                     # what it means clinically
    breakdown: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Calculator:
    key: str
    name: str
    use: str
    reference: str
    url: str
    inputs: tuple[Input, ...]
    compute: Callable[[dict], Result]


# --------------------------------------------------------------------------- #
# Input coercion
# --------------------------------------------------------------------------- #
_TRUE = {"1", "true", "yes", "y", "t", "present", "positive"}
_FALSE = {"0", "false", "no", "n", "f", "absent", "negative", ""}


def _num(raw: dict, spec: Input) -> float:
    if spec.key not in raw or raw[spec.key] is None or raw[spec.key] == "":
        raise CalculatorError(f"missing required input: {spec.key} ({spec.description})")
    try:
        value = float(raw[spec.key])
    except (TypeError, ValueError):
        raise CalculatorError(f"{spec.key} must be a number, got {raw[spec.key]!r}")
    if spec.lo is not None and value < spec.lo:
        raise CalculatorError(f"{spec.key}={value} is below the valid range ({spec.lo})")
    if spec.hi is not None and value > spec.hi:
        raise CalculatorError(f"{spec.key}={value} is above the valid range ({spec.hi})")
    return value


def _bool(raw: dict, spec: Input) -> bool:
    # Absent must be an error, never False. The model chooses the input names,
    # and a near-miss ("congestive_heart_failure" for "chf") that defaulted to
    # False would silently drop a risk factor and return a lower score that
    # looks exactly like a correct one.
    if spec.key not in raw:
        raise CalculatorError(f"missing required input: {spec.key} ({spec.description})")
    value = raw[spec.key]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise CalculatorError(f"{spec.key} must be true/false, got {value!r}")


def _choice(raw: dict, spec: Input) -> str:
    value = str(raw.get(spec.key, "")).strip().lower()
    if not value:
        raise CalculatorError(f"missing required input: {spec.key} ({spec.description})")
    for option in spec.choices:
        if value == option.lower() or value == option.lower()[0]:
            return option
    raise CalculatorError(
        f"{spec.key} must be one of {'|'.join(spec.choices)}, got {value!r}"
    )


def coerce(calc: Calculator, raw: dict) -> dict:
    """Validate and coerce raw tool inputs against a calculator's spec."""
    raw = {str(k).strip().lower(): v for k, v in (raw or {}).items()}
    out: dict = {}
    for spec in calc.inputs:
        if spec.kind == "number":
            out[spec.key] = _num(raw, spec)
        elif spec.kind == "bool":
            out[spec.key] = _bool(raw, spec)
        else:
            out[spec.key] = _choice(raw, spec)
    return out


def _points(items: list[tuple[str, bool, float]]) -> tuple[float, list[str]]:
    """Sum the criteria that are present and describe each one that scored."""
    total: float = 0
    lines = []
    for label, present, weight in items:
        if present:
            total += weight
            lines.append(f"+{weight:g}  {label}")
    return total, lines


# --------------------------------------------------------------------------- #
# Anthropometrics and renal function
# --------------------------------------------------------------------------- #
def _bmi(v: dict) -> Result:
    height_m = v["height_cm"] / 100.0
    bmi = v["weight_kg"] / (height_m ** 2)
    for cutoff, band in (
        (18.5, "Underweight"),
        (25.0, "Normal weight"),
        (30.0, "Overweight"),
        (35.0, "Obesity class I"),
        (40.0, "Obesity class II"),
        (math.inf, "Obesity class III"),
    ):
        if bmi < cutoff:
            category = band
            break
    return Result(
        value=f"BMI {bmi:.1f} kg/m²",
        interpretation=f"{category} by WHO classification.",
        caveats=[
            "BMI does not distinguish fat from lean mass and misclassifies "
            "muscular and older adults.",
            "Asian populations reach comparable cardiometabolic risk at lower "
            "cutoffs (overweight ≥23, obesity ≥27.5).",
        ],
    )


def _cockcroft_gault(v: dict) -> Result:
    crcl = ((140 - v["age"]) * v["weight_kg"]) / (72 * v["creatinine_mg_dl"])
    if v["sex"] == "female":
        crcl *= 0.85
    if crcl >= 90:
        band = "Normal or near-normal clearance."
    elif crcl >= 60:
        band = "Mildly reduced clearance."
    elif crcl >= 30:
        band = "Moderately reduced — many drugs need dose adjustment."
    elif crcl >= 15:
        band = "Severely reduced — check every renally cleared drug."
    else:
        band = "Kidney failure range."
    return Result(
        value=f"CrCl {crcl:.0f} mL/min",
        interpretation=band,
        breakdown=[
            f"((140 − {v['age']:.0f}) × {v['weight_kg']:.0f} kg) ÷ "
            f"(72 × {v['creatinine_mg_dl']:.2f} mg/dL)"
            + (" × 0.85 (female)" if v["sex"] == "female" else "")
        ],
        caveats=[
            "Cockcroft-Gault remains the reference for renal drug dosing even "
            "though eGFR is preferred for staging CKD.",
            "Uses actual body weight here; obese or underweight patients may "
            "need adjusted or ideal body weight instead.",
            "Invalid if creatinine is not at steady state (acute kidney injury).",
        ],
    )


def _ckd_epi_2021(v: dict) -> Result:
    female = v["sex"] == "female"
    kappa = 0.7 if female else 0.9
    alpha = -0.241 if female else -0.302
    scr = v["creatinine_mg_dl"]
    egfr = (
        142
        * (min(scr / kappa, 1.0) ** alpha)
        * (max(scr / kappa, 1.0) ** -1.200)
        * (0.9938 ** v["age"])
        * (1.012 if female else 1.0)
    )
    for cutoff, stage in (
        (15, "G5 — kidney failure"),
        (30, "G4 — severely decreased"),
        (45, "G3b — moderately to severely decreased"),
        (60, "G3a — mildly to moderately decreased"),
        (90, "G2 — mildly decreased"),
        (math.inf, "G1 — normal or high"),
    ):
        if egfr < cutoff:
            stage_label = stage
            break
    return Result(
        value=f"eGFR {egfr:.0f} mL/min/1.73 m²",
        interpretation=f"CKD stage {stage_label}.",
        caveats=[
            "2021 CKD-EPI creatinine equation — race-free by design; do not "
            "apply the older race coefficient.",
            "Staging CKD requires the value to persist ≥3 months, plus "
            "albuminuria for full risk stratification.",
        ],
    )


def _fib4(v: dict) -> Result:
    score = (v["age"] * v["ast_u_l"]) / (
        v["platelets_10e9_l"] * math.sqrt(v["alt_u_l"])
    )
    if score < 1.30:
        band = (
            "Below 1.30 — advanced fibrosis effectively ruled out; no further "
            "imaging usually needed."
        )
    elif score <= 2.67:
        band = (
            "Indeterminate zone (1.30–2.67) — proceed to elastography or an "
            "ELF test."
        )
    else:
        band = "Above 2.67 — advanced fibrosis likely; refer to hepatology."
    return Result(
        value=f"FIB-4 {score:.2f}",
        interpretation=band,
        breakdown=[
            f"({v['age']:.0f} × {v['ast_u_l']:.0f}) ÷ "
            f"({v['platelets_10e9_l']:.0f} × √{v['alt_u_l']:.0f})"
        ],
        caveats=[
            "Use a 2.0 lower cutoff in patients over 65 — 1.30 over-refers in "
            "that group.",
            "Not validated under age 35.",
        ],
    )


# --------------------------------------------------------------------------- #
# Cardiology
# --------------------------------------------------------------------------- #
# Annual ischaemic stroke rate by score, Friberg et al. Eur Heart J 2012.
_CHADSVASC_RISK = {
    0: "0.2%", 1: "0.6%", 2: "2.2%", 3: "3.2%", 4: "4.8%",
    5: "7.2%", 6: "9.7%", 7: "11.2%", 8: "10.8%", 9: "12.2%",
}


def _cha2ds2_vasc(v: dict) -> Result:
    age = v["age"]
    female = v["sex"] == "female"
    score, lines = _points([
        ("Congestive heart failure / LV dysfunction", v["chf"], 1),
        ("Hypertension", v["hypertension"], 1),
        ("Age ≥75", age >= 75, 2),
        ("Diabetes mellitus", v["diabetes"], 1),
        ("Prior stroke / TIA / thromboembolism", v["stroke_or_tia"], 2),
        ("Vascular disease (MI, PAD, aortic plaque)", v["vascular_disease"], 1),
        ("Age 65–74", 65 <= age < 75, 1),
        ("Female sex", female, 1),
    ])
    # Guideline thresholds are sex-specific: female sex alone does not qualify.
    non_sex = score - (1 if female else 0)
    if non_sex == 0:
        band = "No anticoagulation recommended."
    elif non_sex == 1:
        band = "Anticoagulation may be considered — shared decision-making."
    else:
        band = "Oral anticoagulation recommended."
    return Result(
        value=f"CHA₂DS₂-VASc {score}",
        interpretation=(
            f"{band} Estimated annual stroke risk "
            f"{_CHADSVASC_RISK.get(score, 'n/a')} untreated."
        ),
        breakdown=lines or ["No risk factors present."],
        caveats=[
            "Applies to non-valvular atrial fibrillation. Mechanical valves and "
            "moderate-to-severe mitral stenosis need anticoagulation regardless.",
            "Female sex is a risk modifier, not a standalone indication — the "
            "recommendation above uses the non-sex score.",
            "Pair with a bleeding assessment (HAS-BLED) before starting therapy.",
        ],
    )


def _has_bled(v: dict) -> Result:
    score, lines = _points([
        ("Uncontrolled hypertension (SBP >160)", v["hypertension"], 1),
        ("Abnormal renal function", v["abnormal_renal"], 1),
        ("Abnormal liver function", v["abnormal_liver"], 1),
        ("Prior stroke", v["stroke"], 1),
        ("Bleeding history or predisposition", v["bleeding_history"], 1),
        ("Labile INR", v["labile_inr"], 1),
        ("Age >65", v["age"] > 65, 1),
        ("Drugs predisposing to bleeding (antiplatelet, NSAID)", v["drugs"], 1),
        ("Alcohol ≥8 drinks/week", v["alcohol"], 1),
    ])
    if score <= 2:
        band = "Low to moderate bleeding risk."
    else:
        band = (
            "High bleeding risk (≥3) — this is a prompt to correct modifiable "
            "factors and review more often, not to withhold anticoagulation."
        )
    return Result(
        value=f"HAS-BLED {score}",
        interpretation=band,
        breakdown=lines or ["No risk factors present."],
        caveats=[
            "A high HAS-BLED score should not by itself rule out "
            "anticoagulation; stroke risk usually outweighs bleeding risk.",
            "Labile INR applies to warfarin only.",
        ],
    )


# Pooled Cohort Equations, Goff et al. Circulation 2013 (2013 ACC/AHA guideline
# on the assessment of cardiovascular risk). Coefficients per race/sex stratum:
# (ln_age, ln_age_sq, ln_tc, ln_age_ln_tc, ln_hdl, ln_age_ln_hdl,
#  ln_sbp_treated, ln_age_ln_sbp_treated, ln_sbp_untreated,
#  ln_age_ln_sbp_untreated, smoker, ln_age_smoker, diabetes, mean, survival)
_PCE = {
    ("white", "female"): (
        -29.799, 4.884, 13.540, -3.114, -13.578, 3.149,
        2.019, 0.0, 1.957, 0.0, 7.574, -1.665, 0.661, -29.18, 0.9665,
    ),
    ("black", "female"): (
        17.114, 0.0, 0.940, 0.0, -18.920, 4.475,
        29.291, -6.432, 27.820, -6.087, 0.691, 0.0, 0.874, 86.61, 0.9533,
    ),
    ("white", "male"): (
        12.344, 0.0, 11.853, -2.664, -7.990, 1.769,
        1.797, 0.0, 1.764, 0.0, 7.837, -1.795, 0.658, 61.18, 0.9144,
    ),
    ("black", "male"): (
        2.469, 0.0, 0.302, 0.0, -0.307, 0.0,
        1.916, 0.0, 1.809, 0.0, 0.549, 0.0, 0.645, 19.54, 0.8954,
    ),
}


def _ascvd(v: dict) -> Result:
    age, sex, race = v["age"], v["sex"], v["race"]
    stratum = ("black" if race == "black" else "white", sex)
    (
        b_age, b_age2, b_tc, b_age_tc, b_hdl, b_age_hdl,
        b_sbp_t, b_age_sbp_t, b_sbp_u, b_age_sbp_u,
        b_smoke, b_age_smoke, b_dm, mean, survival,
    ) = _PCE[stratum]

    ln_age = math.log(age)
    ln_tc = math.log(v["total_cholesterol_mg_dl"])
    ln_hdl = math.log(v["hdl_mg_dl"])
    ln_sbp = math.log(v["systolic_bp"])
    treated = v["on_bp_medication"]

    total = (
        b_age * ln_age
        + b_age2 * ln_age ** 2
        + b_tc * ln_tc
        + b_age_tc * ln_age * ln_tc
        + b_hdl * ln_hdl
        + b_age_hdl * ln_age * ln_hdl
        + (b_sbp_t * ln_sbp + b_age_sbp_t * ln_age * ln_sbp if treated
           else b_sbp_u * ln_sbp + b_age_sbp_u * ln_age * ln_sbp)
        + (b_smoke + b_age_smoke * ln_age if v["smoker"] else 0.0)
        + (b_dm if v["diabetes"] else 0.0)
    )
    risk = (1 - survival ** math.exp(total - mean)) * 100

    if risk < 5:
        band = "Low risk (<5%) — emphasise lifestyle."
    elif risk < 7.5:
        band = (
            "Borderline risk (5–7.5%) — consider a statin if risk enhancers "
            "are present."
        )
    elif risk < 20:
        band = (
            "Intermediate risk (7.5–20%) — moderate-intensity statin "
            "recommended after a risk discussion; coronary calcium scoring can "
            "refine the decision."
        )
    else:
        band = "High risk (≥20%) — high-intensity statin recommended."

    return Result(
        value=f"10-year ASCVD risk {risk:.1f}%",
        interpretation=band,
        breakdown=[f"Pooled Cohort Equations, {stratum[0]} {sex} stratum."],
        caveats=[
            "Validated for ages 40–79 without existing ASCVD and with LDL "
            "<190 mg/dL. Outside that range the estimate does not apply.",
            "The PCE use race as an input, which is a known limitation; the "
            "2023 AHA PREVENT equations replace race with kidney function and "
            "social factors and are increasingly preferred.",
            "The equations overestimate risk in some contemporary populations.",
        ],
    )


# --------------------------------------------------------------------------- #
# Infectious disease and pulmonary
# --------------------------------------------------------------------------- #
_CURB65_MORTALITY = {0: "0.6%", 1: "2.7%", 2: "6.8%", 3: "14%", 4: "27.8%", 5: "27.8%"}


def _curb65(v: dict) -> Result:
    score, lines = _points([
        ("Confusion (new disorientation)", v["confusion"], 1),
        ("Urea >7 mmol/L (BUN >19 mg/dL)", v["urea_over_7"], 1),
        ("Respiratory rate ≥30/min", v["resp_rate"] >= 30, 1),
        ("SBP <90 or DBP ≤60 mmHg", v["systolic_bp"] < 90 or v["diastolic_bp"] <= 60, 1),
        ("Age ≥65", v["age"] >= 65, 1),
    ])
    if score <= 1:
        band = "Low severity — outpatient treatment usually appropriate."
    elif score == 2:
        band = "Moderate severity — consider short inpatient stay or supervised outpatient care."
    else:
        band = "High severity — admit; assess for ICU care at 4–5."
    return Result(
        value=f"CURB-65 {score}",
        interpretation=f"{band} 30-day mortality ≈ {_CURB65_MORTALITY[score]}.",
        breakdown=lines or ["No severity criteria met."],
        caveats=[
            "Severity scores support but do not replace clinical judgement; "
            "hypoxaemia, comorbidity and social factors can justify admission "
            "at any score.",
        ],
    )


def _centor(v: dict) -> Result:
    age = v["age"]
    age_points = 1 if age < 15 else (0 if age < 45 else -1)
    score, lines = _points([
        ("Tonsillar exudate or swelling", v["tonsillar_exudate"], 1),
        ("Tender or swollen anterior cervical nodes", v["tender_nodes"], 1),
        ("Fever >38 °C by history", v["fever"], 1),
        ("Cough absent", not v["cough"], 1),
    ])
    score += age_points
    lines.append(
        f"{age_points:+d}  Age {age:.0f} "
        f"({'3–14' if age < 15 else '15–44' if age < 45 else '≥45'})"
    )
    if score <= 0:
        band = "Group A strep unlikely (~1–2.5%) — no testing or antibiotics."
    elif score == 1:
        band = "Low probability (~5–10%) — no testing or antibiotics."
    elif score <= 3:
        band = "Intermediate probability (~11–35%) — rapid antigen test, treat if positive."
    else:
        band = "Higher probability (~51%) — test and treat if positive."
    return Result(
        value=f"McIsaac-modified Centor score {score}",
        interpretation=band,
        breakdown=lines,
        caveats=[
            "US guidance (IDSA) recommends confirming with a rapid antigen test "
            "or culture rather than treating empirically at any score.",
            "Does not apply under age 3.",
        ],
    )


def _wells_pe(v: dict) -> Result:
    score, lines = _points([
        ("Clinical signs and symptoms of DVT", v["dvt_signs"], 3),
        ("PE is the most likely diagnosis", v["pe_most_likely"], 3),
        ("Heart rate >100/min", v["heart_rate"] > 100, 1.5),
        ("Immobilisation ≥3 days or surgery in past 4 weeks", v["immobilization_or_surgery"], 1.5),
        ("Previous objectively diagnosed PE or DVT", v["previous_pe_dvt"], 1.5),
        ("Haemoptysis", v["hemoptysis"], 1),
        ("Malignancy treated within 6 months or palliative", v["malignancy"], 1),
    ])
    if score <= 4:
        band = (
            "PE unlikely (≤4) — a negative D-dimer excludes PE without imaging."
        )
    else:
        band = "PE likely (>4) — proceed to CT pulmonary angiography."
    return Result(
        value=f"Wells score for PE {score:g}",
        interpretation=band,
        breakdown=lines or ["No criteria met."],
        caveats=[
            "The two-tier cutoff shown here (4) is the common form; a "
            "three-tier version uses 2 and 6.",
            "In patients under 50 with low pretest probability, PERC can rule "
            "out PE without a D-dimer.",
        ],
    )


def _wells_dvt(v: dict) -> Result:
    score, lines = _points([
        ("Active cancer (treatment within 6 months or palliative)", v["active_cancer"], 1),
        ("Paralysis, paresis or recent cast immobilisation", v["paralysis_or_cast"], 1),
        ("Bedridden ≥3 days or major surgery within 12 weeks", v["bedridden_or_surgery"], 1),
        ("Localised tenderness along the deep venous system", v["localized_tenderness"], 1),
        ("Entire leg swollen", v["entire_leg_swollen"], 1),
        ("Calf swelling >3 cm vs. asymptomatic side", v["calf_swelling"], 1),
        ("Pitting oedema confined to the symptomatic leg", v["pitting_edema"], 1),
        ("Collateral superficial non-varicose veins", v["collateral_veins"], 1),
        ("Previously documented DVT", v["previous_dvt"], 1),
    ])
    if v["alternative_diagnosis_likely"]:
        score -= 2
        lines.append("−2  Alternative diagnosis at least as likely as DVT")
    if score >= 2:
        band = "DVT likely (≥2) — proceed to compression ultrasound."
    else:
        band = "DVT unlikely (<2) — a negative D-dimer excludes DVT."
    return Result(
        value=f"Wells score for DVT {score}",
        interpretation=band,
        breakdown=lines or ["No criteria met."],
    )


# --------------------------------------------------------------------------- #
# Psychiatry
# --------------------------------------------------------------------------- #
_PHQ9_ITEMS = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling/staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself / feeling like a failure",
    "Trouble concentrating",
    "Moving or speaking slowly, or being restless",
    "Thoughts of being better off dead or of hurting yourself",
]


def _phq9(v: dict) -> Result:
    items = [v[f"q{i}"] for i in range(1, 10)]
    score = int(sum(items))
    for cutoff, band in (
        (5, "None or minimal depression"),
        (10, "Mild depression"),
        (15, "Moderate depression"),
        (20, "Moderately severe depression"),
        (28, "Severe depression"),
    ):
        if score < cutoff:
            severity = band
            break
    guidance = {
        "None or minimal depression": "No treatment indicated on this score alone.",
        "Mild depression": "Watchful waiting; repeat the PHQ-9 at follow-up.",
        "Moderate depression": "Consider an antidepressant, psychotherapy, or both.",
        "Moderately severe depression": "Active treatment with medication and/or psychotherapy.",
        "Severe depression": (
            "Start medication and refer for psychotherapy or specialist care."
        ),
    }[severity]
    caveats = [
        "A screening instrument, not a diagnosis — confirm against DSM-5 "
        "criteria in a clinical interview.",
        "Item 9 screens for suicidal ideation. Any score above 0 on item 9 "
        "requires immediate risk assessment regardless of the total.",
    ]
    if v["q9"] > 0:
        caveats.insert(
            0,
            "ITEM 9 IS POSITIVE — assess suicide risk now, independent of the "
            "total score.",
        )
    return Result(
        value=f"PHQ-9 total {score} / 27",
        interpretation=f"{severity}. {guidance}",
        breakdown=[
            f"{n:>2}. {text}: {int(val)}"
            for n, (text, val) in enumerate(zip(_PHQ9_ITEMS, items), 1)
        ],
        caveats=caveats,
    )


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
_SEX = Input("sex", "choice", "Patient sex", choices=("male", "female"))
_AGE = Input("age", "number", "Age", unit="years", lo=0, hi=120)


CALCULATORS: dict[str, Calculator] = {
    c.key: c
    for c in [
        Calculator(
            key="bmi",
            name="Body mass index",
            use="Weight classification and obesity-pharmacotherapy eligibility",
            reference="WHO Technical Report Series 894 (2000)",
            url="https://www.mdcalc.com/calc/3971/body-mass-index-bmi-body-surface-area-bsa",
            inputs=(
                Input("weight_kg", "number", "Body weight", unit="kg", lo=1, hi=500),
                Input("height_cm", "number", "Height", unit="cm", lo=30, hi=260),
            ),
            compute=_bmi,
        ),
        Calculator(
            key="cockcroft_gault",
            name="Creatinine clearance (Cockcroft-Gault)",
            use="Renal drug dosing — the reference equation for dose adjustment",
            reference="Cockcroft DW, Gault MH. Nephron. 1976;16(1):31-41",
            url="https://www.mdcalc.com/calc/43/creatinine-clearance-cockcroft-gault-equation",
            inputs=(
                _AGE, _SEX,
                Input("weight_kg", "number", "Body weight", unit="kg", lo=1, hi=500),
                Input("creatinine_mg_dl", "number", "Serum creatinine",
                      unit="mg/dL", lo=0.1, hi=25),
            ),
            compute=_cockcroft_gault,
        ),
        Calculator(
            key="ckd_epi",
            name="eGFR (CKD-EPI 2021, race-free)",
            use="Staging chronic kidney disease",
            reference="Inker LA et al. N Engl J Med. 2021;385:1737-1749",
            url="https://www.mdcalc.com/calc/3939/ckd-epi-equations-glomerular-filtration-rate-gfr",
            inputs=(
                _AGE, _SEX,
                Input("creatinine_mg_dl", "number", "Serum creatinine",
                      unit="mg/dL", lo=0.1, hi=25),
            ),
            compute=_ckd_epi_2021,
        ),
        Calculator(
            key="fib4",
            name="FIB-4 index for hepatic fibrosis",
            use="Non-invasive triage for advanced fibrosis in MASLD/hepatitis",
            reference="Sterling RK et al. Hepatology. 2006;43(6):1317-1325",
            url="https://www.mdcalc.com/calc/2200/fibrosis-4-fib-4-index-liver-fibrosis",
            inputs=(
                _AGE,
                Input("ast_u_l", "number", "AST", unit="U/L", lo=1, hi=5000),
                Input("alt_u_l", "number", "ALT", unit="U/L", lo=1, hi=5000),
                Input("platelets_10e9_l", "number", "Platelet count",
                      unit="×10⁹/L", lo=1, hi=2000),
            ),
            compute=_fib4,
        ),
        Calculator(
            key="cha2ds2_vasc",
            name="CHA₂DS₂-VASc stroke risk in atrial fibrillation",
            use="Deciding whether to anticoagulate in non-valvular AF",
            reference="Lip GYH et al. Chest. 2010;137(2):263-272; risk rates from "
                      "Friberg L et al. Eur Heart J. 2012;33(12):1500-1510",
            url="https://www.mdcalc.com/calc/801/cha2ds2-vasc-score-atrial-fibrillation-stroke-risk",
            inputs=(
                _AGE, _SEX,
                Input("chf", "bool", "Congestive heart failure or LV dysfunction"),
                Input("hypertension", "bool", "Hypertension (or on treatment)"),
                Input("diabetes", "bool", "Diabetes mellitus"),
                Input("stroke_or_tia", "bool", "Prior stroke, TIA or thromboembolism"),
                Input("vascular_disease", "bool",
                      "Vascular disease: prior MI, peripheral arterial disease or aortic plaque"),
            ),
            compute=_cha2ds2_vasc,
        ),
        Calculator(
            key="has_bled",
            name="HAS-BLED major bleeding risk",
            use="Bleeding risk on anticoagulation — pairs with CHA₂DS₂-VASc",
            reference="Pisters R et al. Chest. 2010;138(5):1093-1100",
            url="https://www.mdcalc.com/calc/807/has-bled-score-major-bleeding-risk",
            inputs=(
                _AGE,
                Input("hypertension", "bool", "Uncontrolled hypertension, SBP >160 mmHg"),
                Input("abnormal_renal", "bool",
                      "Abnormal renal function: dialysis, transplant, or creatinine >2.26 mg/dL"),
                Input("abnormal_liver", "bool",
                      "Abnormal liver function: cirrhosis, bilirubin >2× or transaminases >3× normal"),
                Input("stroke", "bool", "Prior stroke"),
                Input("bleeding_history", "bool",
                      "Prior major bleeding or predisposition (e.g. anaemia)"),
                Input("labile_inr", "bool", "Labile INR, time in range <60% (warfarin only)"),
                Input("drugs", "bool", "Antiplatelet agents or NSAIDs concurrently"),
                Input("alcohol", "bool", "Alcohol ≥8 drinks per week"),
            ),
            compute=_has_bled,
        ),
        Calculator(
            key="ascvd",
            name="10-year ASCVD risk (Pooled Cohort Equations)",
            use="Primary-prevention statin decisions",
            reference="Goff DC et al. Circulation. 2014;129(25 Suppl 2):S49-73",
            url="https://www.mdcalc.com/calc/3398/ascvd-atherosclerotic-cardiovascular-disease-2013-risk-calculator-aha-acc",
            inputs=(
                Input("age", "number", "Age (validated 40–79)", unit="years", lo=20, hi=100),
                _SEX,
                Input("race", "choice",
                      "Race stratum used by the equations",
                      choices=("white", "black", "other")),
                Input("total_cholesterol_mg_dl", "number", "Total cholesterol",
                      unit="mg/dL", lo=100, hi=450),
                Input("hdl_mg_dl", "number", "HDL cholesterol", unit="mg/dL", lo=15, hi=150),
                Input("systolic_bp", "number", "Systolic blood pressure",
                      unit="mmHg", lo=80, hi=250),
                Input("on_bp_medication", "bool", "Currently on antihypertensive treatment"),
                Input("smoker", "bool", "Current smoker"),
                Input("diabetes", "bool", "Diabetes mellitus"),
            ),
            compute=_ascvd,
        ),
        Calculator(
            key="curb65",
            name="CURB-65 pneumonia severity",
            use="Deciding inpatient vs. outpatient care in community-acquired pneumonia",
            reference="Lim WS et al. Thorax. 2003;58(5):377-382",
            url="https://www.mdcalc.com/calc/324/curb-65-score-pneumonia-severity",
            inputs=(
                _AGE,
                Input("confusion", "bool", "New-onset confusion or disorientation"),
                Input("urea_over_7", "bool",
                      "Blood urea >7 mmol/L (BUN >19 mg/dL)"),
                Input("resp_rate", "number", "Respiratory rate", unit="breaths/min", lo=0, hi=80),
                Input("systolic_bp", "number", "Systolic blood pressure", unit="mmHg", lo=0, hi=300),
                Input("diastolic_bp", "number", "Diastolic blood pressure", unit="mmHg", lo=0, hi=200),
            ),
            compute=_curb65,
        ),
        Calculator(
            key="centor",
            name="Centor score (McIsaac-modified) for strep pharyngitis",
            use="Whether to test or treat a sore throat",
            reference="McIsaac WJ et al. CMAJ. 1998;158(1):75-83",
            url="https://www.mdcalc.com/calc/104/centor-score-modified-mcisaac-strep-pharyngitis",
            inputs=(
                Input("age", "number", "Age (score not validated under 3)",
                      unit="years", lo=0, hi=120),
                Input("tonsillar_exudate", "bool", "Tonsillar exudate or swelling"),
                Input("tender_nodes", "bool", "Tender or swollen anterior cervical nodes"),
                Input("fever", "bool", "Temperature >38 °C by history"),
                Input("cough", "bool", "Cough present"),
            ),
            compute=_centor,
        ),
        Calculator(
            key="wells_pe",
            name="Wells criteria for pulmonary embolism",
            use="Pretest probability of PE, gating D-dimer vs. CT angiography",
            reference="Wells PS et al. Thromb Haemost. 2000;83(3):416-420",
            url="https://www.mdcalc.com/calc/115/wells-criteria-pulmonary-embolism",
            inputs=(
                Input("dvt_signs", "bool", "Clinical signs and symptoms of DVT"),
                Input("pe_most_likely", "bool", "PE is the most likely diagnosis"),
                Input("heart_rate", "number", "Heart rate", unit="bpm", lo=0, hi=300),
                Input("immobilization_or_surgery", "bool",
                      "Immobilisation ≥3 days or surgery within 4 weeks"),
                Input("previous_pe_dvt", "bool", "Previously diagnosed PE or DVT"),
                Input("hemoptysis", "bool", "Haemoptysis"),
                Input("malignancy", "bool", "Malignancy treated within 6 months or palliative"),
            ),
            compute=_wells_pe,
        ),
        Calculator(
            key="wells_dvt",
            name="Wells criteria for deep vein thrombosis",
            use="Pretest probability of DVT, gating D-dimer vs. ultrasound",
            reference="Wells PS et al. Lancet. 1997;350(9094):1795-1798",
            url="https://www.mdcalc.com/calc/362/wells-criteria-dvt",
            inputs=(
                Input("active_cancer", "bool", "Active cancer within 6 months or palliative"),
                Input("paralysis_or_cast", "bool",
                      "Paralysis, paresis or recent plaster immobilisation of the leg"),
                Input("bedridden_or_surgery", "bool",
                      "Bedridden ≥3 days or major surgery within 12 weeks"),
                Input("localized_tenderness", "bool",
                      "Localised tenderness along the deep venous system"),
                Input("entire_leg_swollen", "bool", "Entire leg swollen"),
                Input("calf_swelling", "bool",
                      "Calf swelling >3 cm vs. the asymptomatic leg"),
                Input("pitting_edema", "bool", "Pitting oedema confined to the symptomatic leg"),
                Input("collateral_veins", "bool", "Collateral superficial non-varicose veins"),
                Input("previous_dvt", "bool", "Previously documented DVT"),
                Input("alternative_diagnosis_likely", "bool",
                      "An alternative diagnosis is at least as likely (subtracts 2)"),
            ),
            compute=_wells_dvt,
        ),
        Calculator(
            key="phq9",
            name="PHQ-9 depression severity",
            use="Screening for and grading depression severity",
            reference="Kroenke K, Spitzer RL, Williams JB. J Gen Intern Med. 2001;16(9):606-613",
            url="https://www.mdcalc.com/calc/1725/phq9-patient-health-questionnaire9",
            inputs=tuple(
                Input(f"q{i}", "number", f"{text} (0 not at all – 3 nearly every day)",
                      lo=0, hi=3)
                for i, text in enumerate(_PHQ9_ITEMS, 1)
            ),
            compute=_phq9,
        ),
    ]
}


def run(name: str, inputs: dict) -> Result:
    """Look up a calculator by key, coerce its inputs, and compute."""
    key = (name or "").strip().lower().replace("-", "_").replace(" ", "_")
    calc = CALCULATORS.get(key)
    if calc is None:
        raise CalculatorError(
            f"unknown calculator {name!r}. Available: "
            + ", ".join(sorted(CALCULATORS))
        )
    return calc.compute(coerce(calc, inputs))


__all__ = ["CALCULATORS", "Calculator", "Input", "Result", "CalculatorError", "run", "coerce"]
