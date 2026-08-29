"""
Generate a realistic synthetic student performance dataset.
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42
NUM_STUDENTS = 1200
OUTPUT_PATH = Path(__file__).parent / "data" / "student_data.csv"


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def generate_student_record(rng: np.random.Generator) -> dict:
    """Generate one student record with realistic feature relationships."""
    attendance = rng.uniform(55, 100)
    study_hours = rng.uniform(0.5, 8)
    previous_score = rng.uniform(35, 98)
    assignment_score = rng.uniform(30, 100)
    midterm_score = rng.uniform(30, 100)
    sleep_hours = rng.normal(7.0, 1.2)
    sleep_hours = _clip(sleep_hours, 4, 10)
    class_participation = rng.integers(1, 11)
    extracurricular_hours = rng.uniform(0, 12)
    internet_access = rng.choice(["Yes", "No"], p=[0.88, 0.12])
    assignment_completion_rate = rng.uniform(40, 100)

    # Base score influenced by academic and behavioral factors
    base_score = (
        0.18 * attendance
        + 3.2 * study_hours
        + 0.22 * previous_score
        + 0.20 * assignment_score
        + 0.24 * midterm_score
        + 0.35 * class_participation
        + 0.15 * assignment_completion_rate
        + rng.normal(0, 4.5)
    )

    # Sleep penalty for very low sleep
    if sleep_hours < 5.5:
        base_score -= rng.uniform(3, 10)
    elif sleep_hours > 8.5:
        base_score -= rng.uniform(0, 3)

    # Slight penalty for no internet access (resource limitation)
    if internet_access == "No":
        base_score -= rng.uniform(1, 5)

    # Moderate extracurricular balance effect
    if extracurricular_hours > 10:
        base_score -= rng.uniform(0, 4)

    final_score = _clip(base_score, 0, 100)

    return {
        "attendance_percentage": round(attendance, 1),
        "study_hours_per_day": round(study_hours, 1),
        "previous_score": round(previous_score, 1),
        "assignment_score": round(assignment_score, 1),
        "midterm_score": round(midterm_score, 1),
        "sleep_hours": round(sleep_hours, 1),
        "class_participation": int(class_participation),
        "extracurricular_hours": round(extracurricular_hours, 1),
        "internet_access": internet_access,
        "assignment_completion_rate": round(assignment_completion_rate, 1),
        "final_score": round(final_score, 1),
    }


def generate_dataset(num_students: int = NUM_STUDENTS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate the full synthetic dataset."""
    rng = np.random.default_rng(seed)
    records = [generate_student_record(rng) for _ in range(num_students)]
    return pd.DataFrame(records)


def main() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Generated {len(df)} student records.")
    print(f"Saved dataset to: {OUTPUT_PATH}")
    print("\nDataset summary:")
    print(df.describe().round(2))


if __name__ == "__main__":
    main()
