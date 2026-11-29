"""Build the fictional Quillbrook Labs handbook (v2024 and v2025) as DOCX files.

Quillbrook Labs is a made-up company. Its facts do not exist in any LLM's
training data, so the model can only answer from retrieved context. This makes
the faithfulness and unanswerable questions in evals/dataset.json honest.

The two versions share most text but differ in a few facts (remote days, leave,
notice period, stipends, reporting deadline). Questions about these facts test
whether retrieval returns the correct version.

The content below is the source of truth. The DOCX files are generated, not
committed. Only paragraphs are used, because the Nexus DOCX parser reads
paragraphs and skips tables.

Usage:
    python evals/build_handbook.py
"""
from __future__ import annotations

from pathlib import Path

import docx

OWN_DIR = Path(__file__).resolve().parent / "docs" / "own"

# Each value is either one string (same in both versions) or a dict with the
# text for each version.
VERSIONS = ("2024", "2025")


def _v(v2024: str, v2025: str) -> dict[str, str]:
    return {"2024": v2024, "2025": v2025}


SECTIONS: list[tuple[str, list]] = [
    (
        "1. About this handbook",
        [
            "This is a fictional document created for evaluating a retrieval system. "
            "Quillbrook Labs is not a real company.",
            _v(
                "This is the Quillbrook Labs Employee Handbook, version 2024. "
                "It applies from 1 January 2024 until it is replaced.",
                "This is the Quillbrook Labs Employee Handbook, version 2025. "
                "It applies from 1 January 2025 and replaces the 2024 handbook.",
            ),
            "Quillbrook Labs designs and sells desk lighting and small office equipment. "
            "The company has offices in Ghent and Tallinn. Questions about this handbook go "
            "to the People Operations team through the #people-ops channel.",
        ],
    ),
    (
        "2. Working hours and remote work",
        [
            _v(
                "Core hours are 10:00 to 15:00 local office time. During core hours, every "
                "employee must be reachable for meetings.",
                "Core hours are 11:00 to 16:00 local office time. During core hours, every "
                "employee must be reachable for meetings.",
            ),
            _v(
                "Employees may work remotely for up to 2 days per week. Remote days must be "
                "agreed with the team lead one week in advance.",
                "Employees may work remotely for up to 3 days per week. Remote days must be "
                "agreed with the team lead one week in advance.",
            ),
            "Working from another country is allowed for at most 20 working days per "
            "calendar year and needs written approval from People Operations.",
        ],
    ),
    (
        "3. Leave",
        [
            _v(
                "Full-time employees receive 22 days of paid annual leave per calendar year.",
                "Full-time employees receive 24 days of paid annual leave per calendar year.",
            ),
            "Up to 5 unused leave days may be carried over to the next year. Carried-over "
            "days must be used before 31 March, or they expire.",
            _v(
                "Employees receive 10 days of paid sick leave per year. A doctor's note is "
                "required when an absence lasts more than 3 consecutive working days.",
                "Employees receive 10 days of paid sick leave per year. A doctor's note is "
                "required when an absence lasts more than 2 consecutive working days.",
            ),
            _v(
                "Parental leave is 16 weeks at full pay for every new parent, regardless of "
                "gender. It can be taken in up to two blocks within 12 months of the birth "
                "or adoption.",
                "Parental leave is 20 weeks at full pay for every new parent, regardless of "
                "gender. It can be taken in up to two blocks within 12 months of the birth "
                "or adoption.",
            ),
        ],
    ),
    (
        "4. Probation and notice period",
        [
            "New employees have a probation period of 90 days. During probation, either "
            "side can end the contract with 7 days of notice.",
            _v(
                "After probation, the notice period is 30 days for all employees.",
                "After probation, the notice period is 45 days for individual contributors "
                "and 60 days for people managers.",
            ),
            "Notice must be given in writing to the team lead and to People Operations.",
        ],
    ),
    (
        "5. Expenses and travel",
        [
            "Business expenses are claimed with form EXP-7 in the finance portal. Claims "
            "must be submitted within 30 days of the expense. A receipt is required for "
            "every item above 25 EUR.",
            _v(
                "The daily meal allowance during business travel is 40 EUR for domestic "
                "trips and 60 EUR for international trips.",
                "The daily meal allowance during business travel is 45 EUR for domestic "
                "trips and 65 EUR for international trips.",
            ),
            "Team leads approve claims up to 500 EUR. Claims above 500 EUR also need "
            "approval from the Finance Director.",
            "Train travel is required for trips under 500 km. Flights for shorter trips "
            "need an exception from the Finance Director.",
        ],
    ),
    (
        "6. Equipment and home office",
        [
            "Every employee receives a company laptop. Laptops are replaced every 36 months, "
            "or earlier if they fail and cannot be repaired.",
            _v(
                "New employees receive a one-time home office stipend of 300 EUR for a "
                "chair, desk, or monitor.",
                "New employees receive a one-time home office stipend of 400 EUR for a "
                "chair, desk, or monitor. In addition, every employee receives an internet "
                "allowance of 20 EUR per month.",
            ),
        ],
    ),
    (
        "7. Information security",
        [
            "The information security policy has the ID SEC-112. All employees must read "
            "it during their first week.",
            "Passwords must have at least 14 characters. Multi-factor authentication with "
            "the company hardware key, called the QB-Key, is mandatory for email, the "
            "finance portal, and source code repositories.",
            _v(
                "Security incidents, such as a lost laptop or a suspicious email, must be "
                "reported to the security desk within 4 hours through the #sec-desk channel.",
                "Security incidents, such as a lost laptop or a suspicious email, must be "
                "reported to the security desk within 2 hours through the #sec-desk channel.",
            ),
            "Customer data must never be stored on personal devices or personal cloud "
            "accounts.",
        ],
    ),
    (
        "8. Learning and development",
        [
            _v(
                "Each employee has a learning budget of 1,200 EUR per year for courses, "
                "books, and certifications.",
                "Each employee has a learning budget of 1,500 EUR per year for courses, "
                "books, and certifications.",
            ),
            "Conference attendance is paid from the learning budget and must be approved "
            "by the team lead at least 6 weeks before the event.",
        ],
    ),
    (
        "9. Employee product discount",
        [
            "Employees get a 30 percent discount on products in the Quillbrook Labs product "
            "catalog (product_catalog.csv) that have the status active. The discount is "
            "limited to 3 units per product SKU per calendar year.",
            "Discounted products are for personal use and must not be resold.",
        ],
    ),
]


def build(version: str) -> Path:
    document = docx.Document()
    document.add_heading(f"Quillbrook Labs Employee Handbook {version}", level=0)
    for heading, paragraphs in SECTIONS:
        document.add_heading(heading, level=1)
        for paragraph in paragraphs:
            text = paragraph[version] if isinstance(paragraph, dict) else paragraph
            document.add_paragraph(text)
    target = OWN_DIR / f"quillbrook_handbook_{version}.docx"
    document.save(target)
    return target


def main() -> None:
    OWN_DIR.mkdir(parents=True, exist_ok=True)
    for version in VERSIONS:
        print(f"wrote {build(version)}")


if __name__ == "__main__":
    main()
