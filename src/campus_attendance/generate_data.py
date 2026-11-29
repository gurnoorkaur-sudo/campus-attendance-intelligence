"""Deterministic synthetic campus data generator.

Everything in this project comes from this file. A latent engagement score drives
attendance, LMS activity, marks and support friction, while a separate pre-cutoff
"shock" creates a learnable decline for a minority of students. No real student,
institution or record is used.

Outputs (all under ``data/raw``):

* ``students.csv``
* ``courses.csv``
* ``attendance_events.csv``
* ``web_sessions.json`` (nested REST payload)
* ``counseling_notes.csv``
* ``exam_marks.csv``
* ``_ground_truth.csv`` (git-ignored; verification only, never read by features)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, load_config
from .logging_utils import get_logger

LOGGER = get_logger(__name__)

FIRST_NAMES = [
    "Aarav", "Diya", "Rohan", "Meera", "Kabir", "Ananya", "Vikram", "Isha",
    "Nikhil", "Sanya", "Arjun", "Nisha", "Dev", "Priya", "Karan", "Riya",
    "Aditya", "Neha", "Sahil", "Pooja", "Varun", "Anjali", "Manav", "Tara",
]
LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Rao", "Iyer", "Nair", "Kulkarni", "Joshi",
    "Mehta", "Reddy", "Gupta", "Das", "Bose", "Hegde", "Singh", "Chauhan",
]
PROGRAMS = ["Computer Science", "Business", "Mechanical", "Electronics", "Arts", "Commerce"]
GUARDIAN_EDUCATION = ["School", "Graduate", "Postgraduate", "Unknown"]
DEPARTMENTS = {
    "Computer Science": "CSE",
    "Business": "BBA",
    "Mechanical": "MEC",
    "Electronics": "ECE",
    "Arts": "ART",
    "Commerce": "COM",
}
NOTE_TEMPLATES = {
    "Academic": [
        "Struggling with {topic} assignments and weekly quizzes.",
        "Asked for extra practice problems before the next internal test.",
        "Needs a study plan for {topic}; attendance has slipped recently.",
    ],
    "Personal": [
        "Discussed time management and a family commitment.",
        "Requested a short extension due to personal circumstances.",
        "Feeling overwhelmed by the workload this term.",
    ],
    "Health": [
        "Reported a recurring health issue affecting morning classes.",
        "Requested a seating adjustment after an illness.",
        "Discussed fatigue and sleep schedule with the advisor.",
    ],
    "Financial": [
        "Asked about fee payment options and scholarship renewal.",
        "Concerned about course material costs this semester.",
        "Needs guidance on education loan documentation.",
    ],
}
TOPICS = ["statistics", "programming", "accounting", "thermodynamics", "writing", "economics"]


def _mixed_date(value: pd.Timestamp, style: int) -> str:
    """Render one timestamp in one of four realistic source formats."""
    if style == 0:
        return value.strftime("%Y-%m-%d")
    if style == 1:
        return value.strftime("%d-%m-%Y")
    if style == 2:
        return value.strftime("%d %b %Y")
    return value.strftime("%Y/%m/%d %H:%M")


def _inject_duplicates(frame: pd.DataFrame, fraction: float, rng: np.random.Generator) -> pd.DataFrame:
    if fraction <= 0 or frame.empty:
        return frame
    size = max(1, int(len(frame) * fraction))
    sample = frame.iloc[rng.choice(len(frame), size=size, replace=False)]
    return pd.concat([frame, sample], ignore_index=True)


def _make_courses(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for department, code in DEPARTMENTS.items():
        for number in range(1, 16):
            rows.append(
                {
                    "course_id": f"{code}-{number:02d}",
                    "course_name": f"{department} Foundations {number}",
                    "department": department,
                    "credits": int(rng.choice([2, 3, 3, 4])),
                    "instructor": f"Faculty {chr(65 + number % 26)}{number:02d}",
                    "schedule_days": str(rng.choice(["Mon/Wed", "Tue/Thu", "Mon/Wed/Fri", "Tue/Thu/Sat"])),
                }
            )
    return pd.DataFrame(rows)


def _attendance_status(draw: np.ndarray, p: float) -> np.ndarray:
    return np.where(
        draw < p,
        "Present",
        np.where(draw < p + 0.08, "Late", np.where(draw < p + 0.13, "Excused", "Absent")),
    )


def generate(
    cfg: Config | None = None,
    *,
    n_students: int | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Generate all raw extracts and return their paths."""
    cfg = cfg or load_config()
    rng = np.random.default_rng(cfg.seed)
    n = int(n_students or cfg.get("project.n_students", 5000))
    raw_dir = Path(output_dir) if output_dir else cfg.path("raw", create=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    cutoff = pd.Timestamp(cfg.cutoff_date)
    launch = pd.Timestamp(cfg.get("project.launch_date", "2023-06-01"))
    horizon = cutoff + pd.Timedelta(days=int(cfg.get("project.label_window_days", 30)))
    threshold = float(cfg.get("project.attendance_threshold", 0.75))

    LOGGER.info("generating %d synthetic students (seed=%d)", n, cfg.seed)

    # ---------------------------------------------------------------- students
    enrollment_days = rng.integers(0, max(1, (cutoff - pd.Timedelta(days=35) - launch).days), size=n)
    enrollment = launch + pd.to_timedelta(enrollment_days, unit="D")
    engagement = rng.beta(2.0, 2.5, size=n)
    shock = rng.binomial(1, 0.08, size=n)
    base_present = np.clip(0.54 + 0.42 * engagement - 0.32 * shock, 0.22, 0.96)

    first = np.array(FIRST_NAMES)[rng.integers(0, len(FIRST_NAMES), n)]
    last = np.array(LAST_NAMES)[rng.integers(0, len(LAST_NAMES), n)]
    program = np.array(PROGRAMS)[rng.integers(0, len(PROGRAMS), n)]
    commute = np.clip(rng.lognormal(mean=1.4, sigma=0.75, size=n), 0.4, 95)
    hostel_p = np.clip(0.55 - commute / 180 + 0.08 * engagement, 0.05, 0.85)
    students = pd.DataFrame(
        {
            "student_id": [f"STU{i:05d}" for i in range(1, n + 1)],
            "first_name": first,
            "last_name": last,
            "email": [
                f"{f.lower()}.{l.lower()}{i:05d}@campus.example.edu"
                for i, (f, l) in enumerate(zip(first, last), 1)
            ],
            "enrollment_date": enrollment.strftime("%Y-%m-%d"),
            "program": program,
            "year_of_study": rng.integers(1, 5, size=n),
            "hostel_resident": rng.binomial(1, hostel_p),
            "commute_km": np.round(commute, 1),
            "prior_gpa": np.round(np.clip(5.4 + 2.6 * engagement + rng.normal(0, 0.55, n), 3, 10), 2),
            "scholarship": rng.binomial(1, np.clip(0.08 + 0.28 * engagement, 0, 1)),
            "guardian_education": np.array(GUARDIAN_EDUCATION)[rng.integers(0, len(GUARDIAN_EDUCATION), n)],
            # Post-outcome traps: auditable but forbidden in the feature matrix.
            "final_attendance_rate": np.round(np.clip(base_present + rng.normal(0, 0.05, n), 0, 1), 3),
            "disciplinary_action": np.where(shock == 1, "Warning", "None"),
            "withdrawal_status": np.where(rng.random(n) < 0.02 * (1 - engagement), "Withdrawn", "Active"),
            "advisor_outcome": np.where(engagement > 0.5, "Progressed", "Counselled"),
        }
    )

    idx = rng.choice(n, size=max(1, int(n * 0.015)), replace=False)
    students = pd.concat([students, students.iloc[idx]], ignore_index=True)
    students = students.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    bad_email = rng.random(len(students)) < 0.04
    students.loc[bad_email, "email"] = students.loc[bad_email, "email"].str.upper().str.replace("@", "", regex=False)
    bad_commute = rng.random(len(students)) < 0.012
    students.loc[bad_commute, "commute_km"] = 999
    bad_gpa = rng.random(len(students)) < 0.012
    students.loc[bad_gpa, "prior_gpa"] = 99
    bad_program = rng.random(len(students)) < 0.08
    students.loc[bad_program, "program"] = students.loc[bad_program, "program"].str.lower()
    bad_guardian = rng.random(len(students)) < 0.02
    students.loc[bad_guardian, "guardian_education"] = "OTHER"
    bad_hostel = rng.random(len(students)) < 0.03
    students["hostel_resident"] = students["hostel_resident"].astype(object)
    students.loc[bad_hostel, "hostel_resident"] = np.where(rng.random(bad_hostel.sum()) < 0.5, "Y", "N")
    bad_enroll = rng.random(len(students)) < 0.18
    students.loc[bad_enroll, "enrollment_date"] = [
        _mixed_date(pd.Timestamp(v), int(rng.integers(1, 4)))
        for v in students.loc[bad_enroll, "enrollment_date"]
    ]

    courses = _make_courses(rng)
    course_pool = {
        dept: courses.loc[courses["department"] == dept, "course_id"].tolist() for dept in PROGRAMS
    }

    # ------------------------------------------------------ attendance events
    event_sids: list[np.ndarray] = []
    event_dates: list[pd.DatetimeIndex] = []
    event_courses: list[np.ndarray] = []
    event_status: list[np.ndarray] = []
    event_entry: list[np.ndarray] = []
    event_hours: list[np.ndarray] = []
    truth_rows: list[dict[str, object]] = []

    for i in range(n):
        sid = f"STU{i + 1:05d}"
        enroll_ts = pd.Timestamp(enrollment[i])
        history_dates = pd.date_range(enroll_ts, cutoff, freq="7D")
        second = rng.random(len(history_dates)) < 0.30
        dates = np.repeat(history_dates.to_numpy(), np.where(second, 2, 1))
        pool = np.array(course_pool[program[i]])
        event_sids.append(np.full(len(dates), sid))
        event_dates.append(pd.DatetimeIndex(dates))
        event_courses.append(rng.choice(pool, size=len(dates)))
        status = _attendance_status(rng.random(len(dates)), float(base_present[i]))
        event_status.append(status)
        event_entry.append(
            np.where(
                status == "Present",
                np.clip(rng.normal(2, 5, len(dates)), -10, 35),
                np.where(status == "Late", np.clip(rng.normal(18, 6, len(dates)), 5, 60), np.nan),
            )
        )
        event_hours.append(rng.choice([1, 1, 2], size=len(dates)))

        # Future window: four weekly sessions after the cutoff, used ONLY for labels.
        future_dates = cutoff + pd.to_timedelta([7, 14, 21, 28], unit="D")
        future_status = _attendance_status(rng.random(4), float(np.clip(base_present[i] + 0.02, 0.2, 0.98)))
        event_sids.append(np.full(4, sid))
        event_dates.append(future_dates)
        event_courses.append(rng.choice(pool, size=4))
        event_status.append(future_status)
        event_entry.append(
            np.where(
                future_status == "Present",
                np.clip(rng.normal(2, 5, 4), -10, 35),
                np.where(future_status == "Late", np.clip(rng.normal(18, 6, 4), 5, 60), np.nan),
            )
        )
        event_hours.append(rng.choice([1, 1, 2], size=4))
        attended = 1.0 - float((future_status == "Absent").mean())
        truth_rows.append(
            {
                "student_id": sid,
                "future_attendance_rate": round(attended, 3),
                "at_risk": int(attended < threshold),
                "latent_engagement": round(float(engagement[i]), 4),
                "pre_cutoff_shock": int(shock[i]),
            }
        )

    attendance = pd.DataFrame(
        {
            "student_id": np.concatenate(event_sids),
            "course_id": np.concatenate(event_courses),
            "class_date": np.concatenate(event_dates).astype(str),
            "status": np.concatenate(event_status),
            "entry_minute": np.round(np.concatenate(event_entry), 1),
            "session_hours": np.concatenate(event_hours),
        }
    )
    attendance.insert(0, "event_id", [f"EVT{i:07d}" for i in range(1, len(attendance) + 1)])
    attendance = _inject_duplicates(attendance, 0.008, rng)
    attendance = attendance.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    mixed = rng.random(len(attendance)) < 0.22
    attendance.loc[mixed, "class_date"] = [
        _mixed_date(pd.Timestamp(v), int(rng.integers(1, 4)))
        for v in attendance.loc[mixed, "class_date"]
    ]
    bad_status = rng.random(len(attendance)) < 0.07
    attendance.loc[bad_status, "status"] = attendance.loc[bad_status, "status"].str.lower()
    unknown_status = rng.random(len(attendance)) < 0.004
    attendance.loc[unknown_status, "status"] = "Proxy"
    bad_entry = rng.random(len(attendance)) < 0.015
    attendance.loc[bad_entry, "entry_minute"] = 999
    bad_hours = rng.random(len(attendance)) < 0.008
    attendance.loc[bad_hours, "session_hours"] = -1
    missing_sid = rng.random(len(attendance)) < 0.003
    attendance.loc[missing_sid, "student_id"] = None

    # ------------------------------------------------------------ LMS sessions
    session_rows: list[dict[str, object]] = []
    for i in range(n):
        sid = f"STU{i + 1:05d}"
        count = int(rng.poisson(1.1 + 3.0 * engagement[i]))
        for _ in range(count):
            offset = int(rng.integers(0, max(1, (cutoff - enrollment[i]).days + 1)))
            started = enrollment[i] + pd.Timedelta(days=offset)
            events = []
            for _event in range(int(rng.integers(2, 6))):
                events.append(
                    {
                        "event_type": str(rng.choice(["video_watch", "quiz_attempt", "reading", "forum_post"])),
                        "minutes": int(rng.integers(2, 30)),
                    }
                )
            session_rows.append(
                {
                    "session_id": f"SES{len(session_rows) + 1:06d}",
                    "student": {"student_id": sid, "program": program[i]},
                    "device": {
                        "type": str(rng.choice(["Mobile", "Laptop", "Tablet", "Desktop"])),
                        "browser": str(rng.choice(["Chrome", "Firefox", "Safari", "Edge"])),
                    },
                    "started_at": started.strftime("%Y-%m-%dT%H:%M:%S"),
                    "events": events,
                    "quiz_score": round(float(np.clip(45 + 40 * engagement[i] + rng.normal(0, 9), 0, 100)), 1),
                }
            )
    dup_sessions = rng.choice(len(session_rows), size=max(1, int(len(session_rows) * 0.01)), replace=False)
    session_rows.extend([dict(session_rows[int(j)]) for j in dup_sessions])
    for row in session_rows:
        if rng.random() < 0.10:
            row["started_at"] = pd.Timestamp(row["started_at"]).strftime("%d-%m-%Y")
        if rng.random() < 0.02:
            row["quiz_score"] = float(rng.choice([-1, 150]))
        if rng.random() < 0.01:
            row["device"]["type"] = "Smartwatch"
        if rng.random() < 0.01:
            row["events"][0]["minutes"] = -5

    # -------------------------------------------------------- counseling notes
    note_rows: list[dict[str, object]] = []
    for i in range(n):
        friction = float(np.clip(1 - engagement[i] + rng.normal(0, 0.10), 0, 1))
        if rng.random() > 0.30 + 0.30 * friction:
            continue
        category = str(rng.choice(list(NOTE_TEMPLATES), p=[0.45, 0.25, 0.15, 0.15]))
        topic = str(rng.choice(TOPICS))
        template = str(rng.choice(NOTE_TEMPLATES[category]))
        offset = int(rng.integers(0, max(1, (cutoff - enrollment[i]).days + 1)))
        note_rows.append(
            {
                "note_id": f"NOTE{len(note_rows) + 1:06d}",
                "student_id": f"STU{i + 1:05d}",
                "created_at": (enrollment[i] + pd.Timedelta(days=offset)).strftime("%Y-%m-%d"),
                "category": category,
                "sentiment_score": round(float(np.clip(0.35 - 0.95 * friction + rng.normal(0, 0.16), -1, 1)), 3),
                "resolution_hours": round(float(np.clip(3 + 32 * friction + rng.normal(0, 5), 0, 300)), 1),
                "notes": template.format(topic=topic),
            }
        )
    notes = pd.DataFrame(note_rows)
    notes = _inject_duplicates(notes, 0.01, rng)
    notes = notes.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    mixed_notes = rng.random(len(notes)) < 0.15
    notes.loc[mixed_notes, "created_at"] = [
        _mixed_date(pd.Timestamp(v), int(rng.integers(1, 4))) for v in notes.loc[mixed_notes, "created_at"]
    ]
    bad_category = rng.random(len(notes)) < 0.10
    notes.loc[bad_category, "category"] = notes.loc[bad_category, "category"].str.lower()
    bad_sentiment = rng.random(len(notes)) < 0.02
    notes.loc[bad_sentiment, "sentiment_score"] = np.where(rng.random(bad_sentiment.sum()) < 0.5, -2.0, 2.0)
    bad_resolution = rng.random(len(notes)) < 0.01
    notes.loc[bad_resolution, "resolution_hours"] = 999
    missing_notes = rng.random(len(notes)) < 0.08
    notes.loc[missing_notes, "notes"] = ""

    # ------------------------------------------------------------- exam marks
    marks_rows: list[dict[str, object]] = []
    for i in range(n):
        sid = f"STU{i + 1:05d}"
        pool = np.array(course_pool[program[i]])
        for exam_no in range(1, 4):
            offset = int(rng.integers(0, max(1, (cutoff - enrollment[i]).days + 1)))
            marks_rows.append(
                {
                    "exam_id": f"EXM{len(marks_rows) + 1:07d}",
                    "student_id": sid,
                    "course_id": str(rng.choice(pool)),
                    "exam_date": (enrollment[i] + pd.Timedelta(days=offset)).strftime("%Y-%m-%d"),
                    "marks": round(float(np.clip(42 + 45 * engagement[i] + rng.normal(0, 11), 0, 100)), 1),
                    "max_marks": 100,
                }
            )
    marks = pd.DataFrame(marks_rows)
    marks = _inject_duplicates(marks, 0.006, rng)
    marks = marks.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    mixed_marks = rng.random(len(marks)) < 0.10
    marks.loc[mixed_marks, "exam_date"] = [
        _mixed_date(pd.Timestamp(v), int(rng.integers(1, 4))) for v in marks.loc[mixed_marks, "exam_date"]
    ]
    bad_marks = rng.random(len(marks)) < 0.015
    marks.loc[bad_marks, "marks"] = np.where(rng.random(bad_marks.sum()) < 0.5, -1, 150)

    # ------------------------------------------------------------------ write
    paths = {
        "students": raw_dir / "students.csv",
        "courses": raw_dir / "courses.csv",
        "attendance_events": raw_dir / "attendance_events.csv",
        "web_sessions": raw_dir / "web_sessions.json",
        "counseling_notes": raw_dir / "counseling_notes.csv",
        "exam_marks": raw_dir / "exam_marks.csv",
        "ground_truth": raw_dir / "_ground_truth.csv",
    }
    students.to_csv(paths["students"], index=False)
    courses.to_csv(paths["courses"], index=False)
    attendance.to_csv(paths["attendance_events"], index=False)
    notes.to_csv(paths["counseling_notes"], index=False)
    marks.to_csv(paths["exam_marks"], index=False)
    paths["web_sessions"].write_text(json.dumps(session_rows, indent=1), encoding="utf-8")
    pd.DataFrame(truth_rows).to_csv(paths["ground_truth"], index=False)

    rate = pd.DataFrame(truth_rows)["at_risk"].mean()
    LOGGER.info(
        "raw extracts written: %d students, %d events, %d sessions, %d notes, %d exams",
        len(students), len(attendance), len(session_rows), len(notes), len(marks),
    )
    LOGGER.info("synthetic at-risk base rate: %.2f%% (threshold %.2f)", 100 * rate, threshold)
    return paths
