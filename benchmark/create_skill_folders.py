"""Create the folder structure for all skills defined in skills/skills.json.

Usage:
    python -m benchmark.create_skill_folders
"""

import json
from pathlib import Path


def create_skill_folders(skills_json_path: str | None = None, skills_root: str | None = None) -> None:
    """Read skills.json and create the expected folder/file stubs for each skill."""
    repo_root = Path(__file__).resolve().parent.parent

    if skills_json_path is None:
        skills_json_path = str(repo_root / "skills" / "skills.json")
    if skills_root is None:
        skills_root = str(repo_root / "skills")

    with open(skills_json_path, "r") as fh:
        data = json.load(fh)

    skills_dir = Path(skills_root)
    created = 0

    for skill in data["skills"]:
        folder = skill["folder"]
        base = skills_dir / folder

        stubs = [
            base / "ai_generated" / f"{folder}_ai.jpg",
            base / "real_single" / f"{folder}_real.jpg",
            base / "real_video" / f"{folder}_real.mp4",
        ]

        for stub in stubs:
            stub.parent.mkdir(parents=True, exist_ok=True)
            if not stub.exists():
                stub.touch()
                created += 1

    print(f"Done. Created {created} stub file(s) under {skills_root}/")


if __name__ == "__main__":
    create_skill_folders()
