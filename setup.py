from setuptools import setup, find_packages
from typing import List

def get_requirements(filename: str) -> List[str]:
    """
    This will get the requirements from the requirements.txt file
    and return a list of requirements
    """
    requirements = []
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                requirements.append(line)
    return requirements
setup(
    name="titan_ds_assessment",
    version="0.1.0",
    author="Balaji Gowda",
    author_email="balajigowdahs04@gmail.com",
    description="Data Science Assessment Package for Titan Cloud Software",
    )