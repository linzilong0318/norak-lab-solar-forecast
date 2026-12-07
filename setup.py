from setuptools import find_packages, setup

setup(
    name="norak-lab-solar-forecast",
    version="0.1.0",
    description="Solar power forecasting ML project for Norak Lab",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.9",
)
