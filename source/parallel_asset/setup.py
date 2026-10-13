from pathlib import Path

from setuptools import find_packages, setup


PACKAGE_ROOT = Path(__file__).parent / "parallel_asset"
PACKAGE_DATA = [
    path.relative_to(PACKAGE_ROOT).as_posix()
    for path in PACKAGE_ROOT.rglob("*")
    if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
]

setup(
    packages=find_packages(exclude=("test", "test.*")),
    include_package_data=True,
    package_data={"parallel_asset": PACKAGE_DATA},
    data_files=[("config", ["config/extension.toml"])],
    exclude_package_data={"": ["*.pyc", "__pycache__/*"]},
)
