from setuptools import find_packages, setup


setup(
    packages=find_packages(exclude=("test", "test.*")),
    include_package_data=True,
    data_files=[("config", ["config/extension.toml"])],
)
