from setuptools import setup, find_namespace_packages

setup(
    name='safe-perception-sls',
    version='1.0',
    packages=find_namespace_packages(include=["dyn*", "perception_utils*", "solver*", "util*"]),
    install_requires=[],
)
