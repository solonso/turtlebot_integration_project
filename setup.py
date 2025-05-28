# from setuptools import setup

# setup(
#     name='path_planning_project',
#     version='0.1.0',
#     packages=['MyBehaviours', 'MyModules'],
#     package_dir={'': 'scripts'},
#     install_requires=[],
# )

from setuptools import setup, find_packages

setup(
    name='integration_project',
    version='0.1.0',
    packages=find_packages(),
    package_dir={'': '.'},
)