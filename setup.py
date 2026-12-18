# -*- coding: utf-8 -*-

import ast
import os
import re
from pathlib import Path

from setuptools import find_packages, setup

with open('README.md') as f:
    long_description = f.read()


def get_package_version():
    init_file = Path(os.path.dirname(os.path.abspath(__file__))) / 'fla' / '__init__.py'
    with open(init_file) as f:
        version_match = re.search(r"^__version__\s*=\s*(.*)$", f.read(), re.MULTILINE)
    if version_match is None:
        raise RuntimeError(f"Could not find `__version__` in the file {init_file}")
    return ast.literal_eval(version_match.group(1))


setup(
    name='flash-linear-attention',
    version=get_package_version(),
    description='Fast Triton-based implementations of causal linear attention',
    long_description=long_description,
    long_description_content_type='text/markdown',
    author='Songlin Yang, Yu Zhang',
    author_email='yangsl66@mit.edu, yzhang.cs@outlook.com',
    url='https://github.com/fla-org/flash-linear-attention',
    # Test helpers are importable during source-tree pytest runs, but the
    # generic top-level ``tests`` package must not leak into release wheels.
    packages=find_packages(
        exclude=(
            "tests",
            "tests.*",
            # Historical backup directory; its space makes it an invalid
            # import package and it must not leak into release artifacts.
            "fla.models.samba original",
        )
    ),
    license='MIT',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
        'Topic :: Scientific/Engineering :: Artificial Intelligence'
    ],
    python_requires='>=3.10',
    install_requires=[
        'torch>=2.5',
        'transformers>=4.53.0,<4.56.0',
        'datasets>=3.3.0',
        'einops',
        'pytest'
    ],
    extras_require={
        'train': ['datasets<4.6', 'tyro'],
        'conv1d': ['causal-conv1d>=1.4.0'],
        'benchmark': ['matplotlib'],
    }
)
