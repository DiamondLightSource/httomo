#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Copyright 2022 Diamond Light Source Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ---------------------------------------------------------------------------
# Created By  : Tomography Team <scientificsoftware@diamond.ac.uk>
# Created Date: 30/January/2025
# version ='0.1'
# ---------------------------------------------------------------------------
"""Executing full-pipeline generation for HTTomo using YAML templates from httomo-backends
and yaml_pipelines_generator script available also in httomo-backends.
"""

import argparse
from pathlib import Path

import httomo_backends
from httomo_backends.scripts.yaml_pipelines_generator import yaml_pipelines_generator


def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate HTTomo pipelines from installed backend templates."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("."),
        help="Output directory for generated pipelines.",
    )
    return parser.parse_args(argv)


def generate_pipelines(output, backend_root=None):
    """Generate every packaged directive, failing if the catalogue is absent."""
    backend_root = (
        Path(backend_root)
        if backend_root is not None
        else Path(httomo_backends.__file__).parent
    )
    directives_dir = backend_root / "pipelines_full"
    if not directives_dir.is_dir():
        raise FileNotFoundError(
            f"Backend directives directory not found: {directives_dir}"
        )
    directives = sorted(
        path for path in directives_dir.glob("*.yaml") if path.is_file()
    )
    if not directives:
        raise ValueError(f"No pipeline directives found in {directives_dir}")
    outputs = [path.stem.removesuffix("_directive") + ".yaml" for path in directives]
    if len(set(outputs)) != len(outputs):
        raise ValueError("Pipeline directive filenames would overwrite the same output")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for directive, name in zip(directives, outputs, strict=True):
        result = yaml_pipelines_generator(
            str(directive), str(backend_root), str(output / name)
        )
        if result != 0:
            raise RuntimeError(f"Pipeline generation failed for {directive}: {result}")
        print(f"{name} has been generated.")
    return len(directives)


if __name__ == "__main__":
    generate_pipelines(get_args().output)
