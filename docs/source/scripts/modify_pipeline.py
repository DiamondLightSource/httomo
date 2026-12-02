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
# Created Date: 11/August/2026
# version ='0.1'
# ---------------------------------------------------------------------------
"""This script modifies a given pipeline by changing parameters in it."""

import argparse
from collections.abc import Mapping
from copy import deepcopy
from io import StringIO
import os
from pathlib import Path
import stat
import tempfile
from typing import Union

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap


def get_args(argv=None):
    parser = argparse.ArgumentParser(description="Modify a TomoBank example pipeline.")
    parser.add_argument(
        "-i", "--input", type=Path, required=True, help="Pipeline YAML file to modify."
    )
    return parser.parse_args(argv)


def change_value_parameters_method_pipeline(
    yaml_path: str,
    method: list,
    key: list,
    value: list,
    save_result: Union[None, bool] = None,
):
    """Update matching methods while preserving comments, quotes and YAML tags.

    Require one nonempty pipeline document and all requested method names.
    Validate and serialise every change before atomically replacing the file.
    """
    if not method or not (len(method) == len(key) == len(value)):
        raise ValueError("method, key and value must be nonempty lists of equal length")
    if any(not isinstance(name, str) or not name for name in [*method, *key]):
        raise ValueError("Method names and parameter keys must be nonempty strings")
    if save_result is not None and not isinstance(save_result, bool):
        raise ValueError("save_result must be a boolean or None")

    path = Path(yaml_path)
    yaml = YAML(typ="rt")
    yaml.preserve_quotes = True
    documents = list(yaml.load_all(path.read_text(encoding="utf-8")))
    if len(documents) != 1:
        raise ValueError("Expected exactly one YAML pipeline document")
    pipeline = documents[0]
    if not isinstance(pipeline, list) or not pipeline:
        raise ValueError("Expected a nonempty list of pipeline methods")
    for step in pipeline:
        if not isinstance(step, Mapping) or not isinstance(step.get("method"), str):
            raise ValueError("Each pipeline step must contain a method name")
    missing = set(method) - {step["method"] for step in pipeline}
    if missing:
        raise ValueError(
            f"Requested methods not found in pipeline: {', '.join(sorted(missing))}"
        )

    for step in pipeline:
        if step["method"] not in method:
            continue
        parameters = step.get("parameters")
        if parameters is None:
            parameters = step["parameters"] = CommentedMap()
        if not isinstance(parameters, Mapping):
            raise ValueError(
                f"Parameters for {step['method']} must be a mapping or null"
            )
        for name, parameter, replacement in zip(method, key, value, strict=True):
            if step["method"] == name:
                parameters[parameter] = deepcopy(replacement)
        if save_result is not None:
            step["save_result"] = save_result

    buffer = StringIO()
    yaml.dump(pipeline, buffer)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(buffer.getvalue())
        temporary.chmod(stat.S_IMODE(path.stat().st_mode))
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    args = get_args()
    path_to_pipeline = args.input

    change_value_parameters_method_pipeline(
        path_to_pipeline,
        method=[
            "standard_tomo",
            "standard_tomo",
            "standard_tomo",
            "standard_tomo",
            "standard_tomo",
            "standard_tomo",
            "find_center_vo",
        ],
        key=[
            "preview",
            "data_path",
            "image_key_path",
            "rotation_angles",
            "darks",
            "flats",
            "ind",
        ],
        value=[
            {"detector_y": {"start": 500, "stop": 510}},
            "/exchange/data",
            None,
            {
                "user_defined": {
                    "start_angle": 0,
                    "stop_angle": 179.876,
                    "angles_total": 1500,
                }
            },
            {
                "file": "input_data",
                "image_key_path": None,
                "data_path": "/exchange/data_dark",
            },
            {
                "file": "input_data",
                "image_key_path": None,
                "data_path": "/exchange/data_white",
            },
            "mid",
        ],
    )

    message_str = f"Pipeline {path_to_pipeline} has been modified."
    print(message_str)
