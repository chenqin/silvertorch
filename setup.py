# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyre-unsafe

import os
import shlex

from setuptools import setup
from torch.utils.cpp_extension import (
    BuildExtension,
    CppExtension,
    CUDA_HOME,
    CUDAExtension,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

cpu_sources = [
    "silvertorch/ops/csrc/bloom_index_util.cpp",
    "silvertorch/ops/csrc/bloom_indexer.cpp",
    "silvertorch/ops/csrc/bloom_index_search.cpp",
    "silvertorch/ops/csrc/expression_query_parser.cpp",
    "silvertorch/ops/csrc/fused_kmean_ann.cpp",
    "silvertorch/ops/csrc/filtering_bit_mask_to_bitset.cpp",
]

cuda_sources = [
    "silvertorch/ops/csrc/bloom_indexer_cuda.cu",
    "silvertorch/ops/csrc/bloom_index_search_cuda.cu",
    "silvertorch/ops/csrc/expression_query_parser_cuda.cu",
    "silvertorch/ops/csrc/faster_repeat_interleave.cu",
    "silvertorch/ops/csrc/fused_kmean_ann_cuda.cu",
    "silvertorch/ops/csrc/filtering_bit_mask_to_bitset_cuda.cu",
]

# Resolve paths relative to this file
cpu_sources = [os.path.join(ROOT_DIR, s) for s in cpu_sources]
cuda_sources = [os.path.join(ROOT_DIR, s) for s in cuda_sources]
include_dirs = [os.path.join(ROOT_DIR, "silvertorch", "ops", "csrc")]

extra_compile_args = {
    "cxx": [
        "-Wall",
        "-Wextra",
        "-Wno-sign-conversion",
        "-Wno-sign-compare",
        "-Wno-unused-parameter",
        "-Wno-unknown-pragmas",
        "-Wno-unused-function",
    ],
}

if CUDA_HOME is not None:
    extra_compile_args["nvcc"] = [
        "--expt-extended-lambda",
        "--expt-relaxed-constexpr",
    ]
    ext_modules = [
        CUDAExtension(
            name="silvertorch._C",
            sources=cpu_sources + cuda_sources,
            include_dirs=include_dirs,
            extra_compile_args=extra_compile_args,
        ),
    ]
else:
    ext_modules = [
        CppExtension(
            name="silvertorch._C",
            sources=cpu_sources,
            include_dirs=include_dirs,
            extra_compile_args=extra_compile_args,
        ),
    ]

# Optional cuVS extension (silvertorch._C_cuvs): built only when SILVERTORCH_CUVS_PREFIX
# names a cuVS install prefix. Without it the build is the default extension alone.
# The cuVS build it needs and the layout of the prefix are described in README.md
# ("Build switch" and "Building the cuVS prefix").
cmdclass = {"build_ext": BuildExtension}
CUVS_PREFIX = os.environ.get("SILVERTORCH_CUVS_PREFIX")
if CUVS_PREFIX:
    CUVS_PREFIX = os.path.abspath(CUVS_PREFIX)
    if CUDA_HOME is None:
        raise SystemExit(
            "SILVERTORCH_CUVS_PREFIX is set but CUDA_HOME is not: "
            "the cuVS extension needs the CUDA build"
        )
    CAGRA_HEADER = "include/cuvs/neighbors/cagra.hpp"
    for required in (CAGRA_HEADER, "include/rapids/libcudacxx", "lib/libcuvs.so"):
        if not os.path.exists(os.path.join(CUVS_PREFIX, required)):
            raise SystemExit(
                f"SILVERTORCH_CUVS_PREFIX={CUVS_PREFIX}: {required} not found "
                '(see "Building the cuVS prefix" in README.md)'
            )
    # Checked here so that a cuVS without the two search parameters stops with a
    # sentence and not with a compiler error from the bridge.
    with open(os.path.join(CUVS_PREFIX, CAGRA_HEADER), errors="replace") as f:
        cagra_header = f.read()
    for field in ("filter_expansion", "query_bitsets"):
        if field not in cagra_header:
            raise SystemExit(
                f"SILVERTORCH_CUVS_PREFIX={CUVS_PREFIX}: this cuVS has no "
                f"cagra::search_params::{field}; the extension needs the cuVS "
                'build named under "Build switch" in README.md'
            )
    CSRC = os.path.join(ROOT_DIR, "silvertorch", "ops", "csrc")
    BRIDGE_SOURCE = os.path.join(CSRC, "st_cuvs_bridge.cpp")
    BRIDGE_HEADER = os.path.join(CSRC, "st_cuvs_bridge.h")
    # The consumer-facing definitions of the cuVS build (its exported CMake targets).
    BRIDGE_DEFINES = [
        "RAFT_SYSTEM_LITTLE_ENDIAN=1",
        "RAFT_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_INFO",
        "CCCL_DISABLE_PDL",
        "CUB_DISABLE_NAMESPACE_MAGIC",
        "CUB_IGNORE_NAMESPACE_MAGIC_ERROR",
        "THRUST_DISABLE_ABI_NAMESPACE",
        "THRUST_IGNORE_ABI_NAMESPACE_ERROR",
        "THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CUDA",
        "THRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP",
        "CUVS_BUILD_CAGRA_HNSWLIB",
    ]

    # Files of the prefix whose change means the bridge must be recompiled and the extension
    # relinked: the library and the headers that define the structs passed across it.
    BRIDGE_PREFIX_FILES = (
        "lib/libcuvs.so",
        "include/cuvs/version_config.h",
        "include/cuvs/neighbors/cagra.hpp",
    )

    def bridge_stamp(command):
        """What the bridge object was built from, besides its two source files: the compile
        command (compiler, flags, defines, prefix and toolkit paths) and the state of the
        prefix files above."""
        lines = list(command)
        for relative in BRIDGE_PREFIX_FILES:
            try:
                state = os.stat(os.path.join(CUVS_PREFIX, relative))
                lines.append(f"{relative} {state.st_size} {state.st_mtime_ns}")
            except OSError:
                lines.append(f"{relative} missing")
        return "\n".join(lines) + "\n"

    class BuildExtensionWithCuvsBridge(BuildExtension):
        """Compiles the cuVS bridge as host C++20 and links it into silvertorch._C_cuvs.

        The bridge is the only translation unit that sees cuVS, RAFT, RMM and CCCL
        headers. It is compiled by one explicit command so that no cuVS include dir or
        define reaches a torch translation unit and no torch include dir reaches the
        bridge. The prefix dirs (with the CCCL that libcuvs was built with) come before
        the CUDA toolkit dir, which is -isystem so its older bundled CCCL never wins.

        A stamp file beside the object records the compile command and the state of the
        prefix. When it differs (another prefix, the prefix rebuilt, other defines or
        compiler) the bridge is recompiled, and because the stamp is one of the
        extension's dependencies the extension is relinked, with the new RUNPATH.

        The stamp decides only in a build without ninja. With ninja, torch's
        BuildExtension sets self.force, so the bridge is recompiled and every extension
        relinked on each build.
        """

        def build_extension(self, ext):
            if ext.name == "silvertorch._C_cuvs":
                build_temp = os.path.abspath(self.build_temp)
                os.makedirs(build_temp, exist_ok=True)
                obj = os.path.join(build_temp, "st_cuvs_bridge_host.o")
                stamp = os.path.join(build_temp, "st_cuvs_bridge_host.stamp")
                command = (
                    shlex.split(os.environ.get("CXX", "g++"))
                    + [
                        "-x",
                        "c++",
                        "-O2",
                        "-std=c++20",
                        "-fPIC",
                        "-fvisibility=hidden",
                        "-fvisibility-inlines-hidden",
                        "-Wall",
                    ]
                    + ["-D" + d for d in BRIDGE_DEFINES]
                    + [
                        "-I" + CSRC,
                        "-I" + os.path.join(CUVS_PREFIX, "include"),
                        "-I" + os.path.join(CUVS_PREFIX, "include", "rapids"),
                        "-I"
                        + os.path.join(CUVS_PREFIX, "include", "rapids", "libcudacxx"),
                        "-isystem",
                        os.path.join(CUDA_HOME, "include"),
                        "-c",
                        BRIDGE_SOURCE,
                        "-o",
                        obj,
                    ]
                )
                wanted = bridge_stamp(command)
                try:
                    with open(stamp) as f:
                        recorded = f.read()
                except OSError:
                    recorded = None
                stale = (
                    self.force
                    or not os.path.exists(obj)
                    or recorded != wanted
                    or any(
                        os.path.getmtime(s) > os.path.getmtime(obj)
                        for s in (BRIDGE_SOURCE, BRIDGE_HEADER)
                    )
                )
                if stale:
                    # Removed first and written only after a successful compile: a failed
                    # compile must not leave a stamp that vouches for an older object.
                    if os.path.exists(stamp):
                        os.remove(stamp)
                    self.spawn(command)
                    if not getattr(self, "dry_run", False):
                        with open(stamp, "w") as f:
                            f.write(wanted)
                ext.extra_objects = [
                    o for o in (ext.extra_objects or []) if o != obj
                ] + [obj]
                # extra_objects are not part of setuptools' up-to-date check; the stamp is
                # rewritten exactly when the object is, so it stands in for it.
                ext.depends = [d for d in (ext.depends or []) if d != stamp] + [stamp]
            super().build_extension(ext)

    CUVS_LIB = os.path.join(CUVS_PREFIX, "lib")
    ext_modules.append(
        CUDAExtension(
            name="silvertorch._C_cuvs",
            sources=[
                os.path.join(CSRC, "cagra_two_hop_search.cpp"),
                os.path.join(CSRC, "cagra_two_hop_search_cuda.cu"),
            ],
            include_dirs=[CSRC],
            # A copy: torch's BuildExtension appends per-extension flags to these lists.
            extra_compile_args={
                key: list(value) for key, value in extra_compile_args.items()
            },
            library_dirs=[CUVS_LIB],
            runtime_library_dirs=[CUVS_LIB],
            libraries=["cuvs", "rmm", "rapids_logger"],
            depends=[BRIDGE_SOURCE, BRIDGE_HEADER],
        )
    )
    cmdclass = {"build_ext": BuildExtensionWithCuvsBridge}

setup(
    name="silvertorch",
    version="1.0.0",
    description="SilverTorch: GPU Retrieval Library",
    packages=[
        "silvertorch",
        "silvertorch.ops",
        "silvertorch.modules",
        "silvertorch.modules.tests",
    ],
    package_dir={
        "silvertorch": "silvertorch",
        "silvertorch.ops": "silvertorch/ops",
        "silvertorch.modules": "silvertorch/modules",
        "silvertorch.modules.tests": "silvertorch/modules/tests",
    },
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    python_requires=">=3.8",
    install_requires=["torch>=2.0"],
)
