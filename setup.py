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

import glob
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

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

# Optional cuVS extension (silvertorch._C_cuvs), built only with
# SILVERTORCH_WITH_CUVS=1. The build then compiles cuVS itself from the git submodule
# third_party/cuvs (cmake and ninja), installs it under build/cuvs/prefix, compiles the
# bridge against it and copies the shared libraries into the package
# (silvertorch/_cuvs_libs). Without the switch no cuVS code is fetched or built and the
# build is the default extension alone. See README.md ("Build switch").
CUVS_EXTENSION_FILES = "_C_cuvs.*"
# Where the cuVS shared libraries go inside the package, and so the run-time search
# path of the extension: relative to the extension file, never the build tree.
CUVS_PACKAGE_LIBS = "_cuvs_libs"


def env_switch(name):
    """An on/off environment variable: unset, empty, 0, off, false and no are off; 1,
    on, true and yes are on; anything else stops the build."""
    value = os.environ.get(name, "")
    if value.strip().lower() in ("", "0", "off", "false", "no"):
        return False
    if value.strip().lower() in ("1", "on", "true", "yes"):
        return True
    raise SystemExit(f"{name}={value!r} is not understood: use 1 or 0")


class BuildExtensionWithoutCuvs(BuildExtension):
    """The build without the switch. After a build with the switch in the same tree,
    the cuVS extension and libraries that it left under the build directory are
    removed, so that they are not packaged. Those in the source tree (an in-place or
    editable build) are left alone."""

    def run(self):
        package = os.path.join(self.build_lib, "silvertorch")
        leftovers = glob.glob(os.path.join(package, CUVS_EXTENSION_FILES))
        leftovers.append(os.path.join(package, CUVS_PACKAGE_LIBS))
        for path in leftovers:
            if getattr(self, "dry_run", False):
                break
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            elif os.path.lexists(path):
                os.remove(path)
        super().run()


cmdclass = {"build_ext": BuildExtensionWithoutCuvs}
if os.environ.get("SILVERTORCH_CUVS_PREFIX"):
    raise SystemExit(
        "SILVERTORCH_CUVS_PREFIX is no longer supported: unset it and set "
        "SILVERTORCH_WITH_CUVS=1, which builds cuVS from the third_party/cuvs "
        'submodule (see "Build switch" in README.md)'
    )
if env_switch("SILVERTORCH_WITH_CUVS"):
    if CUDA_HOME is None:
        raise SystemExit(
            "SILVERTORCH_WITH_CUVS is set but CUDA_HOME is not: "
            "the cuVS extension needs the CUDA build"
        )
    CSRC = os.path.join(ROOT_DIR, "silvertorch", "ops", "csrc")
    BRIDGE_SOURCE = os.path.join(CSRC, "st_cuvs_bridge.cpp")
    BRIDGE_HEADER = os.path.join(CSRC, "st_cuvs_bridge.h")
    CUVS_SUBMODULE = os.path.join("third_party", "cuvs")
    CUVS_SOURCE = os.path.join(ROOT_DIR, CUVS_SUBMODULE)
    # The commits of the dependencies that the cuVS build fetches (RAFT, RMM, kvikio,
    # CCCL, ...), in the format rapids-cmake writes and reads; and the rapids-cmake
    # commit itself, which that file cannot hold.
    CUVS_PIN_FILE = os.path.join(ROOT_DIR, "third_party", "cuvs_pinned_versions.json")
    RAPIDS_CMAKE_COMMIT = "5489a8cd07f1999714bd3535c31a999fab6a75b7"
    # Everything of the cuVS build lives here: the cmake build tree, the install
    # prefix the bridge is compiled and linked against, and the stamp.
    CUVS_WORK = os.path.join(ROOT_DIR, "build", "cuvs")
    CUVS_BUILD = os.path.join(CUVS_WORK, "build")
    CUVS_PREFIX = os.path.join(CUVS_WORK, "prefix")
    CUVS_STAMP = os.path.join(CUVS_WORK, "cuvs.stamp")
    CUVS_CONFIGURED = os.path.join(CUVS_WORK, "cuvs.configured")
    CUVS_LIB = os.path.join(CUVS_PREFIX, "lib")
    # libcuvs_c.so (the C API) is built and installed but the extension does not use it.
    CUVS_LIBS_NOT_PACKAGED = ("libcuvs_c.so",)
    CMAKE_MINIMUM = (4, 3)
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

    # Files of the cuVS install whose change means the bridge must be recompiled and the
    # extension relinked: the library and the headers that define the structs passed
    # across it.
    BRIDGE_PREFIX_FILES = (
        "lib/libcuvs.so",
        "include/cuvs/version_config.h",
        "include/cuvs/neighbors/cagra.hpp",
    )

    def run_tool(command, what):
        """Runs one command of the cuVS build; a failure stops with a sentence."""
        print("silvertorch: " + shlex.join(command), flush=True)
        try:
            subprocess.check_call(command)
        except subprocess.CalledProcessError as e:
            raise SystemExit(
                f"SILVERTORCH_WITH_CUVS: {what} failed (exit status {e.returncode}); "
                "its output is above"
            )
        except OSError as e:
            raise SystemExit(
                f"SILVERTORCH_WITH_CUVS: {what} could not be started ({e.strerror})"
            )

    def tool_output(command):
        """The output of a command, or None when it cannot be run or fails."""
        try:
            return subprocess.check_output(
                command, stderr=subprocess.DEVNULL, text=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None

    def check_build_tools():
        """cmake and ninja are needed only for the cuVS build: checked before it."""
        text = tool_output(["cmake", "--version"])
        found = re.search(r"cmake version (\d+)\.(\d+)", text or "")
        wanted = ".".join(str(n) for n in CMAKE_MINIMUM)
        if not found:
            raise SystemExit(
                f"SILVERTORCH_WITH_CUVS: cmake {wanted} or later is needed to build "
                "cuVS and no cmake was found on PATH"
            )
        if tuple(int(n) for n in found.groups()) < CMAKE_MINIMUM:
            raise SystemExit(
                f"SILVERTORCH_WITH_CUVS: cmake {wanted} or later is needed to build "
                f"cuVS; the cmake on PATH is {found.group(1)}.{found.group(2)}"
            )
        if tool_output(["ninja", "--version"]) is None:
            raise SystemExit(
                "SILVERTORCH_WITH_CUVS: ninja is needed to build cuVS and no ninja "
                "was found on PATH"
            )

    def cuvs_commit():
        """The commit that the submodule is checked out at, or None when it is not a
        git checkout of its own (a copy of the files) or git cannot read it."""
        top = tool_output(["git", "-C", CUVS_SOURCE, "rev-parse", "--show-toplevel"])
        if top and os.path.realpath(top.strip()) == os.path.realpath(CUVS_SOURCE):
            commit = tool_output(["git", "-C", CUVS_SOURCE, "rev-parse", "HEAD"])
            return commit.strip() if commit else None
        return None

    def check_cuvs_commit():
        """In a git clone the submodule must be at the commit that the repository
        records for it (a pull that moved the pin leaves the old checkout in place).
        SILVERTORCH_CUVS_ANY_COMMIT=1 allows another commit. Where git cannot tell
        (no clone, a copy of the files) nothing is checked."""
        any_commit = env_switch("SILVERTORCH_CUVS_ANY_COMMIT")
        listed = ["git", "-C", ROOT_DIR, "ls-files", "--stage", "--", CUVS_SUBMODULE]
        entry = (tool_output(listed) or "").split()
        here = cuvs_commit()
        if any_commit or here is None or len(entry) < 2 or entry[0] != "160000":
            return
        if entry[1] != here:
            raise SystemExit(
                f"SILVERTORCH_WITH_CUVS: {CUVS_SUBMODULE} is at commit {here} but "
                f"this repository records {entry[1]}: run `git submodule update "
                f"--init {CUVS_SUBMODULE}`, or set SILVERTORCH_CUVS_ANY_COMMIT=1 to "
                "build the commit that is checked out"
            )

    def ensure_cuvs_sources():
        """The pin file and the submodule must be there. In a git clone an empty
        submodule is fetched here; anywhere else the build stops."""
        if not os.path.isfile(CUVS_PIN_FILE):
            raise SystemExit(
                "SILVERTORCH_WITH_CUVS: third_party/cuvs_pinned_versions.json, the "
                "file with the dependency commits of the cuVS build, is missing "
                "from this copy of the repository"
            )
        marker = os.path.join(CUVS_SOURCE, "cpp", "CMakeLists.txt")
        if not os.path.exists(marker) and os.path.exists(
            os.path.join(ROOT_DIR, ".git")
        ):
            command = ["git", "-C", ROOT_DIR, "submodule", "update", "--init"]
            command += ["--", CUVS_SUBMODULE]
            print("silvertorch: " + shlex.join(command), flush=True)
            try:
                subprocess.call(command)
            except OSError:
                pass
        if not os.path.exists(marker):
            raise SystemExit(
                f"SILVERTORCH_WITH_CUVS: the cuVS sources are not in {CUVS_SUBMODULE} "
                "and could not be fetched: build from a git clone of this repository "
                f"and run `git submodule update --init {CUVS_SUBMODULE}`"
            )
        check_cuvs_commit()
        # Checked here so that a cuVS without the two search parameters stops with a
        # sentence and not with a compiler error from the bridge.
        header = os.path.join(CUVS_SOURCE, "cpp/include/cuvs/neighbors/cagra.hpp")
        with open(header, errors="replace") as f:
            cagra_header = f.read()
        for field in ("filter_expansion", "query_bitsets"):
            if field not in cagra_header:
                raise SystemExit(
                    f"SILVERTORCH_WITH_CUVS: the cuVS in {CUVS_SUBMODULE} has no "
                    f"cagra::search_params::{field}; the extension needs the commit "
                    "that this repository records for the submodule"
                )

    def cuvs_source_state():
        """What identifies the cuVS sources: a digest of the files that are compiled,
        which sees another commit and a local edit alike and works where there is no
        git. Python caches and cuVS's own cpp/build directory are left out."""
        digest = hashlib.sha256()
        own_build = os.path.join(CUVS_SOURCE, "cpp", "build")
        for part in ("VERSION", "RAPIDS_BRANCH", "cmake", "cpp", "c"):
            path = os.path.join(CUVS_SOURCE, part)
            files = [path] if os.path.isfile(path) else []
            for directory, subdirs, names in os.walk(path):
                subdirs[:] = sorted(
                    name
                    for name in subdirs
                    if name != "__pycache__"
                    and os.path.join(directory, name) != own_build
                )
                files += [os.path.join(directory, name) for name in sorted(names)]
            for name in files:
                digest.update(os.path.relpath(name, CUVS_SOURCE).encode() + b"\0")
                with open(name, "rb") as f:
                    digest.update(hashlib.sha256(f.read()).digest())
        return digest.hexdigest()

    def cuvs_cuda_architectures():
        """CMAKE_CUDA_ARCHITECTURES of the cuVS build: SILVERTORCH_CUVS_CUDA_ARCH as
        given; else the architectures of TORCH_CUDA_ARCH_LIST, which the extensions of
        this build are compiled for; else NATIVE, the architecture of the GPUs that the
        build sees (as torch chooses without its variable)."""
        explicit = os.environ.get("SILVERTORCH_CUVS_CUDA_ARCH")
        if explicit:
            return explicit
        architectures = []
        torch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
        for item in torch_list.replace(";", " ").split():
            number, plus, ptx = item.partition("+")
            major, dot, minor = number.partition(".")
            if not (major.isdigit() and minor.isdigit() and ptx in ("", "PTX")):
                raise SystemExit(
                    f"SILVERTORCH_WITH_CUVS: cannot turn TORCH_CUDA_ARCH_LIST entry "
                    f"{item!r} into a CUDA architecture for the cuVS build: set "
                    "SILVERTORCH_CUVS_CUDA_ARCH (a CMAKE_CUDA_ARCHITECTURES value, "
                    "for example 100-real)"
                )
            architectures.append(major + minor + ("" if ptx else "-real"))
        return ";".join(architectures) or "NATIVE"

    def cuvs_cmake_command(python):
        """The configure command: the options that build libcuvs.so alone (no tests,
        benchmarks, multi-GPU algorithms or static library), an install layout with
        lib/, the CUDA toolkit that torch's build uses, and the pinned dependencies."""
        return [
            "cmake",
            "-S",
            os.path.join(CUVS_SOURCE, "cpp"),
            "-B",
            CUVS_BUILD,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_INSTALL_PREFIX=" + CUVS_PREFIX,
            "-DCMAKE_INSTALL_LIBDIR=lib",
            "-DCMAKE_FIND_USE_INSTALL_PREFIX=OFF",
            "-DCMAKE_CUDA_ARCHITECTURES=" + cuvs_cuda_architectures(),
            "-DCMAKE_CUDA_COMPILER=" + os.path.join(CUDA_HOME, "bin", "nvcc"),
            "-DCUDAToolkit_ROOT=" + CUDA_HOME,
            # cuVS runs build scripts with a Python and adds the CMake packages that the
            # wheels of that Python register to its search path: the one that runs this
            # build, not whichever cmake finds first.
            "-DPython_EXECUTABLE=" + python,
            "-DBUILD_TESTS=OFF",
            "-DBUILD_C_TESTS=OFF",
            "-DBUILD_CUVS_BENCH=OFF",
            "-DBUILD_MNMG_TESTS=OFF",
            "-DBUILD_MG_ALGOS=OFF",
            "-DBUILD_C_LIBRARY=ON",
            "-DCUVS_COMPILE_DYNAMIC_ONLY=ON",
            "-DCUDA_STATIC_MATH_LIBRARIES=OFF",
            "-DCUVS_STATIC_RAPIDS_LIBRARIES=OFF",
            "-DDETECT_CONDA_ENV=OFF",
            "-DDISABLE_DEPRECATION_WARNINGS=ON",
            "-DCMAKE_CXX_FLAGS=-Wno-error=maybe-uninitialized",
            "-DCMAKE_CUDA_FLAGS=-Xcompiler=-Wno-error=maybe-uninitialized",
            "-Drapids-cmake-sha=" + RAPIDS_CMAKE_COMMIT,
            "-DRAPIDS_CMAKE_CPM_OVERRIDE_VERSION_FILE=" + CUVS_PIN_FILE,
            # Written by the configure step: the commits it resolved to.
            "-DRAPIDS_CMAKE_CPM_PINNED_VERSIONS_FILE="
            + os.path.join(CUVS_BUILD, "pinned_versions.json"),
        ]

    def copy_cccl_headers():
        """The CCCL headers that cuVS was compiled with (thrust, cub, libcudacxx) are
        installed by no install step: copied to where the bridge compile looks."""
        source = None
        with open(os.path.join(CUVS_BUILD, "CMakeCache.txt"), errors="replace") as f:
            for line in f:
                if line.startswith(
                    ("CCCL_SOURCE_DIR:", "CPM_PACKAGE_CCCL_SOURCE_DIR:")
                ):
                    source = source or line.split("=", 1)[1].strip()
        if not source or not os.path.isdir(os.path.join(source, "thrust", "thrust")):
            raise SystemExit(
                "SILVERTORCH_WITH_CUVS: the CCCL sources of the cuVS build were not "
                f"found (CCCL_SOURCE_DIR in {CUVS_BUILD}/CMakeCache.txt: {source})"
            )
        rapids = os.path.join(CUVS_PREFIX, "include", "rapids")
        for relative, target in (
            ("thrust/thrust", "thrust"),
            ("cub/cub", "cub"),
            ("libcudacxx/include/cuda", "libcudacxx/cuda"),
            ("libcudacxx/include/nv", "libcudacxx/nv"),
        ):
            shutil.copytree(
                os.path.join(source, relative),
                os.path.join(rapids, target),
                symlinks=True,
                dirs_exist_ok=True,
            )

    def build_cuvs():
        """Configures, builds and installs cuVS into CUVS_PREFIX, unless the stamp says
        that the prefix was built from the same sources with the same configure command
        and pins. The job count (MAX_JOBS) is not part of the stamp.

        A build that is needed reuses the build tree: ninja recompiles what changed.
        Only when the configure command or the pins differ from those of the last
        configure is the build tree removed and made from nothing, so that neither an
        option dropped from the command nor a dependency dropped from the pins lives
        on in it."""
        commit = cuvs_commit() or "not a git checkout"
        configure = cuvs_cmake_command(sys.executable)
        with open(CUVS_PIN_FILE, "rb") as f:
            pins = hashlib.sha256(f.read()).hexdigest()
        # Recorded with the interpreter's environment in place of its path: python,
        # python3 and pip's choice of either are one interpreter and must not look
        # like another command, and two virtual environments are two.
        same_python = cuvs_cmake_command("the python of " + sys.prefix)
        configured = "\n".join([f"pins {pins}"] + same_python) + "\n"
        wanted = f"sources {cuvs_source_state()}\n" + configured

        def recorded_in(path):
            try:
                with open(path) as f:
                    return f.read()
            except OSError:
                return None

        if recorded_in(CUVS_STAMP) == wanted and os.path.exists(
            os.path.join(CUVS_LIB, "libcuvs.so")
        ):
            print(
                f"silvertorch: cuVS ({commit}) in {CUVS_PREFIX} is up to date: "
                "not rebuilt",
                flush=True,
            )
            return
        check_build_tools()
        started = time.time()
        # The stamp is removed first and written last, and the prefix is made anew: a
        # build that stops half way leaves nothing that passes for a finished one.
        if os.path.exists(CUVS_STAMP):
            os.remove(CUVS_STAMP)
        shutil.rmtree(CUVS_PREFIX, ignore_errors=True)
        if recorded_in(CUVS_CONFIGURED) != configured:
            if os.path.exists(CUVS_CONFIGURED):
                os.remove(CUVS_CONFIGURED)
            shutil.rmtree(CUVS_BUILD, ignore_errors=True)
            os.makedirs(CUVS_BUILD)
            with open(CUVS_CONFIGURED, "w") as f:
                f.write(configured)
        run_tool(configure, "the cmake configure step of cuVS")
        build = ["cmake", "--build", CUVS_BUILD]
        if os.environ.get("MAX_JOBS"):
            build += ["-j", os.environ["MAX_JOBS"]]
        run_tool(build, "the build of cuVS")
        # cuVS itself, then every dependency its build fetched (RAFT, RMM,
        # rapids_logger, ...): the first command does not install them.
        install = ["cmake", "--install", CUVS_BUILD, "--prefix", CUVS_PREFIX]
        run_tool(install, "the install step of cuVS")
        for directory in sorted(
            glob.glob(os.path.join(CUVS_BUILD, "_deps", "*-build"))
        ):
            if os.path.exists(os.path.join(directory, "cmake_install.cmake")):
                install = ["cmake", "--install", directory, "--prefix", CUVS_PREFIX]
                run_tool(install, "the install step of a cuVS dependency")
        copy_cccl_headers()
        with open(CUVS_STAMP, "w") as f:
            f.write(wanted)
        print(
            f"silvertorch: cuVS ({commit}) built and installed in {CUVS_PREFIX} "
            f"in {time.time() - started:.0f} s",
            flush=True,
        )

    def package_cuvs_libraries(package_dir):
        """Copies the shared libraries of the cuVS install into the package, beside the
        extension. cmake installs them with the run-time search path $ORIGIN, so they
        find each other there. A file that is already the same is left alone."""
        target = os.path.join(package_dir, CUVS_PACKAGE_LIBS)
        os.makedirs(target, exist_ok=True)
        wanted = {}
        for path in glob.glob(os.path.join(CUVS_LIB, "lib*.so*")):
            if os.path.basename(path) not in CUVS_LIBS_NOT_PACKAGED:
                wanted[os.path.basename(path)] = path
        for name in os.listdir(target):
            stray = os.path.join(target, name)
            if name not in wanted or os.path.islink(stray) or os.path.isdir(stray):
                if os.path.isdir(stray) and not os.path.islink(stray):
                    shutil.rmtree(stray)
                else:
                    os.remove(stray)
        for name, path in sorted(wanted.items()):
            copy = os.path.join(target, name)
            state = os.stat(path)
            try:
                there = os.stat(copy)
                same = (there.st_size, there.st_mtime_ns) == (
                    state.st_size,
                    state.st_mtime_ns,
                )
            except OSError:
                same = False
            if not same:
                shutil.copy2(path, copy)

    def bridge_stamp(command):
        """What the bridge object was built from, besides its two source files: the
        compile command (compiler, flags, defines, cuVS and toolkit paths) and the
        state of the cuVS files above."""
        lines = list(command)
        for relative in BRIDGE_PREFIX_FILES:
            try:
                state = os.stat(os.path.join(CUVS_PREFIX, relative))
                lines.append(f"{relative} {state.st_size} {state.st_mtime_ns}")
            except OSError:
                lines.append(f"{relative} missing")
        return "\n".join(lines) + "\n"

    class BuildExtensionWithCuvs(BuildExtension):
        """Builds cuVS from the submodule, compiles the cuVS bridge as host C++20 and
        links it into silvertorch._C_cuvs, and puts the cuVS libraries into the package.

        cuVS is built before any extension and only when its stamp differs (see
        build_cuvs): not on every build, and not because of --force.

        The bridge is the only translation unit that sees cuVS, RAFT, RMM and CCCL
        headers. It is compiled by one explicit command so that no cuVS include dir or
        define reaches a torch translation unit and no torch include dir reaches the
        bridge. The cuVS dirs (with the CCCL that libcuvs was built with) come before
        the CUDA toolkit dir, which is -isystem so its older bundled CCCL never wins.

        A stamp file beside the object records the compile command and the state of the
        cuVS install. When it differs (cuVS rebuilt, other defines or compiler) the
        bridge is recompiled, and because the stamp is one of the extension's
        dependencies the extension is relinked.

        The bridge stamp decides only in a build without ninja. With ninja, torch's
        BuildExtension sets self.force, so the bridge is recompiled and every extension
        relinked on each build.
        """

        def run(self):
            if not getattr(self, "dry_run", False):
                ensure_cuvs_sources()
                build_cuvs()
            super().run()
            if not getattr(self, "dry_run", False):
                # Beside the extension: in the source tree for an in-place or editable
                # build, else under the build directory, from where it is installed.
                package = ROOT_DIR if self.inplace else self.build_lib
                package_cuvs_libraries(os.path.join(package, "silvertorch"))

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
                    # Removed first and written only after a successful compile: a
                    # failed compile must not leave a stamp that vouches for an older
                    # object.
                    if os.path.exists(stamp):
                        os.remove(stamp)
                    self.spawn(command)
                    if not getattr(self, "dry_run", False):
                        with open(stamp, "w") as f:
                            f.write(wanted)
                ext.extra_objects = [
                    o for o in (ext.extra_objects or []) if o != obj
                ] + [obj]
                # extra_objects are not part of setuptools' up-to-date check; the
                # stamp is rewritten exactly when the object is, so it stands in for
                # it.
                ext.depends = [d for d in (ext.depends or []) if d != stamp] + [stamp]
            super().build_extension(ext)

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
            # Recorded as it is written here: the libraries are looked for beside the
            # extension, wherever the package is installed.
            runtime_library_dirs=["$ORIGIN/" + CUVS_PACKAGE_LIBS],
            libraries=["cuvs", "rmm", "rapids_logger"],
            depends=[BRIDGE_SOURCE, BRIDGE_HEADER],
        )
    )
    cmdclass = {"build_ext": BuildExtensionWithCuvs}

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
