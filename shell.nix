{ pkgs ? import <nixpkgs> {} }:

#pkgs.clangStdenv.mkDerivation rec {
pkgs.mkShell rec {
  name = "team69";

  buildInputs = [
    pkgs.python3
    pkgs.python3Packages.pip
    pkgs.python3Packages.setuptools
    pkgs.python3Packages.virtualenv
    pkgs.python3Packages.numpy
    pkgs.python3Packages.matplotlib
    pkgs.gcc
    pkgs.gdb
    pkgs.libclang
    pkgs.clang-tools
    pkgs.libcxx
    pkgs.valgrind
    pkgs.kcachegrind
    pkgs.libcxxStdenv
    pkgs.ruff
    pkgs.linuxKernel.packages.linux_zen.perf
    pkgs.libpfm
    pkgs.ninja
  ];

  shellHook = ''
    if [ ! -d ".venv" ]; then
      python3 -m venv .venv
    fi

    source .venv/bin/activate
    unset PIP_USER

    #export CXX="clang++"
    #export CC="clang"
    export CPLUS_INCLUDE_PATH=${pkgs.libpfm}/include/:$CPLUS_INCLUDE_PATH
    export LIBRARY_PATH=${pkgs.libpfm}/lib:$LIBRARY_PATH
    export LD_LIBRARY_PATH=${pkgs.libpfm}/lib:$LD_LIBRARY_PATH

    export LD_LIBRARY_PATH=${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH
    export LD_LIBRARY_PATH=/home/gio/projects/uni/asl/team69/.venv/lib/python3.12/site-packages/torch/lib/:$LD_LIBRARY_PATH

    alias compile='python setup.py build_ext --inplace'
  '';
}
