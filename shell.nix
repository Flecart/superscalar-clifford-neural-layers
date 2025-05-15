# shell.nix
{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell rec {
  name = "team 69";
  buildInputs = [
    pkgs.python3
    pkgs.python3Packages.pip
    pkgs.python3Packages.setuptools
    pkgs.python3Packages.virtualenv
    pkgs.python3Packages.numpy
    pkgs.python3Packages.matplotlib
    pkgs.gcc
    pkgs.libclang
    #pkgs.clang-tools
    # pkg.clang
    pkgs.ruff
    pkgs.ninja
  ];

  CXX="clang++";
  CC="clang";
  shellHook = ''
    # Create the virtual environment in the .venv directory if it doesn't exist
    if [ ! -d ".venv" ]; then
      python3 -m venv .venv
    fi

    # Activate the virtual environment
    source .venv/bin/activate

    # Ensure pip installs packages locally within the virtual environment
    unset PIP_USER

    # Expose the necessary libraries for PyTorch compilation
    export LD_LIBRARY_PATH=${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH
    export LD_LIBRARY_PATH=/home/gio/projects/uni/asl/team69/.venv/lib/python3.12/site-packages/torch/lib/:$LD_LIBRARY_PATH

    alias compile='python setup.py build_ext --inplace'

  '';
}
