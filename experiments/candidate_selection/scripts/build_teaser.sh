#!/usr/bin/env bash
# Build the official TEASER++ solver, the C driver and the clique reader used for MAC, outside the source tree. Usage (WSL): bash scripts/build_teaser.sh
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
code=$(cd "$here/../../05_code/third_party" && pwd)
out=$HOME/build/teaser
mkdir -p "$out"
cmake -S "$code/eigen-3.4.0" -B "$out/eigen" -DCMAKE_INSTALL_PREFIX="$out/prefix" -DBUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF > "$out/eigen.log" 2>&1
cmake --install "$out/eigen" >> "$out/eigen.log" 2>&1
cmake -S "$code/TEASER-plusplus" -B "$out/solver" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$out/prefix" \
  -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF -DBUILD_DOC=OFF -DENABLE_DIAGNOSTIC_PRINT=OFF \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_SOURCE_DIR_PMC="$code/teaser_deps/pmc" \
  -DFETCHCONTENT_SOURCE_DIR_TINYPLY="$code/teaser_deps/tinyply" -DFETCHCONTENT_SOURCE_DIR_SPECTRA="$code/teaser_deps/spectra"
cmake --build "$out/solver" --target teaser_registration -j 8
libs=$(find "$out/solver" -name 'libteaser_registration.a' -o -name 'libpmc*.a' | sort -r)
g++ -std=c++14 -O3 -DNDEBUG -fPIC -shared -fopenmp -I"$code/TEASER-plusplus/teaser/include" -I"$out/prefix/include/eigen3" \
  "$here/scripts/teaser_driver.cpp" -Wl,--start-group $libs -Wl,--end-group -o "$out/libteaser_driver.so"
g++ -std=c++17 -O3 -DNDEBUG "$here/scripts/clique_select.cpp" -o "$out/clique_select"
echo "built $out/libteaser_driver.so"
