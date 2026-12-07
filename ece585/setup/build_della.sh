#!/bin/bash
set -euo pipefail

REPO=${WAFERAI_REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
DEPS=${WAFERAI_DEPS:-$(cd "$(dirname "$0")/.." && pwd)/deps}
BUILD=${WAFERAI_BUILD:-$REPO/build}
SRC=$DEPS/src
SYSTEMC_HOME=$DEPS/systemc-2.3.3
SFML_HOME=$DEPS/sfml-2.5.1
CAIRO_DEV=$DEPS/cairo-devel
JOBS=${SLURM_CPUS_PER_TASK:-4}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/waferai_deps.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

echo "== $(date '+%F %T') on $(hostname), $JOBS cores"
gcc --version | head -1
cmake --version | head -1
echo "WaferAI-SIM commit: $(git -C "$REPO" rev-parse --short HEAD)"

SFML_LIBDIR=$(dirname "$(find "$SFML_HOME" -name 'libsfml-graphics.so' 2>/dev/null | head -1)")
for f in "$SFML_LIBDIR/libsfml-graphics.so" "$CAIRO_DEV/include/cairo/cairo.h" /usr/lib64/libcairo.so.2; do
    [ -e "$f" ] || { echo "ERROR: $f is missing (run ece585/setup/prepare_on_login_node.sh first)"; exit 1; }
done
node_cairo=$(rpm -q --qf '%{VERSION}-%{RELEASE}' cairo)
if [ "$node_cairo" != "$(cat "$CAIRO_DEV/VERSION")" ]; then
    echo "ERROR: Cairo $node_cairo on $(hostname), but the copied headers are $(cat "$CAIRO_DEV/VERSION")"
    exit 1
fi

if [ -e "$SYSTEMC_HOME/lib-linux64/libsystemc.so" ]; then
    echo "== SystemC already installed in $SYSTEMC_HOME"
else
    echo "== Building SystemC 2.3.3"
    tar -xzf "$SRC/systemc/systemc-2.3.3.tar.gz" -C "$WORK"
    cmake -S "$WORK/systemc-2.3.3" -B "$WORK/systemc-build" \
          -DCMAKE_INSTALL_PREFIX="$SYSTEMC_HOME" \
          -DCMAKE_INSTALL_LIBDIR=lib-linux64 \
          -DCMAKE_CXX_STANDARD=17
    cmake --build "$WORK/systemc-build" -j "$JOBS"
    cmake --install "$WORK/systemc-build"
fi

echo "== Building WaferAI-SIM"
export SYSTEMC_HOME
cmake -S "$REPO" -B "$BUILD" \
      -DSYSTEMC_HOME="$SYSTEMC_HOME" \
      -DFETCHCONTENT_SOURCE_DIR_SQLITE3="$SRC/sqlite3/sqlite-amalgamation-3400100" \
      -DCMAKE_CXX_FLAGS="-I$SFML_HOME/include -I$CAIRO_DEV/include" \
      -DCMAKE_EXE_LINKER_FLAGS="-Wl,--as-needed -L$SFML_LIBDIR -L$CAIRO_DEV/lib -Wl,-rpath,$SYSTEMC_HOME/lib-linux64 -Wl,-rpath,$SFML_LIBDIR"
cmake --build "$BUILD" -j "$JOBS"

cd "$BUILD"
if ldd ./npusim | grep -q "not found"; then ldd ./npusim; echo "ERROR: a library is missing"; exit 1; fi
./npusim --help > npusim_help.txt 2>&1 || { cat npusim_help.txt; exit 1; }
cat npusim_help.txt
echo "== Build finished $(date '+%F %T'): $BUILD/npusim"
