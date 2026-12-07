#!/bin/bash
set -euo pipefail

DEPS=${WAFERAI_DEPS:-$(cd "$(dirname "$0")/.." && pwd)/deps}
SRC=$DEPS/src

fetch() {
    local dir=$SRC/$1 file=$2 url=$3 sum=$4
    mkdir -p "$dir"
    if [ -e "$dir/$file" ] && echo "$sum  $dir/$file" | sha256sum -c --quiet - 2>/dev/null; then
        echo "ok, already present: $1/$file"
        return
    fi
    curl -sSL --fail -o "$dir/$file" "$url"
    echo "$sum  $dir/$file" | sha256sum -c -
}

fetch systemc systemc-2.3.3.tar.gz \
    https://github.com/accellera-official/systemc/archive/refs/tags/2.3.3.tar.gz \
    5781b9a351e5afedabc37d145e5f7edec08f3fd5de00ffeb8fa1f3086b1f7b3f
fetch sfml SFML-2.5.1.tar.gz \
    https://github.com/SFML/SFML/archive/refs/tags/2.5.1.tar.gz \
    438c91a917cc8aa19e82c6f59f8714da353c488584a007d401efac8368e1c785
fetch libudev-header libudev.h \
    https://raw.githubusercontent.com/systemd/systemd/v252/src/libudev/libudev.h \
    52f5b345625535c8708cbf46fc9c95e163e1f3455bc964ab426e94c2c54b5a83
fetch sqlite3 sqlite-amalgamation-3400100.zip \
    https://www.sqlite.org/2022/sqlite-amalgamation-3400100.zip \
    49112cc7328392aa4e3e5dae0b2f6736d0153430143d21f69327788ff4efe734
if [ ! -e "$SRC/sqlite3/sqlite-amalgamation-3400100/sqlite3.c" ]; then
    (cd "$SRC/sqlite3" && unzip -q -o sqlite-amalgamation-3400100.zip)
fi
echo "All sources are in $SRC"

CAIRO_DEV=$DEPS/cairo-devel
if [ ! -e "$CAIRO_DEV/include/cairo/cairo.h" ]; then
    mkdir -p "$CAIRO_DEV/include" "$CAIRO_DEV/lib"
    cp -r /usr/include/cairo "$CAIRO_DEV/include/"
    ln -sf /usr/lib64/libcairo.so.2 "$CAIRO_DEV/lib/libcairo.so"
    rpm -q --qf '%{VERSION}-%{RELEASE}\n' cairo-devel > "$CAIRO_DEV/VERSION"
fi
echo "Cairo headers $(cat "$CAIRO_DEV/VERSION") are in $CAIRO_DEV"

SFML_HOME=$DEPS/sfml-2.5.1
if [ -n "$(find "$SFML_HOME" -name 'libsfml-graphics.so' 2>/dev/null | head -1)" ]; then
    echo "SFML is already installed in $SFML_HOME"
else
    echo "Building SFML 2.5.1 on $(hostname) with 4 cores"
    WORK=$(mktemp -d "${TMPDIR:-/tmp}/sfml_build.XXXXXX")
    tar -xzf "$SRC/sfml/SFML-2.5.1.tar.gz" -C "$WORK"
    cmake -S "$WORK/SFML-2.5.1" -B "$WORK/build" \
          -DCMAKE_INSTALL_PREFIX="$SFML_HOME" \
          -DCMAKE_BUILD_TYPE=Release \
          -DSFML_BUILD_AUDIO=OFF -DSFML_BUILD_NETWORK=OFF \
          -DUDEV_INCLUDE_DIR="$SRC/libudev-header" \
          -DUDEV_LIBRARIES=/usr/lib64/libudev.so.1
    cmake --build "$WORK/build" -j 4
    cmake --install "$WORK/build"
    rm -rf "$WORK"
fi
echo "SFML libraries: $(find "$SFML_HOME" -name 'libsfml-*.so' | xargs -n1 basename | tr '\n' ' ')"
echo "Login-node steps done. Next, on a compute node: bash ece585/setup/build_della.sh"
