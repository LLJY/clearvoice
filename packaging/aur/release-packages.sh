#!/usr/bin/env bash
# Build the prebuilt packages attached to a GitHub release from clearvoice/PKGBUILD (the
# tagged source tarball): one for any x86-64 CPU, and one tuned for Zen 5, the CPUs that
# carry an XDNA2 NPU (Ryzen AI 300). Each is built with this system's makepkg.conf, its
# target CPU replaced. Writes the packages and SHA256SUMS to OUTDIR (default ./release).
#   packaging/aur/release-packages.sh [OUTDIR]
#   gh release upload v<pkgver> OUTDIR/*
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$(realpath -m "${1:-release}")"
VARIANTS=(  # asset suffix : -march and -C target-cpu : -mtune
    ":x86-64:generic"
    "-znver5:znver5:znver5"
)

work="$(mktemp -d "${TMPDIR:-/var/tmp}/clearvoice-release.XXXXXX")"
trap 'rm -rf "$work"' EXIT
mkdir -p "$OUT"

for variant in "${VARIANTS[@]}"; do
    IFS=: read -r suffix cpu tune <<<"$variant"
    dir="$work/${cpu}"
    mkdir "$dir"
    cp "$SCRIPT_DIR/clearvoice/PKGBUILD" "$SCRIPT_DIR/clearvoice/clearvoice.install" "$dir/"
    # makepkg --config skips makepkg.conf.d and the user's config, so inline the system
    # ones. The last -march, -mtune and target-cpu given win.
    {
        cat /etc/makepkg.conf
        if compgen -G "/etc/makepkg.conf.d/*.conf" >/dev/null; then
            cat /etc/makepkg.conf.d/*.conf
        fi
        printf 'CFLAGS+=" -march=%s -mtune=%s"\n' "$cpu" "$tune"
        printf 'CXXFLAGS+=" -march=%s -mtune=%s"\n' "$cpu" "$tune"
        printf 'RUSTFLAGS+=" -C target-cpu=%s"\n' "$cpu"
    } >"$dir/makepkg.conf"
    (
        cd "$dir"
        makepkg --config makepkg.conf --cleanbuild --force --noconfirm
        package="$(makepkg --config makepkg.conf --packagelist)"
        name="$(basename "$package" .pkg.tar.zst)"
        mv -f "$package" "$OUT/$name$suffix.pkg.tar.zst"
    )
done

(cd "$OUT" && sha256sum -- *.pkg.tar.zst >SHA256SUMS)
ls -l "$OUT"
