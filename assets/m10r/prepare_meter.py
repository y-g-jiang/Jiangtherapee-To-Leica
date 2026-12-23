"""Build input for meter.c. Accept only the checked Leica M10-R CA9 image."""
import argparse
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, help='Extracted ca9_system.bin (40.26.35.51)')
    parser.add_argument('output', type=Path, help='Build directory, outside the source tree')
    args = parser.parse_args()
    expected = 'b38850f7a79b1119f4a6f5b1c3a87046635b0b1f2fe8f11e7f4f1b5f18771f65'
    if args.image.stat().st_size != 158096:
        parser.error('Unexpected image size')
    program = args.image.read_bytes()
    if hashlib.sha256(program).hexdigest() != expected:
        parser.error('Unexpected CA9 digest')
    # One reference body. The firmware serializes the eight factory words
    # at tags 9010..9013, 9006..9009 in this order (CA9 control +0x4c).
    # Equal in PB01..29. No per-image settings or gains are compiled in.
    # The 0xa8930 initializer only applies when AWB.bin cannot be loaded.
    calibration = (9328, 11141, 11051, 3675, 5180, 10620, 10586, 5328)
    rows = [','.join(map(str, program[i:i+32])) for i in range(0, len(program), 32)]
    header = ('static const unsigned char program[]={\n' + ',\n'.join(rows) +
              '};\nstatic const unsigned short cal[]={' +
              ','.join(map(str, calibration)) + '};\n')
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / 'verified_meter.h').write_text(header, encoding='ascii')


if __name__ == '__main__':
    main()
